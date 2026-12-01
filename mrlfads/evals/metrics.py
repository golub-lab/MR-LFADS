"""Evaluation metrics for model fit and inferred connectivity.

Summary metrics
---------------
fit_metrics:
    Aggregate reconstruction and fit metrics into a summary dictionary.
bits_per_spike_summary:
    Bits-per-spike for held-in and held-out neurons across all areas, using each
    area's output distribution (Poisson or Gaussian).
poisson_bits_per_spike_summary:
    Same, but always Poisson (kept for backward compatibility).

Helper functions
----------------
get_heldin_recon_loss:
    Extract held-in neuron reconstruction loss per session.
get_heldout_recon_loss:
    Extract held-out neuron reconstruction loss per session.

Connectivity analysis
---------------------
cosine_similarity:
    Cosine similarity between model-inferred and ground-truth connectivity.
volume:
    Extract communication and inferred-input volumes from model over batch and time.
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import networkx as nx
import seaborn as sns
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from copy import deepcopy
from scipy.spatial.distance import cosine, jensenshannon

from mrlfads.utils.common_utils import PolyRegression

# ========== Summary metrics ========== #

def fit_metrics(model, metrics):
    """Aggregate reconstruction and fit metrics into a summary dictionary.

    Extracts total/reconstruction/holdout loss, normalized KL terms,
    and bits-per-spike across areas for held-in and held-out neurons.
    Bits-per-spike uses each area's output distribution: Poisson areas use
    `poisson_bits_per_spike` (bits per spike), Gaussian areas use
    `gaussian_bits_per_spike` (bits per observation).

    Args:
        model: `MRLFADS` class.
        metrics: Training/validation metrics dictionary.

    Returns:
        res: Dict containing scalar loss components and mean bits-per-spike metrics.
            Held-out entries are NaN if the model has no held-out neurons.
    """
    bps_in, bps_out = bits_per_spike_summary(model)
    has_heldout = len(model.hparams.hn_indices) > 0
    res = {
        'total_loss': (
            metrics['valid/recon'] + metrics['valid/kl/u'] +\
            metrics['valid/kl/m'] + metrics['valid/l2']
        ).item(),
        'heldin_recon_loss': metrics['valid/recon'].item(),
        'heldout_recon_loss': metrics['valid/hn'].item() if has_heldout else np.nan,
        'kl_u_loss': metrics['valid/kl/u'].item(), # already multipled by its scale value
        'kl_m_loss': metrics['valid/kl/m'].item(),
        'heldin_bps': np.mean(list(bps_in.values())),
        'heldout_bps': np.mean(list(bps_out.values())) if has_heldout else np.nan,
    }
    return res

def bits_per_spike_summary(model, reduction='mean', sess=0, batches=None):
    """Compute bits-per-spike for held-in and held-out neurons across all areas.

    Dispatches on each area's output distribution: `poisson_bits_per_spike` for
    Poisson areas (identical to `poisson_bits_per_spike_summary`) and
    `gaussian_bits_per_spike` for Gaussian areas.

    Args:
        model: MRLFADS model instance.
        reduction: 'mean' for scalar per area, 'neuron' for per-neuron array.
        sess: Session index to evaluate.
        batches: List of batch indices to use, or None for all batches.

    Returns:
        bps_heldin: Dict mapping area name to bits-per-spike for held-in neurons.
        bps_heldout: Dict mapping area name to bits-per-spike for held-out neurons
            (empty if the model has no held-out neurons).
    """
    has_heldout = len(model.hparams.hn_indices) > 0
    ic_enc_seq_len = model.hparams.ic_enc_seq_len
    bps_heldin, bps_heldout = {}, {}
    for area_name, area in model.areas.items():
        dist_name = area.output_dist.name
        if dist_name == 'poisson':
            bps_func = lambda y, p: poisson_bits_per_spike(y, p, reduction=reduction, log_input=True)
        elif dist_name == 'gaussian':
            bps_func = lambda y, p: gaussian_bits_per_spike(y, p, reduction=reduction)
        else:
            raise ValueError(f"No bits-per-spike defined for output distribution {dist_name!r}")

        data = model.raw_batch[sess].encod_data[area_name][:, ic_enc_seq_len:]
        b_used = list(range(len(data))) if batches is None else batches
        to_np = lambda x: x.cpu().detach().numpy()

        bps_heldin[area_name] = bps_func(
            to_np(data[b_used]), to_np(model.outputs[area_name][sess][b_used])
        )
        if has_heldout:
            hn_idx = model.hparams.hn_indices[area_name][sess]
            bps_heldout[area_name] = bps_func(
                to_np(data[..., hn_idx][b_used]), to_np(model.preds[area_name][sess][b_used])
            )

    return bps_heldin, bps_heldout

def poisson_bits_per_spike_summary(model, reduction='mean', sess=0, batches=None):
    """Compute bits-per-spike for held-in and held-out neurons across all areas.

    Args:
        model: MRLFADS model instance.
        reduction: 'mean' for scalar per area, 'neuron' for per-neuron array.
        sess: Session index to evaluate.
        batches: List of batch indices to use, or None for all batches.

    Returns:
        bps_heldin: Dict mapping area name to bits-per-spike for held-in neurons.
        bps_heldout: Dict mapping area name to bits-per-spike for held-out neurons.
    """
    bps_heldin, bps_heldout = {}, {}
    for area_name in model.area_names:
        ic_enc_seq_len = model.hparams.ic_enc_seq_len
        data = model.raw_batch[sess].encod_data[area_name][:, ic_enc_seq_len:]
        hn_idx = model.hparams.hn_indices[area_name][sess]
        if isinstance(batches, type(None)):
            b_used = list(range(len(data))) # use all batches
        else:
            b_used = batches

        # BPS values for heldin neurons
        bps_heldin[area_name] = poisson_bits_per_spike(
            data[b_used].cpu().detach().numpy(),
            model.outputs[area_name][sess][b_used].cpu().detach().numpy(),
            reduction=reduction, log_input=True,
        )

        # BPS values for heldout neurons
        bps_heldout[area_name] = poisson_bits_per_spike(
            data[..., hn_idx][b_used].cpu().detach().numpy(),
            model.preds[area_name][sess][b_used].cpu().detach().numpy(),
            reduction=reduction, log_input=True,
        )

    return bps_heldin, bps_heldout

# ========== Detailed metrics ========== #

def poisson_bits_per_spike(
    y_true,
    y_pred,
    null_rate=None,
    reduction="mean",
    eps=1e-12,
    log_input=False,
):
    """Compute information gain (bits/spike) of Poisson predictions vs null model.

    Measures how much better the model predicts spike counts compared to a null
    model (mean firing rate baseline). Calculated as the log-likelihood gain
    normalized by total spike count and converted to bits.

    Positive values indicate the model outperforms the null; negative values
    indicate the null is better (overfitting or poor predictions).

    Args:
        y_true: Ground-truth spike counts, shape (batch, time, neurons).
        y_pred: Model predictions (log-rates if log_input=True, else rates).
        null_rate: Null model rates, shape (neurons,) or broadcastable. If None,
            uses mean of y_true.
        reduction: 'mean' returns scalar, 'neuron' returns per-neuron array.
        eps: Minimum rate clamp to avoid log(0).
        log_input: If True, y_pred and null_rate are log-rates.

    Returns:
        bits_per_spike: Scalar (reduction='mean') or array (reduction='neuron').
    """
    # Convert numpy arrays to torch tensors with float64 for numerical precision.
    # float64 (double precision) is critical here because log-likelihoods involve
    # log of very small probabilities (can be large negative numbers)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    target = torch.as_tensor(y_true, dtype=torch.float64)
    prediction = torch.as_tensor(y_pred, dtype=torch.float64)

    # Calculate per-neuron null rates (mean firing rate baseline).
    # reduce_dims = (0, 1, ..., ndim-2) — all dimensions except the last (neurons).
    # This computes the average firing rate per neuron across all trials and timesteps,
    # which serves as our null model: "what if we just predicted each neuron's mean rate?"
    reduce_dims = tuple(range(target.ndim - 1))
    if null_rate is None:
        # Default null model: each neuron's empirical mean firing rate.
        rate = target.mean(dim=reduce_dims, keepdim=True)
    else:
        # User-provided null rates (e.g., from a separate training set).
        # This allows comparing against a held-out baseline instead of the current data's mean.
        rate = torch.as_tensor(null_rate, dtype=torch.float64)

        # Accept shape (neurons,) and broadcast to match target.
        # Reshape (neurons,) → (1, 1, ..., 1, neurons) for proper broadcasting.
        if rate.ndim == 1:
            rate = rate.reshape(
                *((1,) * (target.ndim - 1)),  # Add (ndim-1) leading singleton dims
                rate.shape[0],
            )
    rate = rate.clamp_min(eps)

    # Prepare null prediction (broadcast to match target shape).
    # MR-LFADS and most neural models output log-rates (more numerically stable),
    # so we need to handle both raw rates and log-rates.
    if log_input:
        # Model outputs log-rates, so null must also be in log-space for fair comparison.
        null_prediction = rate.log()
    else:
        # Model outputs raw rates; clamp to avoid log(0) inside poisson_nll_loss.
        prediction = prediction.clamp_min(eps)
        null_prediction = rate

    # Compute negative log-likelihood (NLL) for both model and null predictions.
    # Poisson NLL = λ - y*log(λ) + log(y!) where λ is the rate and y is the spike count.
    # With full=False, the log(y!) term is omitted because it cancels when we compute
    # (null_nll - model_nll)
    model_nll = F.poisson_nll_loss(
        prediction,
        target,
        log_input=log_input,      # Interpret input as log(λ) if True
        full=False,               # Skip constant log(y!) term
        reduction="none",         # Keep per-element losses (no aggregation yet)
    )
    null_nll = F.poisson_nll_loss(
        null_prediction.expand_as(target),  # Broadcast (1,1,neurons) → (batch,time,neurons)
        target,
        log_input=log_input,
        full=False,
        reduction="none",
    )

    # --- Reduction mode: scalar bits-per-spike across entire dataset ---
    if reduction == "mean":
        # Log-likelihood gain measures improvement over null in log-probability (nats).
        # null_nll - model_nll > 0 means model is better (lower NLL = higher likelihood).
        # This is the total information gain across all spikes.
        log_likelihood_gain = null_nll.sum() - model_nll.sum()
        n_spikes = target.sum()

        # Edge case: if no spikes fired at all, bits-per-spike is undefined (0/0).
        # Return NaN to signal invalid computation rather than 0 or inf.
        if n_spikes <= 0:
            return np.nan

        # Convert from nats (natural log) to bits (log₂) by dividing by ln(2).
        # Normalize by total spike count to get average information per spike.
        # Final result: "On average, the model provides X bits of information per spike
        # compared to just predicting the mean rate."
        result = log_likelihood_gain / (n_spikes * math.log(2))
        return float(result.item())

    # --- Reduction mode: per-neuron bits-per-spike ---
    if reduction == "neuron":
        # Sum over batch and time dimensions, keeping the neuron dimension separate.
        # This gives us per-neuron log-likelihood gain and spike counts.
        log_likelihood_gain = (
            null_nll.sum(dim=reduce_dims)
            - model_nll.sum(dim=reduce_dims)
        )
        n_spikes = target.sum(dim=reduce_dims)

        # Handle neurons with zero spikes individually (some neurons may be silent).
        # Initialize result array with NaN for all neurons, then fill valid entries.
        # This is safer than dividing by zero or masking after division.
        result = torch.full_like(log_likelihood_gain, torch.nan)
        valid = n_spikes > 0  # Boolean mask for neurons that fired at least once
        result[valid] = (
            log_likelihood_gain[valid]
            / (n_spikes[valid] * math.log(2))
        )
        return result.cpu().numpy()

    raise ValueError(
        f"Unknown reduction {reduction!r}; expected 'mean' or 'neuron'."
    )

def gaussian_bits_per_spike(
    y_true,
    y_pred,
    null_mean=None,
    null_var=None,
    reduction="mean",
    eps=1e-8,
):
    """Compute information gain (bits per observation) of Gaussian predictions vs null model.

    Gaussian counterpart of `poisson_bits_per_spike`, with the same structure:
    log-likelihood gain of the model over a per-neuron null model, converted to bits.
    Continuous data has no spike count to normalize by, so the gain is normalized by
    the number of observations (trials x time bins x neurons for 'mean'; trials x
    time bins per neuron for 'neuron'). Values are therefore bits per observation.

    The null model is a per-neuron Gaussian with the empirical mean and (maximum-
    likelihood) variance of `y_true` over all trials and time steps, i.e. the
    Gaussian analogue of the Poisson mean-rate null.

    Positive values indicate the model outperforms the null; negative values
    indicate the null is better.

    Args:
        y_true: Ground-truth activity, shape (batch, time, neurons).
        y_pred: Model output parameters, shape (batch, time, 2 * neurons), laid out
            as [means, log-variances] along the last axis (the MR-LFADS Gaussian
            readout layout).
        null_mean: Null model means, shape (neurons,) or broadcastable. If None,
            uses the mean of y_true.
        null_var: Null model variances, shape (neurons,) or broadcastable. If None,
            uses the variance of y_true.
        reduction: 'mean' returns scalar, 'neuron' returns per-neuron array.
        eps: Minimum variance clamp.

    Returns:
        bits_per_obs: Scalar (reduction='mean') or array (reduction='neuron').
    """
    target = torch.as_tensor(np.asarray(y_true, dtype=float), dtype=torch.float64)
    params = torch.as_tensor(np.asarray(y_pred, dtype=float), dtype=torch.float64)
    means, logvars = torch.chunk(params, 2, dim=-1)
    if means.shape != target.shape:
        raise ValueError(
            f"y_pred must have 2 * neurons on the last axis; got {tuple(params.shape)} "
            f"for y_true of shape {tuple(target.shape)}"
        )

    reduce_dims = tuple(range(target.ndim - 1))
    def per_neuron(value, default):
        if value is None:
            return default
        value = torch.as_tensor(value, dtype=torch.float64)
        if value.ndim == 1:
            value = value.reshape(*((1,) * (target.ndim - 1)), value.shape[0])
        return value
    mu_null = per_neuron(null_mean, target.mean(dim=reduce_dims, keepdim=True))
    var_null = per_neuron(null_var, target.var(dim=reduce_dims, keepdim=True, unbiased=False))
    var_null = var_null.clamp_min(eps)

    # full=True on both so the log(2*pi) constants cancel exactly in the difference
    model_nll = F.gaussian_nll_loss(
        means, target, torch.exp(logvars).clamp_min(eps), full=True, reduction="none",
    )
    null_nll = F.gaussian_nll_loss(
        mu_null.expand_as(target), target, var_null.expand_as(target), full=True, reduction="none",
    )

    if reduction == "mean":
        n_obs = target.numel()
        if n_obs == 0:
            return np.nan
        gain = null_nll.sum() - model_nll.sum()
        return float((gain / (n_obs * math.log(2))).item())

    if reduction == "neuron":
        gain = null_nll.sum(dim=reduce_dims) - model_nll.sum(dim=reduce_dims)
        n_obs = math.prod(target.shape[:-1])
        return (gain / (n_obs * math.log(2))).cpu().numpy()

    raise ValueError(
        f"Unknown reduction {reduction!r}; expected 'mean' or 'neuron'."
    )

# ========== Helper functions ========== #

def get_heldin_recon_loss(model, area_name):
    """Extract held-in neuron reconstruction loss per session."""
    sessions = sorted(model.current_batch.keys())
    area = model.areas[area_name]
    hps = model.hparams
    recon = []
    for s in sessions:
        recon.append(
            area.output_dist(
                model.current_batch[s].encod_data[area_name][:,hps.ic_enc_seq_len:],
                model.outputs[area_name][s]
            ).sum(dim=(1, 2)).mean()
        )
    return recon

def get_heldout_recon_loss(model, area_name):
    """Extract held-out neuron reconstruction loss per session."""
    sessions = sorted(model.current_batch.keys())
    area = model.areas[area_name]
    hn = []
    for s in sessions:
        hn.append(
            model.holdout.compute_holdout(
                area_name,
                model.preds[area_name][s],
                area.output_dist,
                s
            ).sum(dim=(1, 2)).mean()
        )
    return hn

# ========== Connectivity analysis ========== #

def cosine_similarity(model, true_m, true_u):
    """Compute cosine similarity between inferred and ground-truth connectivity.

    Compares model-inferred communication and inferred-input effectomes against
    ground-truth counterparts using cosine similarity. Diagonal (self-to-self)
    communication terms are excluded.

    Args:
        model: MRLFADS model instance.
        true_m: Ground-truth communication connectivity matrix.
        true_u: Ground-truth inferred-input effectome.

    Returns:
        sim_m: Cosine similarity between inferred and ground-truth communication
            connectivity (excluding diagonal terms).
        sim_u: Cosine similarity between inferred and ground-truth inferred-input
            effectomes.
    """

    pred_m, pred_u = volume(model, reduction=[-1, -2, -3])
    pred_m_flat, true_flat = [], []

    # Exclude diagonal terms
    for i in range(len(pred_u)):
        for j in range(len(pred_u)):
            if i != j:
                pred_m_flat.append(pred_m[i, j])
                true_flat.append(true_m[i, j])

    return 1-cosine(pred_m_flat, true_flat), 1-cosine(pred_u, true_u)

def volume(model, reduction=None):
    """Extract communication and inferred-input volumes from model over batch and time.

    Returns per-area communication volumes and inferred-input volumes. If `reduction`
    is provided, computes L2 norms over the specified axes instead of returning the
    raw volumes.

    Args:
        model: MRLFADS model instance.
        reduction: Optional iterable of axis indices to reduce over when computing
            L2 norms. If provided, the function returns L2 norms over those axes
            for both volumes. If None, returns raw volumes. Defaults to None.

    Returns:
        comm: Communication volume with shape
            (num_target_areas, num_source_areas, batch, time, com_dim), or the
            reduced L2 norm array if `reduction` is provided.
        inputs: Inferred-input volume with shape
            (num_areas, batch, time, co_dim), or the reduced L2 norm array if
            `reduction` is provided.
    """
    hps = model.hparams
    num_areas = hps.num_other_areas + 1
    batch, time = model.save_var[model.area_names[0]].inputs.shape[:2]

    # Note: this function only works when all communication channels have equal dimensions
    # assert len(list(set([model.areas[model.area_names[i]].hparams.com_dim for i in range(num_areas)]))) == 1
    # co_dim = model.areas[model.area_names[0]].hparams.co_dim
    # com_dim = model.areas[model.area_names[0]].hparams.com_dim
    # volume, uvolume = np.zeros((num_areas, num_areas, batch, time, com_dim)), np.zeros((num_areas, batch, time, co_dim))

    # Locate and append communication, inferred inputs
    volume = [
        np.zeros((num_areas, batch, time, model.areas[model.area_names[i]].hparams.com_dim))
        for i in range(num_areas)
    ]
    uvolume = [
        np.zeros((batch, time, model.areas[model.area_names[i]].hparams.co_dim))
        for i in range(num_areas)
    ]

    for ia, (area_name, area) in enumerate(model.areas.items()):
        ahps = area.hparams
        num_other_areas_name = list(model.areas.keys())
        num_other_areas_name.pop(ia)

        inputs = model.save_var[area_name].inputs.detach().cpu()
        ci_dim, com_dim, co_dim = ahps.ci_dim, ahps.com_dim, ahps.co_dim
        _, com, co = torch.split(inputs, [ci_dim, com_dim * hps.num_other_areas, co_dim], dim=2)

        for ioa in range(hps.num_other_areas):
            idx = ioa + 1 if ioa >= ia else ioa
            volume[ia][idx] = com[..., com_dim * ioa: com_dim * (ioa + 1)].numpy()

        uvolume[ia] = co.numpy()

    # Reduce dimensions of volumes
    if reduction is not None:
        axes = tuple(reduction)
        com_reduction = [
            np.sqrt(np.sum(np.square(volume[ia]), axis=axes)) for ia in range(num_areas)
        ]
        co_reduction = [
            np.sqrt(np.sum(np.square(uvolume[ia]), axis=axes)) for ia in range(num_areas)
        ]
        return np.array(com_reduction), np.array(co_reduction)
    else: return volume, uvolume
