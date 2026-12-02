"""
PyTorch neural network layers, distributions, and utilities for MR-LFADS.

Provides custom implementations of linear layers, recurrent layers (GRU, BiGRU, Transformer),
probability distributions (Poisson, Gaussian, MultivariateNormal), and training utilities.
"""
import os
import gc
import abc
import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict
from torchmetrics import Metric
from torch.distributions import MultivariateNormal as FullRankMultivariateNormal
from torch.distributions.transforms import AffineTransform
from torch.distributions import Independent, Normal, StudentT, kl_divergence
from torch.optim.lr_scheduler import ReduceLROnPlateau

import config.paths as path
from mrlfads.utils.common_utils import Batch


# ===== Linear Layers ===== #

class PreInitLinear(nn.Linear):
    """Linear layer with weights initialized from numpy file."""
    def __init__(
        self,
        filepath,
        in_features,
        out_features,
        bias=True,
    ):
        super().__init__(in_features, out_features, bias=bias)

        weight = np.load(filepath)
        assert weight.shape == (out_features, in_features)

        w = torch.from_numpy(weight).to(self.weight.dtype)
        with torch.no_grad():
            self.weight.copy_(w)

def safe_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias = None,
) -> torch.Tensor:
    """Apply linear transform, handling zero-dim inputs by returning bias."""
    out_features = weight.shape[0]

    if x.shape[-1] == 0:
        output_shape = (*x.shape[:-1], out_features)

        if bias is None:
            return x.new_zeros(output_shape)

        return bias.to(device=x.device, dtype=x.dtype).expand(output_shape)

    return F.linear(x, weight, bias)

class ScaledLinear(nn.Linear):
    """Linear layer with 1/sqrt(fan-in) weight initialization, handles zero-dim inputs."""

    def forward(self, x):
        return safe_linear(x, self.weight, self.bias)

    def reset_parameters(self):
        if self.in_features > 0:
            nn.init.normal_(self.weight, std=1 / math.sqrt(self.in_features))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

class NormLinear(nn.Linear):
    """Linear layer with L2-normalized weights."""
    def forward(self, x):
        weight = F.normalize(self.weight, p=2, dim=1)
        return safe_linear(x, weight, self.bias)

def fanin_normal_init_(layer):
    """Initialize linear layer with fan-in normal (1/sqrt(fan-in)) and zero bias."""
    if layer.in_features > 0:
        nn.init.normal_(layer.weight, std=1 / math.sqrt(layer.in_features))
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)

class LowRankLinear(nn.Module):
    """
    Low-rank linear layer W = U @ V with Xavier-scaled initialization.

    Factorizes weight matrix for parameter efficiency (useful for large linear layers).
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 1,
        bias: bool = True,
        scale: float = 1.0,
    ):
        super().__init__()

        if in_features <= 0:
            raise ValueError("in_features must be positive.")

        if out_features <= 0:
            raise ValueError("out_features must be positive.")

        if rank <= 0:
            raise ValueError("rank must be positive.")

        if rank > min(in_features, out_features):
            raise ValueError(
                "rank cannot exceed min(in_features, out_features)."
            )

        if scale < 0:
            raise ValueError("scale must be nonnegative.")

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scale = scale

        self.weights_u = nn.Parameter(
            torch.empty(out_features, rank)
        )
        self.weights_v = nn.Parameter(
            torch.empty(rank, in_features)
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Xavier-normal standard deviation for a full weight matrix.
        base_std = math.sqrt(
            2.0 / (self.in_features + self.out_features)
        )

        # Desired standard deviation of the effective matrix W = U @ V.
        target_std = self.scale * base_std

        # If U and V are independent, zero-mean, and have the same std s:
        #
        #     Var(W_ij) = rank * s^4
        #     Std(W_ij) = sqrt(rank) * s^2
        #
        # Solve for s so that Std(W_ij) ~= target_std.
        factor_std = math.sqrt(
            target_std / math.sqrt(self.rank)
        )

        nn.init.normal_(
            self.weights_u,
            mean=0.0,
            std=factor_std,
        )
        nn.init.normal_(
            self.weights_v,
            mean=0.0,
            std=factor_std,
        )

        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.linear(x, self.weights_v)
        return F.linear(x, self.weights_u, self.bias)

    def get_weight(self) -> torch.Tensor:
        """Return the full effective weight matrix W = U @ V."""
        return self.weights_u @ self.weights_v
    
class MLPBase(nn.Module):
    """Multi-layer perceptron from list of (in_dim, out_dim, activation) tuples."""
    def __init__(self, features_list):
        super().__init__()
        self.features_list = features_list
        
        # Define self.model
        layers = OrderedDict({})
        for i, (in_features, out_features, activation_type) in enumerate(self.features_list):
            layers[f"linear{i}"] = nn.Linear(in_features=in_features, out_features=out_features)
            if activation_type:
                layers[f"{activation_type}{i}"] = getattr(nn, activation_type)()
        self.model = nn.Sequential(layers)
        
    def forward(self, *inp):
        return self.model(*inp)

class CausalConv1d(nn.Module):
    """1D convolution with causal padding (no future leakage)."""
    def __init__(self, in_ch, out_ch, kernel_size, bias=True):
        super().__init__()
        self.left_pad = kernel_size - 1
        self.conv = nn.Conv1d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=kernel_size,
            padding=0,   # important: pad manually for causality
            bias=bias
        )

    def forward(self, x):
        # x: (B, C, T)
        x = F.pad(x, (self.left_pad, 0))  # (pad_left, pad_right)
        return self.conv(x)

class Conv1dBase(nn.Module):
    """Stack of causal 1D convolution layers from (in_ch, out_ch, kernel, activation) specs."""
    def __init__(self, layer_spec):
        super().__init__()
        layers = []

        for in_ch, out_ch, k, act in layer_spec:
            layers.append(CausalConv1d(in_ch, out_ch, k))

            if act:
                layers.append(getattr(nn, act)())

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        # x: (batch, channels, time)
        return self.model(x)

# ===== Recurrent Layers ===== #
    
class GRUCellBase(nn.GRUCell):
    """GRU cell with custom initialization and optional state clipping."""
    def __init__(
        self,
        input_size,
        hidden_size,
        clip_value=float("inf"),
        shared_scale=False,
    ):
        super().__init__(input_size, hidden_size, bias=True)
        self.bias_hh.requires_grad = False
        self.clip_value = clip_value
        self._reset_parameters(shared_scale)

    def _reset_parameters(self, shared_scale):
        if shared_scale:
            ih_scale = self.input_size + self.hidden_size
            hh_scale = self.input_size + self.hidden_size
        else:
            ih_scale = self.input_size
            hh_scale = self.hidden_size

        nn.init.normal_(self.weight_ih, std=1 / math.sqrt(ih_scale))
        nn.init.normal_(self.weight_hh, std=1 / math.sqrt(hh_scale))

        nn.init.ones_(self.bias_ih)
        self.bias_ih.data[-self.hidden_size:] = 0.0
        nn.init.zeros_(self.bias_hh)

    def forward(self, input: torch.Tensor, hidden: torch.Tensor):            
        x_all = input @ self.weight_ih.T + self.bias_ih
        x_z, x_r, x_n = torch.chunk(x_all, chunks=3, dim=1)
        split_dims = [2 * self.hidden_size, self.hidden_size]
        weight_hh_zr, weight_hh_n = torch.split(self.weight_hh, split_dims)
        bias_hh_zr, bias_hh_n = torch.split(self.bias_hh, split_dims)
        h_all = hidden @ weight_hh_zr.T + bias_hh_zr
        h_z, h_r = torch.chunk(h_all, chunks=2, dim=1)
        z = torch.sigmoid(x_z + h_z)
        r = torch.sigmoid(x_r + h_r)
        h_n = (r * hidden) @ weight_hh_n.T + bias_hh_n
        n = torch.tanh(x_n + h_n)
        hidden = z * hidden + (1 - z) * n
        hidden = torch.clamp(hidden, -self.clip_value, self.clip_value)
        return hidden

class GRUBase(nn.Module):
    """GRU layer wrapping GRUCellBase with manual time-stepping."""
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        clip_value: float = float("inf"),
    ):
        super().__init__()
        self.cell = GRUCellBase(
            input_size, hidden_size, clip_value=clip_value, shared_scale=True
        )

    def forward(self, input: torch.Tensor, h_0: torch.Tensor):
        hidden = h_0
        input = torch.transpose(input, 0, 1)
        output = []
        for input_step in input:
            hidden = self.cell(input_step, hidden)
            output.append(hidden)
        output = torch.stack(output, dim=1)
        return output, hidden

class BiGRUBase(nn.Module):
    """Bidirectional GRU concatenating forward and backward outputs."""
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        clip_value: float = float("inf"),
    ):
        super().__init__()
        self.fwd_gru = GRUBase(input_size, hidden_size, clip_value=clip_value)
        self.bwd_gru = GRUBase(input_size, hidden_size, clip_value=clip_value)

    def forward(self, input: torch.Tensor, h_0: torch.Tensor):
        h0_fwd, h0_bwd = h_0
        input_fwd = input
        input_bwd = torch.flip(input, [1])
        output_fwd, hn_fwd = self.fwd_gru(input_fwd, h0_fwd)
        output_bwd, hn_bwd = self.bwd_gru(input_bwd, h0_bwd)
        output_bwd = torch.flip(output_bwd, [1])
        output = torch.cat([output_fwd, output_bwd], dim=2)
        h_n = torch.stack([hn_fwd, hn_bwd])
        return output, h_n

# ===== Device ===== #

def check_cuda():
    """Raise a clear error unless PyTorch can run a computation on a CUDA GPU.

    `torch.cuda.is_available()` alone can be True on a machine whose driver cannot
    actually run kernels, so this also runs one small operation on the GPU.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "MR-LFADS training needs a CUDA GPU, but PyTorch cannot find one "
            f"(torch {torch.__version__}, built with CUDA {torch.version.cuda}). "
            "Check that an NVIDIA GPU and driver are present (`nvidia-smi`) and that the "
            "installed torch build includes CUDA (a CPU-only build shows CUDA None)."
        )
    try:
        x = torch.ones(8, device="cuda")
        (x * 2).sum().item()
    except RuntimeError as err:
        raise RuntimeError(
            f"A CUDA GPU was found ({torch.cuda.get_device_name(0)}) but PyTorch could not "
            f"run a computation on it: {err}. This usually means the NVIDIA driver is too "
            f"old for the CUDA version torch was built with ({torch.version.cuda})."
        ) from err


# ===== Distributions ===== #

# Added to every posterior standard deviation, both when the KL is computed
# (make_posterior) and when inferred inputs and messages are sampled by hand
# (SRDecoder, Communicator), so the sample comes from the same distribution the
# KL penalizes.
POST_STD_OFFSET = 1e-2

class MultivariateNormal(nn.Module):
    """
    Diagonal multivariate normal distribution for computing KL divergence.

    Treats variance as learnable or fixed parameter depending on var_requires_grad.
    """
    def __init__(
        self,
        mean: float,
        variance: float,
        shape: int,
        var_requires_grad: bool = True,
    ):
        super().__init__()
        means = torch.ones(shape) * mean
        logvars = torch.log(torch.ones(shape) * variance)
        self.mean = nn.Parameter(means, requires_grad=False)
        self.logvar = nn.Parameter(logvars, requires_grad=var_requires_grad)

    def make_posterior(self, post_mean, post_std):
        post_mean = torch.nan_to_num(post_mean, posinf=1e3, neginf=-1e3)
        post_std = torch.nan_to_num(post_std, posinf=1e3, neginf=-1e3) + POST_STD_OFFSET
        return Independent(Normal(post_mean, post_std), 1)

    def forward(self, post_mean, post_std):
        posterior = self.make_posterior(post_mean, post_std)
        
        prior_std = torch.exp(0.5 * self.logvar)
        prior = Independent(Normal(self.mean, prior_std), 1)
        
        kl_batch = kl_divergence(posterior, prior) # returns arr.shape[:-1], e.g. (B,T) for (B,T,N)
        # If kl_batch.shape has a time component, sum across that dimension
        if len(kl_batch.shape) > 1:
            kl_batch = torch.sum(kl_batch, dim=1)
        return torch.mean(kl_batch)
    
    def kl_divergence_by_component(self, post_mean, post_std, com_dim, tpe="mean"):
        post_mean = torch.split(post_mean, com_dim, dim=2)
        post_std = torch.split(post_std, com_dim, dim=2)
        prior_std = torch.split(torch.exp(0.5 * self.logvar), com_dim)
        prior_mean = torch.split(self.mean, com_dim)
        
        kls = []
        for i in range(len(post_mean)):
            posterior = self.make_posterior(post_mean[i], post_std[i])
            prior = Independent(Normal(prior_mean[i], prior_std[i]), 1)
            
            if tpe == "mean":
                kls.append(kl_divergence(posterior, prior).mean().item())
            elif tpe == "seq":
                kls.append(kl_divergence(posterior, prior).mean(dim=0))
            elif tpe == "all":
                kls.append(kl_divergence(posterior, prior))
            else:
                raise ValueError()
        return kls

# ----- Goodness-of-fit helpers shared by Poisson and Gaussian ----- #
#
# Two scores are provided by each output distribution:
#
# pseudo_r2   Deviance-based R^2:  1 - D(model) / D(null)
#             D is the deviance (2 x log-likelihood gap to the saturated model), which is
#             always >= 0. The null predicts each neuron's mean over trials and time.
#             For a Gaussian with fixed variance the deviance is the squared error, so
#             this reduces to the classical 1 - SSE/SST.
#             Range: 1 = perfect, 0 = no better than the per-neuron mean, < 0 = worse.
#
# mcfadden_r2 Likelihood-ratio R^2:  1 - NLL(model) / NLL(null)
#             Uses the full NLL of the fitted output distribution. The null is the mean
#             over `null_dims` (default: trials, i.e. the PSTH null). Well defined for
#             Poisson (NLL >= 0). For a Gaussian the NLL of a density can be negative,
#             so the ratio is not bounded; prefer pseudo_r2 for continuous data.
#
# Both reduce as a ratio of sums: 'mean' sums over everything and returns a float;
# 'neuron' sums over (batch, time) and returns a numpy array of shape (neurons,).

def _ratio_r2(loss_model, loss_null, reduction="mean"):
    """Return 1 - sum(loss_model) / sum(loss_null), over all elements or per neuron."""
    if reduction == "mean":
        return (1 - loss_model.sum() / loss_null.sum()).item()
    elif reduction == "neuron":
        r2 = 1 - loss_model.sum(dim=(0, 1)) / loss_null.sum(dim=(0, 1))
        return r2.detach().cpu().numpy()
    raise ValueError(f"Unknown reduction {reduction!r}; expected 'mean' or 'neuron'.")

def _poisson_deviance(y, mu, eps=1e-8):
    """Elementwise Poisson deviance 2 * [y log(y/mu) - (y - mu)], with 0 log 0 = 0."""
    mu = mu.clamp_min(eps)
    return 2 * (torch.xlogy(y, y / mu) - (y - mu))


class Poisson:
    """Poisson distribution for spike count data with log-input parameterization."""
    def __init__(self):
        self.n_params = 1
        self.name = "poisson"

    def __call__(self, data, output_params):
        """Compute Poisson NLL loss."""
        return self.compute_loss(data, self.unbind(output_params))

    def unbind(self, output_params):
        return torch.unsqueeze(output_params, dim=-1)
    
    def mean(self, x): return torch.exp(x)

    def compute_loss(self, data, output_params):
        return F.poisson_nll_loss(
            output_params[..., 0],
            data,
            full=True,
            reduction="none",
            log_input=True,
        )

    def compute_means(self, output_params):
        return torch.exp(output_params[..., 0])
    
    def pseudo_r2(self, data, output_params, reduction="mean", eps=1e-8):
        """Deviance R^2 against a per-neuron constant-rate null (see module notes above)."""
        data = data.to(torch.float)
        rates = self.compute_means(self.unbind(output_params))
        rates_null = data.mean(dim=(0, 1), keepdim=True).expand_as(data)
        return _ratio_r2(
            _poisson_deviance(data, rates, eps),
            _poisson_deviance(data, rates_null, eps),
            reduction,
        )

    def mcfadden_r2(self, data, output_params, reduction="mean", null_dims=(0,), eps=1e-8):
        """Likelihood-ratio R^2 against the mean over `null_dims` (default: PSTH null)."""
        data = data.to(torch.float)
        nll_model = self(data, output_params)
        rates_null = data.mean(dim=null_dims, keepdim=True).clamp_min(eps).expand_as(data)
        nll_null = F.poisson_nll_loss(
            torch.log(rates_null),
            data,
            log_input=True,
            full=True,
            reduction="none",
        )
        return _ratio_r2(nll_model, nll_null, reduction)

        
class Gaussian:
    """Gaussian distribution with mean and log-variance parameters."""
    def __init__(self):
        self.n_params = 2
        self.name = "gaussian"

    def __call__(self, data, output_params):
        """Compute Gaussian NLL loss."""
        return self.compute_loss(data, self.unbind(output_params))

    def unbind(self, output_params):
        means, logvars = torch.chunk(output_params, 2, -1)
        return torch.stack([means, logvars], -1)

    def compute_loss(self, data, output_params):
        means, logvars = torch.unbind(output_params, axis=-1)
        recon_all = F.gaussian_nll_loss(
            input=means, target=data, var=torch.exp(logvars), reduction="none"
        )
        return recon_all

    def compute_means(self, output_params):
        return output_params[..., 0]
    
    def pseudo_r2(self, data, output_params, reduction="mean"):
        """Deviance R^2 (= 1 - SSE/SST on the means) against a per-neuron mean null."""
        data = data.to(torch.float)
        means = self.compute_means(self.unbind(output_params))
        means_null = data.mean(dim=(0, 1), keepdim=True).expand_as(data)
        return _ratio_r2((data - means) ** 2, (data - means_null) ** 2, reduction)

    def mcfadden_r2(
        self,
        data,
        output_params,
        reduction="mean",
        null_dims=(0,),
        use_data_vars=False,
    ):
        """Likelihood-ratio R^2 against the mean over `null_dims` (default: PSTH null).

        The null variance is the model's own predicted variance (`use_data_vars=False`)
        or the data variance over `null_dims` (`use_data_vars=True`). Gaussian NLLs can
        be negative, so this score is not bounded; prefer `pseudo_r2`.
        """
        data = data.to(torch.float)
        means, logvars = torch.unbind(self.unbind(output_params), dim=-1)
        vars = torch.exp(logvars)

        nll_model = F.gaussian_nll_loss(
            input=means, target=data, var=vars, full=True, reduction="none",
        )

        mean_null = data.mean(dim=null_dims, keepdim=True).expand_as(data)
        if use_data_vars:
            var_null = data.var(dim=null_dims, keepdim=True, unbiased=False)
            var_null = var_null.clamp_min(1e-8).expand_as(data)
        else:
            var_null = vars
        nll_null = F.gaussian_nll_loss(
            input=mean_null, target=data, var=var_null, full=True, reduction="none",
        )
        return _ratio_r2(nll_model, nll_null, reduction)

    
# ===== Metrics ===== #

class EMAMetric(Metric):
    """Exponentially smoothed metric with batch-weighted averaging."""
    def __init__(self, momentum: float = 0.9, **kwargs):
        super().__init__(**kwargs)

        self.momentum = momentum
        self.add_state("total", default=torch.tensor(0.0))
        self.add_state("n_samples", default=torch.tensor(0))
        self._ema_state = torch.tensor(float("nan"))

    def update(self, metric_value: torch.Tensor, batch_n: int) -> None:
        self.total += metric_value * batch_n
        self.n_samples += batch_n

    def compute(self) -> torch.Tensor:
        current_mean = self.total / self.n_samples
        if torch.isnan(self._ema_state):
            self._ema_state = current_mean

        smoothed_value = (
            self.momentum * self._ema_state
            + (1.0 - self.momentum) * current_mean
        )
        self._ema_state = smoothed_value
        return smoothed_value
    
def det(x):
    """Detach tensor from computation graph, pass through non-tensors unchanged."""
    return x.detach() if torch.is_tensor(x) else x
