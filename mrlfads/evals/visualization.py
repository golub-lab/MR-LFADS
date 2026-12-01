"""Visualization utilities for MR-LFADS model outputs and quality control.

Reconstruction visualization
----------------------------
plot_heldin_recon:
    Plot reconstructed vs ground-truth activity for held-in neurons across areas.
plot_heldout_recon:
    Plot reconstructed vs ground-truth activity for held-out neurons across areas.

Quality control
---------------
plot_qc:
    Multi-panel quality control figure with BPS heatmaps and channel norm plots.

Connectivity visualization
--------------------------
plot_anatomy:
    Network diagram showing communication structure weighted by KL divergence.
"""

import io
import os
import numpy as np
import torch
import torch.nn
import seaborn as sns
import networkx as nx
import pytorch_lightning as pl
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter1d
import mrlfads.utils.visualization_utils as vis
from mrlfads.evals.metrics import bits_per_spike_summary

def _predicted_means(area, output_params):
    """Map an area's output parameters (batch, time, neurons * n_params) to predicted means.

    Works for both output distributions: Poisson log-rates -> rates, Gaussian
    (means, logvars) -> means.
    """
    dist = area.output_dist
    return dist.compute_means(dist.unbind(output_params)).cpu().detach().numpy()

def _time_slice(end):
    """`end=-1` (the old default) or None plots every time step."""
    return slice(None) if end is None or end == -1 else slice(None, end)

def plot_heldin_recon(model, indices=None, s=0, b=0, color='b', smooth=False, end=None):
    """Plot reconstructed and ground-truth activity traces for selected neurons.

    Args:
        model: `MRLFADS` class.
        indices: Optional neuron indices to plot. May be:
            - None: plot the first five neurons in each area,
            - list: use the same neuron indices for all areas,
            - dict: map area name to a list of neuron indices.
        s: Session index to visualize.
        b: Batch (trial) index to visualize.
        color: Line color for reconstructed traces.
        smooth: If True, apply temporal smoothing to the true traces.
        end: Final time index (exclusive) to plot, or None for all time steps.
    """
    ic_enc_seq_len = model.hparams.ic_enc_seq_len
    ts = _time_slice(end)

    # Neuron indices to plot, per area
    if indices is None:
        indices_dict = {an: np.arange(5).astype(int) for an in model.area_names}
    elif isinstance(indices, dict):
        indices_dict = indices
    else:
        indices_dict = {an: list(indices) for an in model.area_names}

    num_rows = max(len(v) for v in indices_dict.values())
    num_cols = len(model.areas)
    fig, axs = plt.subplots(num_rows, num_cols, figsize=(3 * num_cols, 2 * num_rows), squeeze=False, sharex=True)
    for ia, (area_name, area) in enumerate(model.areas.items()):
        true = model.raw_batch[s].encod_data[area_name][:, ic_enc_seq_len:].cpu().detach().numpy()
        recon = _predicted_means(area, model.outputs[area_name][s])

        if smooth:
            smoothing_func = lambda x: gaussian_filter1d(x.astype(float), sigma=10)
        else:
            smoothing_func = lambda x: x

        for j, nn in enumerate(indices_dict[area_name]):
            axs[j, ia].plot(smoothing_func(true[b, ts, nn]), color='k')
            axs[j, ia].plot(recon[b, ts, nn], color=color, linestyle='--')
            vis.set_invisible(axs[j, ia])
            axs[j, ia].set_ylabel(f'Neuron {nn}')

    vis.common_col_title(fig, model.area_names, axs.shape)

def plot_heldout_recon(model, s=0, b=0, color='b', smooth=False, end=None):
    """Plot reconstructed vs ground-truth activity for held-out neurons.

    Creates a multi-panel figure showing time-series traces for all held-out neurons
    across all brain areas. Ground-truth in black, reconstruction in color (dashed).

    Args:
        model: MRLFADS model instance.
        s: Session index to visualize.
        b: Batch (trial) index to visualize.
        color: Line color for reconstructed traces.
        smooth: If True, apply Gaussian smoothing (sigma=10) to ground-truth traces.
        end: Final time index (exclusive) to plot, or None for all time steps.
    """
    if len(model.hparams.hn_indices) == 0:
        raise ValueError("Model was trained without held-out neurons (hn_indices is empty).")
    ic_enc_seq_len = model.hparams.ic_enc_seq_len
    ts = _time_slice(end)

    num_rows = max(1, max(len(model.hparams.hn_indices[an][s]) for an in model.area_names))
    num_cols = len(model.areas)
    fig, axs = plt.subplots(num_rows, num_cols, figsize=(3 * num_cols, 2 * num_rows), squeeze=False)
    for ia, (area_name, area) in enumerate(model.areas.items()):
        true = model.raw_batch[s].encod_data[area_name][:, ic_enc_seq_len:].cpu().detach().numpy()
        recon = _predicted_means(area, model.preds[area_name][s])  # columns follow hn_indices order

        if smooth:
            smoothing_func = lambda x: gaussian_filter1d(x.astype(float), sigma=10)
        else:
            smoothing_func = lambda x: x

        for j, nn in enumerate(model.hparams.hn_indices[area_name][s]):
            axs[j, ia].plot(smoothing_func(true[b, ts, nn]), color='k')
            axs[j, ia].plot(recon[b, ts, j], color=color, linestyle='--')
            vis.set_invisible(axs[j, ia])
            axs[j, ia].set_ylabel(f'Neuron {nn}')

    vis.common_col_title(fig, model.area_names, axs.shape)

def plot_anatomy(model, ax=None, save=None, last=None, co_scale=1):
    """Visualize model connectivity structure as a network diagram.

    Creates a directed graph showing communication between brain areas, inferred
    inputs, and global variables. Edge weights are derived from KL divergence
    (log-transformed) and normalized for visualization.

    Args:
        model: MRLFADS model instance (must have ≥2 areas).
        ax: Matplotlib axis to plot on, or None to create new figure.
        save: If provided, saves figure to ./{save}.png.
        last: Number of characters to keep from area names (for abbreviation).
        co_scale: Scaling factor for inferred input KL divergence.

    Returns:
        kl_weight_dict: Dict mapping (source, target) tuples to log-KL weights.
            Special sources: "Other" (inferred inputs), "Global" (global variables).
    """
    kl_weight_dict = {}
    num_areas = len(model.areas)
    if num_areas < 2: return

    model.to("cuda")
    for area_name, area in model.areas.items():
        if area.hparams.use_con:
            co_mean, co_std = torch.split(model.save_var[area_name].co_params, area.hparams.co_dim, dim=2)
            co_kl = np.log(area.co_prior(co_mean, co_std).item()) * co_scale # scale is already multiplied
        else:
            co_kl = 0

        com_mean, com_std = torch.split(model.save_var[area_name].com_params, area.hparams.com_dim * (num_areas-1), dim=2)
        com_kl = np.log(np.array(area.com_prior.kl_divergence_by_component(com_mean, com_std, area.hparams.com_dim, tpe='mean')))

        other_areas = model.area_names.copy()
        other_areas.remove(area_name)
        for io, other_area in enumerate(other_areas):
            kl_weight_dict[(other_area[:last], area_name[:last])] = com_kl[io]

        # Inferred inputs
        kl_weight_dict[("Other", area_name[:last])] = co_kl

        # Global area
        if model.hparams.gv_dim > 0:
            gv_mean, gv_std = torch.split(model.save_var[area_name].gv_params, model.hparams.gv_dim, dim=2)
            gv_kl = np.sum(np.log(model.global_area.gv_prior(gv_mean, gv_std).cpu().detach().numpy()))
            kl_weight_dict[("Global", area_name[:last])] = gv_kl

    # Create Digraph
    color_choice = ["black", "red", "green"]
    G = nx.DiGraph()
    for edge, weight in kl_weight_dict.items():
        G.add_edge(edge[0], edge[1], weight=weight)
    pos = nx.circular_layout(G)
    edges = G.edges()
    weights = np.array([kl_weight_dict[edge] for edge in edges])
    colors = np.array([color_choice[
        int(("Other" in edge) or ("Global" in edge)) * (int("Global" in edge) + 1)
    ] for edge in edges])

    # Normalize and scale weights
    weights -= np.min(weights)
    weights /= np.max(weights)
    weights += 0.1
    weights *= 5

    if not ax: fig, ax = plt.subplots(1, 1)
    nx.draw(G, pos, with_labels=True, node_size=800, node_color='skyblue', font_weight='bold', connectionstyle='arc3, rad = 0.1', width=weights, edge_color=colors, ax=ax)
    plt.tight_layout()

    if save: plt.savefig(f"./{save}.png")
    return kl_weight_dict

def plot_qc(model):
    """Plot quality control metrics for MRLFADS models.

    Creates a multi-panel figure with:
    - Top row: BPS heatmaps for held-in and held-out neurons (sessions x areas)
    - Bottom rows: Norm plots for inferred input channels (all areas) and
      communication channels (per target area)

    Args:
        model: `MRLFADS` class with trained model state.

    Returns:
        fig: Matplotlib figure object.
    """
    hps = model.hparams
    num_areas = len(model.area_names)

    # Get all sessions
    sessions = sorted(model.raw_batch.keys())
    num_sessions = len(sessions)

    # Calculate BPS for all sessions and areas
    bps_heldin_matrix = np.zeros((num_sessions, num_areas))
    bps_holdout_matrix = np.zeros((num_sessions, num_areas))

    for s_idx, s in enumerate(sessions):
        bps_heldin, bps_holdout = bits_per_spike_summary(
            model, reduction='mean', sess=s, batches=None
        )
        for a_idx, area_name in enumerate(model.area_names):
            bps_heldin_matrix[s_idx, a_idx] = bps_heldin[area_name]
            bps_holdout_matrix[s_idx, a_idx] = bps_holdout.get(area_name, np.nan)

    # Calculate norms for inferred inputs and communication channels
    # Extract volumes (batch, time, channels) for each area
    inferred_input_norms = []
    # comm_norms_by_target[target_area][source_area] = list of norms
    comm_norms_by_target = {area_name: {} for area_name in model.area_names}

    for ia, (area_name, area) in enumerate(model.areas.items()):
        ahps = area.hparams
        inputs = model.save_var[area_name].inputs.detach().cpu()
        ci_dim, com_dim, co_dim = ahps.ci_dim, ahps.com_dim, ahps.co_dim

        # Split inputs into components
        _, com, co = torch.split(
            inputs,
            [ci_dim, com_dim * hps.num_other_areas, co_dim],
            dim=2
        )

        # Compute trial-time norm for each inferred input channel
        if co_dim > 0:
            co_np = co.numpy()  # (batch, time, co_dim)
            for ch in range(co_dim):
                # Norm over batch and time dimensions
                norm = np.linalg.norm(co_np[:, :, ch])
                inferred_input_norms.append(norm)

        # Compute trial-time norm for each communication channel (per source area)
        if com_dim > 0 and hps.num_other_areas > 0:
            com_np = com.numpy()  # (batch, time, com_dim * num_other_areas)

            # Get list of other area names (sources) for this target
            other_area_names = model.area_names.copy()
            other_area_names.pop(ia)

            # For each source area communicating to this target area
            for ioa, source_area_name in enumerate(other_area_names):
                com_from_source = com_np[:, :, com_dim * ioa: com_dim * (ioa + 1)]
                source_norms = []
                for ch in range(com_dim):
                    norm = np.linalg.norm(com_from_source[:, :, ch])
                    source_norms.append(norm)
                comm_norms_by_target[area_name][source_area_name] = np.array(source_norms)

    # Sort norms in descending order
    inferred_input_norms = np.array(inferred_input_norms)
    inferred_input_norms_sorted = np.sort(inferred_input_norms)[::-1]

    # Sort communication norms for each source→target pair
    for target_area in model.area_names:
        for source_area in comm_norms_by_target[target_area]:
            comm_norms_by_target[target_area][source_area] = np.sort(
                comm_norms_by_target[target_area][source_area]
            )[::-1]

    # Determine figure size: 2 columns, variable rows
    # Row 0: BPS heatmaps (heldin, holdout)
    # Row 1+: inferred input norms (left), communication norms per area (right, stacked)
    n_rows = 1 + max(1, num_areas)  # At least 2 rows
    n_cols = 2

    fig, axs = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 4 * n_rows))
    axs = axs.reshape(n_rows, n_cols)

    # Plot 1: BPS heldin heatmap at (0, 0)
    sns.heatmap(
        bps_heldin_matrix,
        annot=True,
        fmt='.2f',
        cmap='viridis',
        xticklabels=model.area_names,
        yticklabels=[f'Sess {s}' for s in sessions],
        ax=axs[0, 0],
        cbar_kws={'label': 'BPS'}
    )
    axs[0, 0].set_title('BPS - Held-in Neurons')
    axs[0, 0].set_xlabel('Area')
    axs[0, 0].set_ylabel('Session')

    # Plot 2: BPS holdout heatmap at (0, 1)
    sns.heatmap(
        bps_holdout_matrix,
        annot=True,
        fmt='.2f',
        cmap='viridis',
        xticklabels=model.area_names,
        yticklabels=[f'Sess {s}' for s in sessions],
        ax=axs[0, 1],
        cbar_kws={'label': 'BPS'}
    )
    axs[0, 1].set_title('BPS - Held-out Neurons')
    axs[0, 1].set_xlabel('Area')
    axs[0, 1].set_ylabel('Session')

    # Plot 3: Inferred input channel norms at (1, 0)
    if len(inferred_input_norms_sorted) > 0:
        axs[1, 0].plot(
            inferred_input_norms_sorted,
            marker='.',
            linestyle='',
            color='blue',
            alpha=0.6
        )
        axs[1, 0].set_title('Inferred Input Channel Norms (All Areas)')
        axs[1, 0].set_xlabel('Channel Rank')
        axs[1, 0].set_ylabel('L2 Norm')
    else:
        axs[1, 0].text(0.5, 0.5, 'No inferred input channels',
                       ha='center', va='center', transform=axs[1, 0].transAxes)
        axs[1, 0].set_title('Inferred Input Channel Norms')

    # Plot 4: Communication channel norms (one plot per target area)
    # Stack them vertically in the right column starting from row 1
    # Use different colors for each source area
    colors = sns.color_palette("husl", num_areas)

    for ia, target_area in enumerate(model.area_names):
        row_idx = 1 + ia
        if row_idx < n_rows:
            ax = axs[row_idx, 1]
            source_dict = comm_norms_by_target[target_area]

            if len(source_dict) > 0:
                # Plot each source area with a different color
                for source_idx, (source_area, norms) in enumerate(source_dict.items()):
                    ax.plot(
                        norms,
                        marker='.',
                        linestyle='',
                        color=colors[source_idx],
                        alpha=0.7,
                        label=source_area
                    )
                ax.set_title(f'Communication Channel Norms → {target_area}')
                ax.set_xlabel('Channel Rank')
                ax.set_ylabel('L2 Norm')
                ax.legend(loc='best', fontsize='small')
            else:
                ax.text(0.5, 0.5, 'No communication channels',
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'Communication Channel Norms → {target_area}')

    # Hide any unused subplots
    for i in range(1 + num_areas, n_rows):
        axs[i, 1].axis('off')

    plt.tight_layout()
    return fig
