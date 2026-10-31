"""
PyTorch Lightning callbacks for MR-LFADS training and visualization.

This module provides callback classes that integrate with PyTorch Lightning's training loop
to log metrics, generate diagnostic plots, and perform initialization routines during
MR-LFADS model training and validation.

Callbacks are organized into several functional groups:
- Core callback infrastructure (OnEpochEndCalls, Hooks, DelayedEarlyStopping)
- Logging and metrics tracking (Log, ProctorSummaryPlot, TimerPlot)
- Neural activity visualization (InferredRatesPlot, InferredPredsPlot, PSTHPlot)
- Communication visualization (CommunicationPSTHPlot, ModulatedCommunicationPlot)
- Quality control and diagnostics (QCPlot, AnatomyPlot, ICPlot, GradientNormPlot)
- Initialization and setup (ComputeInitWeights, get_maximum_activity_units, get_conditions)

Main Classes
------------
OnEpochEndCalls
    Orchestrates execution of multiple callbacks at epoch end for training/validation.
Hooks
    Executes callbacks at specific training hooks (e.g., after backward pass).
DelayedEarlyStopping
    Early stopping that only activates after a specified epoch threshold.
Log
    Tracks and aggregates metrics from TensorBoard logs during training.
ProctorSummaryPlot
    Comprehensive summary plot showing learning rate, KL ramps, and per-area losses.
InferredRatesPlot
    Compares model-inferred firing rates against smoothed spike data for hold-in neurons.
InferredPredsPlot
    Visualizes predictions for held-out neurons against ground truth spike data.
PSTHPlot
    Plots peri-stimulus time histograms (PSTHs) for all areas across conditions.
CommunicationPSTHPlot
    Shows inferred inputs and communication variables across trial conditions.
ModulatedCommunicationPlot
    Tracks evolution of communication weight norms during training.
ComputeInitWeights
    Initializes readin/readout weights via PCA on condition-averaged PSTHs.
QCPlot
    Quality control plots including bits-per-spike metrics and channel statistics.
AnatomyPlot
    Visualizes anatomical structure of multi-area connectivity.
GradientNormPlot
    Monitors gradient norms across model components during training.
"""

import io
import os
import math
import time
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import torch
import pytorch_lightning as pl
from PIL import Image
from collections import defaultdict
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from scipy.ndimage import gaussian_filter1d
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import mrlfads.utils.visualization_utils as vis
import mrlfads.utils.dir_utils as nav
from mrlfads.evals.visualization import plot_anatomy, plot_qc
from mrlfads.utils.common_utils import batch_smoothing_func

plt.switch_backend("Agg")
SAVE_DIR = "./graphs"

# ===== Main class ===== #

class DelayedEarlyStopping(EarlyStopping):
    """
    Early stopping callback that only activates after a specified training epoch.

    Prevents premature termination during early epochs when metrics may be unstable.
    """
    def __init__(self, start_epoch=350, **kwargs):
        super().__init__(**kwargs)
        self.start_epoch = start_epoch

    def _run_early_stopping_check(self, trainer):
        if trainer.current_epoch < self.start_epoch:
            return

        super()._run_early_stopping_check(trainer)
        
class BestModelCheckpoint(ModelCheckpoint):
    """
    Model checkpoint callback with custom state key for tracking best models.

    Allows multiple checkpoint callbacks with different monitoring criteria.
    """
    @property
    def state_key(self):
        return "BestModelCheckpoint"

class OnEpochEndCalls(pl.Callback):
    """
    Orchestrates execution of multiple callbacks at epoch end for training/validation.

    Executes callbacks sequentially, passing metrics from earlier callbacks (e.g., Log)
    as kwargs to later callbacks for visualization and analysis.
    """
    def __init__(self,
                 callbacks: list,
                 priority: int = 1):
        self.priority = priority
        self.callbacks = callbacks
        os.makedirs(SAVE_DIR, exist_ok=True)
        
    def run(self, trainer, pl_module, step_type):
        kwargs = {"step_type": step_type}
        for i, callback in enumerate(self.callbacks):
            # Use log if present as kwargs
            if callback.name == "log":
                kwargs["metrics"] = callback.run(trainer, pl_module)
            
            # run callback according to step_type
            if step_type in callback.run_steps:
                new_kwargs = callback.run(trainer, pl_module, **kwargs)
                
    def on_train_epoch_end(self, trainer, pl_module):
        self.run(trainer, pl_module, "train")
            
    def on_validation_epoch_end(self, trainer, pl_module):
        self.run(trainer, pl_module, "valid")

class Hooks(pl.Callback):
    """
    Executes callbacks at specific training hooks beyond epoch boundaries.

    Enables callback execution at fine-grained events like after backward pass.
    """
    def __init__(self,
                 callbacks: list,
                 priority: int = 1):
        self.priority = priority
        self.callbacks = callbacks
        os.makedirs(SAVE_DIR, exist_ok=True)

    def run(self, trainer, pl_module, step_type):
        kwargs = {"step_type": step_type}
        for i, callback in enumerate(self.callbacks):
            # run callback according to step_type
            if step_type in callback.run_steps:
                new_kwargs = callback.run(trainer, pl_module, **kwargs)

    def on_after_backward(self, trainer, pl_module):
        self.run(trainer, pl_module, "on_after_backward")

# ===== Logs, metrics ===== #

class Log:
    """
    Tracks and aggregates training metrics from PyTorch Lightning and TensorBoard.

    Collects metrics at each epoch and reads scalar metrics from TensorBoard event files.
    Designed to run first in callback chain so later callbacks can access metrics.
    """
    def __init__(self,
                 tags: list = [],
                 run_steps: list = ["train", "valid"]
                ):
        self.name = "log"
        self.run_steps = run_steps
        self.metrics = defaultdict(list)
        self.tags = tags
    
    def run(self, trainer, pl_module, **kwargs):
        new_metrics = trainer.logged_metrics
        self._update_dict(self.metrics, new_metrics)
        
        # Find tensorboard logger
        tb_logger = next(
            (l for l in trainer.loggers if isinstance(l, TensorBoardLogger)),
            None,
        )
        assert tb_logger is not None, "TensorBoardLogger not found in trainer.loggers."
        log_dir = tb_logger.log_dir
        
        event_acc = EventAccumulator(log_dir)
        event_acc.Reload()
        for tag in self.tags:
            if tag in event_acc.Tags()["scalars"]:
                scalar_events = event_acc.Scalars(tag)
                values = [event.value for event in scalar_events]
                self.metrics[tag] = values
            else:
                self.metrics[tag] = []
        return self.metrics
        
    def _update_dict(self, old_dict, new_dict):
        for key, value in new_dict.items():
            old_dict[key].append(value.item())
            
class ProctorSummaryPlot:
    """
    Comprehensive training summary for multi-area MR-LFADS models.

    Creates 4×2 subplot grid showing learning rate, KL ramp schedules, and per-area
    loss components (reconstruction, holdout, KL divergences, L2 regularization).
    """
    def __init__(self, log_every_n_epochs=10, run_steps=["valid"]):
        self.name = "proctor_summary_plot"
        self.run_steps = run_steps
        self.log_every_n_epochs = log_every_n_epochs
        self.count = 0
        self.corrs = {}
        
    def run(self, trainer, pl_module, **kwargs):
        # Check for conditions to not run
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return
        if self.count < 2:
            self.count += 1
            for area_name in pl_module.areas: self.corrs[area_name] = []
            return
        
        # Uses just the first session
        s = 0
        
        # Access hyperparameters
        hps = pl_module.hparams
        epochs = np.arange(0, trainer.max_epochs)
        log_metrics = kwargs["metrics"]
        batches, save_var, outputs = pl_module.current_batch, pl_module.save_var, pl_module.outputs
        seq_len = hps.seq_len - hps.ic_enc_seq_len
    
        # Create subplots
        n_rows, n_cols = 4, 2
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            sharex=False,
            sharey=False,
            figsize=(3 * n_cols, 2 * n_rows),
        )
        vis.common_label(fig, "epochs", "")
        
        # Plot lowest possible learning rate
        axes[0][0].plot(log_metrics["lr-AdamW"][1:], "k")
        axes[0][0].set_title("Learning Rate History")
        axes[0][0].set_ylabel("learning rate")
        axes[0][0].set_xlabel("steps")
        
        # Plot KL divergence ramp history
        axes[0][1].plot(log_metrics["valid/kl/ramp/u"][1:], "k", label="u")
        axes[0][1].plot(log_metrics["valid/kl/ramp/m"][1:], "b--", label="m")
        axes[0][1].plot(log_metrics["valid/kl/ramp/g"][1:], "g--", label="g")
        axes[0][1].set_ylabel("KL divergence")
        axes[0][1].set_title("KL Coefficient History")
        axes[0][1].legend()
        
        num_areas = len(pl_module.areas)
        for ia, (area_name, area) in enumerate(pl_module.areas.items()):
            
            axes[1][0].plot(log_metrics[f"valid/{area_name}/recon"][1:], label=area_name)
            axes[1][1].plot(log_metrics[f"valid/{area_name}/hn"][1:], label=area_name)
            axes[2][0].plot(log_metrics[f"valid/{area_name}/kl/co"][1:], label=area_name)
            axes[2][1].plot(log_metrics[f"valid/{area_name}/kl/com"][1:], label=area_name)
            axes[3][0].plot(log_metrics[f"valid/{area_name}/kl/gv"][1:], label=area_name)
            axes[3][1].plot(log_metrics[f"valid/{area_name}/l2"][1:], label=area_name)
            
        axes[1][0].set_title("Reconstruction Loss")
        axes[1][0].legend(fontsize=6)
        axes[1][1].set_title("Holdout Recon Loss")
        axes[1][1].legend(fontsize=6)
        axes[2][0].set_title("KL Divergence Loss (u)")
        axes[2][0].legend(fontsize=6)
        axes[2][1].set_title("KL Divergence Loss (m)")
        axes[2][1].legend(fontsize=6)
        axes[3][0].set_title("KL Divergence Loss (g)")
        axes[3][0].legend(fontsize=6)
        axes[3][1].set_title("L2 Loss") 
        axes[3][1].legend(fontsize=6)
        axes[1][0].set_ylabel("loss") 
        axes[2][0].set_ylabel("loss") 
        axes[3][0].set_ylabel("loss") 
        
        plt.tight_layout()
        plt.savefig(f"{SAVE_DIR}/proctor_summary_plot_epoch{trainer.current_epoch}.png")
        plt.close("all")
        return {}
    

class TimerPlot:
    """
    Tracks and plots per-epoch training time for performance monitoring.

    Records elapsed time between epochs and generates timing history plots.
    """
    def __init__(self, log_every_n_epochs=20, run_steps=["train", "valid"]):
        self.name = "timer_plot"
        self.run_steps = run_steps
        self.log_every_n_epochs = log_every_n_epochs
        self.cur_time = time.perf_counter()
        self.elapsed = []

    def run(self, trainer, pl_module, **kwargs):

        prev_time = self.cur_time
        now = time.perf_counter()
        elapsed = now - prev_time
        self.cur_time = now
        self.elapsed.append(elapsed)

        message = f"EPOCH {trainer.current_epoch}: {elapsed}"
        nav.write_logfile("timer.txt", message)
        
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            fig, ax = plt.subplots(1, 1, figsize=(4,3))
            plt.plot(self.elapsed, 'k.')
            plt.xlabel('Records')
            plt.ylabel('Elapsed Time')
            vis.set_invisible(ax)
            plt.savefig(f"{SAVE_DIR}/timer_plot_epoch{trainer.current_epoch}.png")
            plt.close("all")
        return {}

class ModulatedCommunicationPlot:
    """
    Visualizes evolution of modulated communication weight norms during training.

    Tracks direct message weights (M), rate-modulated weights (M_r), and global
    variable-modulated weights (M_g). Requires models with modulated communication.
    """
    def __init__(self, log_every_n_epochs=10, run_steps=["valid"]):
        self.name = "modulated_communication_plot"
        self.run_steps = run_steps
        self.log_every_n_epochs = log_every_n_epochs

        # key: (area_name, oan)
        # value: list of arrays, each array shape = (com_dim,)
        self.M_norm_history = defaultdict(list)
        self.M_r_norm_history = defaultdict(list)
        self.M_g_norm_history = defaultdict(list)

    def run(self, trainer, pl_module, **kwargs):
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return

        hps = pl_module.hparams

        n_rows, n_cols = len(pl_module.areas), 3
        fig, axs = plt.subplots(
            n_rows,
            n_cols,
            figsize=(3 * n_cols, 2 * n_rows),
        )
        axs = np.asarray(axs).reshape(n_rows, n_cols)

        vis.common_label(fig, "logged epochs", "")

        max_other_areas = max(
            len(area.communicator.other_area_names)
            for area in pl_module.areas.values()
        )
        colors = sns.color_palette("Spectral", max_other_areas)

        for ia, (area_name, area) in enumerate(pl_module.areas.items()):
            ahps = area.hparams
            communicator = area.communicator
            mod_dim = communicator.hparams["mod_dim"]

            for ioa, oan in enumerate(communicator.other_area_names):
                key = (area_name, oan)

                M = communicator.areas_linear[oan].weight.detach().cpu().numpy()[:ahps.com_dim]
                num_neurons = M.shape[-1]

                r_layer = communicator.areas_mod_r[oan].weight.detach().cpu().numpy()
                M_r = r_layer.reshape(
                    2 * ahps.com_dim,
                    mod_dim,
                    -1
                )[:ahps.com_dim, :, :]  # (com_dim, mod_dim, rates)

                g_layer = communicator.areas_mod_g[oan].weight.detach().cpu().numpy()
                M_g = g_layer.reshape(
                    2 * ahps.com_dim,
                    mod_dim,
                    -1
                )[:ahps.com_dim, :, :]  # (com_dim, mod_dim, gv_dim)

                self.M_norm_history[key].append(
                    np.linalg.norm(M, axis=1) / np.sqrt(num_neurons)
                )

                self.M_r_norm_history[key].append(
                    np.linalg.norm(M_r, axis=(1, 2)) / np.sqrt(mod_dim * num_neurons)
                )

                self.M_g_norm_history[key].append(
                    np.linalg.norm(M_g, axis=(1, 2)) / np.sqrt(mod_dim * hps.gv_dim)
                )

                M_hist = np.asarray(self.M_norm_history[key])      # (logged_epochs, com_dim)
                M_r_hist = np.asarray(self.M_r_norm_history[key])  # (logged_epochs, com_dim)
                M_g_hist = np.asarray(self.M_g_norm_history[key])  # (logged_epochs, com_dim)

                for ic in range(ahps.com_dim):
                    axs[ia, 0].plot(
                        M_hist[:, ic],
                        marker="o",
                        linestyle="-",
                        c=colors[ioa],
                        alpha=0.75,
                    )
                    axs[ia, 1].plot(
                        M_r_hist[:, ic],
                        marker="*",
                        linestyle="-",
                        c=colors[ioa],
                        alpha=0.75,
                    )
                    axs[ia, 2].plot(
                        M_g_hist[:, ic],
                        marker="^",
                        linestyle="-",
                        c=colors[ioa],
                        alpha=0.75,
                    )

            axs[ia, 0].set_ylabel(area_name)

        axs[0, 0].set_title("M norm")
        axs[0, 1].set_title("M_r norm")
        axs[0, 2].set_title("M_g norm")

        plt.tight_layout()
        plt.savefig(f"{SAVE_DIR}/{self.name}_epoch{trainer.current_epoch}.png")
        plt.close("all")

        return {}
    
# ===== Visualizations ===== #
    
class InferredRatesPlot:
    """
    Compares model-inferred firing rates against smoothed spike data for hold-in neurons.

    Plots raw spikes, smoothed spike trains, and model-predicted rates across trials
    and neurons. By default plots highest-activity neurons; can optionally plot random.
    """
    def __init__(self, n_samples=3, n_batches=4, log_every_n_epochs=10, plot_first_session=True, smooth=True, plot_random_units=False, run_steps=["valid"]):
        self.name = "inferred_rates_plot"
        self.run_steps = run_steps
        self.n_samples = n_samples
        self.n_batches = n_batches
        self.log_every_n_epochs = log_every_n_epochs
        if smooth:
            self.smoothing_func = lambda x: gaussian_filter1d(x.astype(float), sigma=10)
        else:
            self.smoothing_func = lambda x: x
        self.plot_first_session = plot_first_session
        self.plot_random_units = plot_random_units

    def run(self, trainer, pl_module, **kwargs):
        # Check for conditions to not run
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return
        
        # Get data and session
        batches, save_var, outputs = pl_module.current_batch, pl_module.save_var, pl_module.outputs
        if self.plot_first_session: sessions = [0]
        else: sessions = range(len(batches))
        
        for s in sessions:

            # Get data
            batch = batches[s]
            units = pl_module.maximum_activity_units(s, self.n_samples)
            ic_enc_seq_len = pl_module.hparams.ic_enc_seq_len

            # Create subplots
            n_rows, n_cols = len(pl_module.area_names) * self.n_samples, self.n_batches
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                sharex=True,
                sharey="row",
                figsize=(3 * n_cols, 2 * n_rows),
            )
            vis.common_label(fig, "time step", "rates")
            vis.common_col_title(fig, [f"Batch {i}" for i in range(n_cols)], (n_rows, n_cols))

            # Iterate through areas and take n_sample neurons
            count = 0
            for area_name, area in pl_module.areas.items():
                encod_data = batch.encod_data[area_name].detach().cpu().numpy()[:, ic_enc_seq_len:]
                if area.output_dist.name == "poisson":
                    infer_data = torch.exp(outputs[area_name][s].detach().cpu()).numpy()
                else:
                    infer_data = outputs[area_name][s].detach().cpu().numpy()
                    
                if self.plot_random_units:
                    units_to_plot = np.random.choice(area.hparams.num_neurons[s], size=self.n_samples, replace=False)
                else: 
                    units_to_plot = units[area_name]

                for jn in units_to_plot:

                    for ib in range(self.n_batches):
                        # Plot spikes at negative locations
                        smoothed_value = self.smoothing_func(encod_data[ib, :, jn])
                        y_lim_bottom = - max(smoothed_value) / 2
                        spike_idx = np.nonzero(encod_data[ib, :, jn])
                        spike_loc = np.ones(len(spike_idx)) * y_lim_bottom
                        axes[count][ib].plot(spike_idx, spike_loc, color="darkgray", marker=".")
                        
                        # Plot inferred and smooth data
                        # axes[count][ib].plot(encod_data[ib, :, jn], "gray", alpha=0.5)
                        axes[count][ib].plot(infer_data[ib, :, jn], "b")
                        axes[count][ib].plot(smoothed_value, "k--")

                    axes[count][0].set_ylabel(f"area {area_name}, neuron #{jn}")
                    count += 1

            plt.tight_layout()
            plt.savefig(f"{SAVE_DIR}/inferred_rates_plot_epoch{trainer.current_epoch}_sess{s}.png")
            plt.close("all")
        return {}
    
class InferredPredsPlot:
    """
    Visualizes model predictions for held-out neurons against ground truth.

    Tests generalization and latent representation quality for unobserved neural activity.
    Only runs if holdout neurons are configured (hn_indices non-empty).
    """
    def __init__(self, n_samples=4, n_batches=4, log_every_n_epochs=10, plot_first_session=True, smooth=True, plot_random_units=False, run_steps=["valid"]):
        self.name = "inferred_preds_plot"
        self.run_steps = run_steps
        self.n_samples = n_samples
        self.n_batches = n_batches
        self.log_every_n_epochs = log_every_n_epochs
        if smooth:
            self.smoothing_func = lambda x: gaussian_filter1d(x.astype(float), sigma=10)
        else:
            self.smoothing_func = lambda x: x
        self.plot_first_session = plot_first_session
        self.plot_random_units = plot_random_units

    def run(self, trainer, pl_module, **kwargs):
        # Check for conditions to not run
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return
        if len(pl_module.hparams.hn_indices) == 0:
            return
        
        # Get data and session
        batches, save_var = pl_module.current_batch, pl_module.save_var
        if self.plot_first_session: sessions = [0]
        else: sessions = range(len(batches))
        
        for s in sessions:

            # Get data
            batch = batches[s]
            ic_enc_seq_len = pl_module.hparams.ic_enc_seq_len

            # Create subplots
            n_rows, n_cols = len(pl_module.area_names) * self.n_samples, self.n_batches
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                sharex=True,
                sharey="row",
                figsize=(3 * n_cols, 2 * n_rows),
            )
            vis.common_label(fig, "time step", "rates")
            vis.common_col_title(fig, [f"Batch {i}" for i in range(n_cols)], (n_rows, n_cols))
            axes = axes.reshape(n_rows, n_cols)

            # Iterate through areas and take n_sample neurons
            count = 0
            for area_name, area in pl_module.areas.items():
                encod_data = pl_module.holdout.hn_dict[s][area_name][:, ic_enc_seq_len:].cpu().detach().numpy()
                preds = pl_module.preds[area_name][s].detach().cpu()
                
                if area.output_dist.name == "poisson":
                    infer_data = torch.exp(preds).numpy()
                else:
                    infer_data = preds.numpy()
                    
                units = range(min([self.n_samples, preds.shape[-1]]))
                for jn in units:

                    for ib in range(self.n_batches):
                        # Plot spikes at negative locations
                        smoothed_value = self.smoothing_func(encod_data[ib, :, jn])
                        y_lim_bottom = - max(smoothed_value) / 2
                        spike_idx = np.nonzero(encod_data[ib, :, jn])
                        spike_loc = np.ones(len(spike_idx)) * y_lim_bottom
                        axes[count][ib].plot(spike_idx, spike_loc, color="darkgray", marker=".")
                        
                        # Plot inferred and smooth data
                        axes[count][ib].plot(infer_data[ib, :, jn], "b")
                        axes[count][ib].plot(smoothed_value, "k--")

                    axes[count][0].set_ylabel(f"area {area_name}, neuron #{jn}")
                    count += 1

            plt.tight_layout()
            plt.savefig(f"{SAVE_DIR}/inferred_preds_plot_epoch{trainer.current_epoch}_sess{s}.png")
            plt.close("all")
        return {}

class PSTHPlot:
    """
    Plots peri-stimulus time histograms (PSTHs) for all areas across conditions.

    Shows condition-averaged activity for smoothed spikes and model reconstructions with
    standard deviation bands. Automatically groups trials by condition from metadata.
    """
    def __init__(self, n_samples=3, log_every_n_epochs=10, plot_first_session=True, run_steps=["valid"]):
        self.name = "psth_plot"
        self.run_steps = run_steps
        self.n_samples = n_samples
        self.log_every_n_epochs = log_every_n_epochs
        self.smoothing_func = lambda x: gaussian_filter1d(x.astype(float), sigma=10)
        self.plot_first_session = plot_first_session
        
    def run(self, trainer, pl_module, **kwargs):
        # Check for conditions to not run
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return
        
        # Get data and outputs
        batches, save_var, outputs = pl_module.current_batch, pl_module.save_var, pl_module.outputs
        if self.plot_first_session: sessions = [0]
        else: sessions = range(len(batches))
        
        for s in sessions:
            batch = batches[s]
            units = pl_module.maximum_activity_units(s, self.n_samples)
            categories, cond_indices = pl_module.conditions[s]
            ic_enc_seq_len = pl_module.hparams.ic_enc_seq_len

            # Create subplots
            n_rows, n_cols = len(pl_module.area_names) * self.n_samples, len(categories)
            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                sharex=True,
                sharey="row",
                figsize=(3 * n_cols, 2 * n_rows),
            )

            # For each condition (category):
            for ic, ax_col in enumerate(axes.T):
                count = 0
                included_batches = cond_indices[ic]

                # Iterate through areas and take n_sample neurons
                for area_name, area in pl_module.areas.items():
                    encod_data = batch.encod_data[area_name].detach().cpu().numpy()[:, ic_enc_seq_len:]
                    if area.output_dist.name == "poisson":
                        infer_data = torch.exp(outputs[area_name][s].detach().cpu()).numpy()
                    else:
                        infer_data = outputs[area_name][s].outputs.detach().cpu().numpy()

                    if area.output_dist.name == "zipoisson":
                        non_zero_prob = 1 - area.output_dist.zero_prob.detach().cpu().numpy()
                    else:
                        non_zero_prob = np.ones(infer_data.shape[-1])

                    for jn in units[area_name]:
                        x_mean = self.smoothing_func(encod_data[included_batches, :, jn].mean(axis=0)) # shape = (T,)
                        r_mean = infer_data[included_batches, :, jn].mean(axis=0) # shape = (T,)
                        x_std = self.smoothing_func(encod_data[included_batches, :, jn].std(axis=0)) # shape = (T,)
                        r_std = infer_data[included_batches, :, jn].std(axis=0) # shape = (T,)

                        r_mean *= non_zero_prob[jn]
                        r_std *= abs(non_zero_prob[jn])
                        ax_col[count].plot(r_mean, "b")
                        ax_col[count].plot(x_mean, "k")
                        ax_col[count].plot(range(len(r_mean)), r_mean, "b")
                        ax_col[count].plot(range(len(x_mean)), x_mean, "k--")
                        ax_col[count].fill_between(range(len(r_mean)), r_mean - r_std, r_mean + r_std,
                                                   color="lightblue", alpha=0.5)
                        ax_col[count].fill_between(range(len(x_mean)), x_mean - x_std, x_mean + x_std,
                                                   color="gray", alpha=0.5)
                        ax_col[count].set_ylabel(f"{area_name}, neuron #{jn}")
                        ax_col[count].set_title(categories[ic].replace("_", ", "))
                        count += 1

            plt.tight_layout()
            plt.savefig(f"{SAVE_DIR}/psth_plot_epoch{trainer.current_epoch}_sess{s}.png")
            plt.close("all")
        return {}

class CommunicationPSTHPlot:
    """
    Displays inferred inputs and communication variables across trial conditions.

    Shows condition-averaged trajectories of controller inputs (CO), communication (COM),
    and KL divergences. Only runs for multi-area models (num_other_areas > 0).
    """
    def __init__(self, log_every_n_epochs=10, var_name="fix", run_steps=["valid"]):
        self.name = "communication_psth_plot"
        self.run_steps = run_steps
        self.log_every_n_epochs = log_every_n_epochs
        self.count = 0
        self.var_name = var_name
        
    def run(self, trainer, pl_module, **kwargs):
        # Check for conditions to not run
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return
        if self.count < 2:
            self.count += 1
            return
        if pl_module.hparams.num_other_areas == 0: return
        
        # Use just the first session
        s = 0
        
        # Get data and outputs
        batches, save_var = pl_module.current_batch, pl_module.save_var
        cmap = sns.color_palette("viridis", as_cmap=True)
        batch = batches[s]
        categories, cond_indices = pl_module.conditions[s]
        
        # Get batch size
        fix = pl_module.current_info[0][self.var_name]
        batch_size = len(fix)

        # Create subplots
        n_rows, n_cols = len(pl_module.area_names) * 4, len(categories)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            sharex=True,
            sharey=False,
            figsize=(3 * n_cols, 2 * n_rows),
        )
        vis.common_col_title(fig, categories, (n_rows, n_cols))
        axes = axes.reshape((n_rows, n_cols))

        # For each condition (category):
        for ic, ax_col in enumerate(axes.T):
            count = 0
            included_batches = cond_indices[ic]
            included_batches = included_batches[included_batches < batch_size]

            # Iterate through areas and take n_sample neurons
            for ia, (area_name, area) in enumerate(pl_module.areas.items()):
                hps = area.hparams
                num_other_areas_name = list(pl_module.areas.keys())
                num_other_areas_name.pop(ia)
                inputs = save_var[area_name].inputs.detach().cpu()
                ci_dim, com_dim, co_dim = hps.ci_dim, hps.com_dim, hps.co_dim
                _, com, co = torch.split(inputs, [ci_dim, com_dim * hps.num_other_areas, co_dim], dim=2)

                # Get colors
                colors = plt.cm.rainbow(np.linspace(0, 1, hps.num_other_areas))

                if area.hparams.use_con:
                    # Plot co
                    for ico in range(co_dim):
                        ax_col[count].plot(co[included_batches, :, ico].mean(axis=0))
                    ax_col[count].set_ylabel(f"{area_name}, u")
                    count += 1

                    # Plot kl (co)
                    co_mean, co_std = torch.split(save_var[area_name].co_params, [hps.co_dim, hps.co_dim], dim=2)
                    co_kl = area.co_prior.kl_divergence_by_component(co_mean[included_batches], co_std[included_batches], 1, tpe="seq")
                    for jco in range(co_dim):
                        ax_col[count].plot(co_kl[jco].cpu().detach().numpy())
                    ax_col[count].set_ylabel(f"{area_name}, kl (u)")
                    count += 1
                else:
                    count += 2

                # Plot com
                count_com = 0
                for icom in range(hps.num_other_areas):
                    for ii in range(com_dim):
                        perturbation = np.random.uniform(-0.25, 0.25, size=3)
                        perturbed_color = np.clip(colors[icom][:3] + perturbation, 0.0, 1.0)
                        sub_color = (*perturbed_color, (ii + 1) / (com_dim + 1)) # colors[icom] is the group color
                        if (ii == 0) and (ic == 0):
                            ax_col[count].plot(com[included_batches, :, count_com].mean(axis=0), color=sub_color, label=f"{num_other_areas_name[icom]}")
                        else:
                            ax_col[count].plot(com[included_batches, :, count_com].mean(axis=0), color=sub_color)
                        count_com += 1
                ax_col[count].set_ylabel(f"{area_name}, m")
                count += 1

                # Plot kl (com)
                com_mean, com_std = torch.split(save_var[area_name].com_params, [hps.com_dim * hps.num_other_areas, hps.com_dim * hps.num_other_areas], dim=2)
                com_kl = area.com_prior.kl_divergence_by_component(com_mean[included_batches], com_std[included_batches], 1, tpe="seq")
                count_kl = 0
                for jcom in range(hps.num_other_areas):
                    for jj in range(com_dim):
                        perturbation = np.random.uniform(-0.25, 0.25, size=3)
                        perturbed_color = np.clip(colors[jcom][:3] + perturbation, 0.0, 1.0)
                        sub_color = (*perturbed_color, (jj + 1) / (com_dim + 1)) # colors[jcom] is the group color
                        if (jj == 0) and (ic == 0):
                            ax_col[count].plot(com_kl[count_kl].cpu().detach().numpy(), color=sub_color, label=f"{num_other_areas_name[icom]}")
                        else:
                            ax_col[count].plot(com_kl[count_kl].cpu().detach().numpy(), color=sub_color)
                        count_kl += 1
                ax_col[count].set_ylabel(f"{area_name}, kl (m)")
                count += 1

        plt.tight_layout()
        plt.savefig(f"{SAVE_DIR}/communication_plot_epoch{trainer.current_epoch}.png")
        plt.close("all")
        return {}
    
class DecoderPlot:
    """
    Visualizes decoder predictions against target variables for behavioral decoding.

    Plots predicted vs true values when model includes explicit prediction targets.
    Shows sigmoid-transformed predictions against ground truth to assess decoding quality.
    """
    def __init__(self,
        log_every_n_epochs: int = 1,
        run_steps: list = ["valid"],
        n_batches: int = 4,
    ):
        self.name = "decoder_plot"
        self.run_steps = run_steps
        self.n_batches = n_batches
        self.log_every_n_epochs = log_every_n_epochs
    
    def run(self, trainer, pl_module, **kwargs):
        if (trainer.current_epoch % self.log_every_n_epochs) != 0: return

        hps = pl_module.hparams
        
        num_rows, num_cols = len(hps.predictions), self.n_batches
        fig, axs = plt.subplots(
            num_rows,
            num_cols,
            figsize=(num_cols*3, num_rows*3),
            sharex = True,
            sharey = False,
        )
        axs = axs.reshape(num_rows, num_cols)
        
        for i, (str_tuple, output) in enumerate(pl_module.outputs.items()):
            for b in range(self.n_batches):
                axs[i, b].plot(pl_module.targets.cpu().detach().numpy()[b, :, 0], 'k.')
                axs[i, b].plot(torch.sigmoid(output).cpu().detach().numpy()[b, :, 0], 'b.')
                
        vis.common_col_title(fig, [f"Batch {i}" for i in range(num_cols)], axs.shape)
        vis.common_row_ylabel(fig, [f"Pred {i}" for i in range(num_rows)], axs.shape)
        vis.savefig(f"Decode_epoch={trainer.current_epoch}.png", folders=[SAVE_DIR], close=True)
    
# ===== Inference ===== #
    
class AnatomyPlot:
    """
    Visualizes anatomical structure and connectivity of multi-area models.

    Generates schematic diagrams showing modeled brain areas and communication structure.
    Only runs for multi-area models (num_other_areas > 0).
    """
    def __init__(self, log_every_n_epochs=10, run_steps=["valid"]):
        self.name = "anatomy_plot"
        self.run_steps = run_steps
        self.log_every_n_epochs = log_every_n_epochs

    def run(self, trainer, pl_module, **kwargs):
        # Check for conditions to not run
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return
        if pl_module.hparams.num_other_areas == 0: return
        
        plot_anatomy(pl_module)
        plt.tight_layout()
        plt.savefig(f"{SAVE_DIR}/anatomy_plot_epoch{trainer.current_epoch}.png")
        plt.close("all")
        return {}

class QCPlot:
    """
    Quality control plots including bits-per-spike metrics and channel statistics.

    Generates diagnostic plots for model quality: BPS metrics for hold-in and holdout
    neurons, channel-wise activity distributions, and reconstruction quality indicators.
    """
    def __init__(self, log_every_n_epochs=20, run_steps=["valid"]):
        self.name = "qc_plot"
        self.run_steps = run_steps
        self.log_every_n_epochs = log_every_n_epochs

    def run(self, trainer, pl_module, **kwargs):
        # Check for conditions to not run
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return

        plot_qc(pl_module)
        plt.savefig(f"{SAVE_DIR}/qc_plot_epoch{trainer.current_epoch}.png")
        plt.close("all")
        return {}

class ICPlot:
    """
    Scatter plots of IC encoder predictions vs actual first-timestep data.

    Diagnostic for assessing IC encoder quality and whether initial conditions
    properly capture trial-specific starting states.
    """
    def __init__(self, log_every_n_epochs=10, run_steps=["valid"]):
        self.name = "ic_plot"
        self.run_steps = run_steps
        self.log_every_n_epochs = log_every_n_epochs

    def run(self, trainer, pl_module, **kwargs):
        # Check for conditions to not run
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return
        
        # Get data
        batches, save_var = pl_module.current_batch, pl_module.save_var
        batch = batches[0]
        hps = pl_module.hparams
        
        # Setup
        num_cols = max([len(pl_module.areas), 2])
        fig, axs = plt.subplots(1, num_cols, figsize=(2*num_cols, 2))
        
        for ia, area_name in enumerate(pl_module.areas):
            preds = pl_module.outputs[area_name][0][:, 0, :].cpu().detach().numpy()
            trues = batch.encod_data[area_name].detach().cpu().numpy()[:, hps.ic_enc_seq_len]
            axs[ia].scatter(trues.reshape(-1), preds.reshape(-1), c="k")
            
        plt.tight_layout()
        plt.savefig(f"{SAVE_DIR}/ic_plot_epoch{trainer.current_epoch}.png")
        plt.close("all")
        return {}
        
# ===== Helpers ===== #
def safe_flatten(x):
    if x.shape[-1] != 0:
        return x.reshape(-1, x.shape[-1])
    else: return x.reshape(np.prod(x.shape), 0)
        
class get_maximum_activity_units:
    """
    Identifies neurons with highest mean activity for visualization callbacks.

    Computes mean activity across trials and timesteps, sorts neurons by activity level,
    and stores indices on model instance for consistent visualization neuron selection.
    """
    def __init__(self, run_steps=["valid"]):
        self.name = "get_maximum_activity_units"
        self.run_steps = run_steps
        self.ran = False
    
    def run(self, trainer, pl_module, **kwargs):
        if self.ran:
            return
        else:
            self.ran = True
            
        batches = pl_module.current_batch
        session_units = []
        for s in range(len(batches)):
            units = {}
            batch = batches[s]
            for area_name in pl_module.area_names:
                arr = batch.encod_data[area_name].detach().cpu().numpy() # shape = (B, T, N)
                arr = safe_flatten(arr) # shape = (B*T, N)
                arr = np.abs(arr) # for arrays that have negative values (not spike trains)
                indices = np.flip(np.argsort(arr.mean(0))) # according to mean across batch, time
                units[area_name] = indices
            session_units.append(units)
        pl_module.maximum_activity_units = lambda s, n_samples: {k: v[:n_samples] for k, v in session_units[s].items()}
    
class get_conditions:
    """
    Extracts trial condition labels from metadata for condition-based visualizations.

    Parses trial-level metadata to identify unique conditions and group trial indices.
    Used by PSTH and communication plots to visualize activity patterns across conditions.
    """
    def __init__(self, run_steps=["valid"]):
        self.name = "get_conditions"
        self.run_steps = run_steps
        self.ran = False

    def run(self, trainer, pl_module, **kwargs):
        if self.ran:
            return
        else:
            self.ran = True
            
        batches, info_dict = pl_module.current_batch, pl_module.current_info

        conditions = []
        for s in range(len(info_dict)):
            info_strings = info_dict[s]["instruction_outcome"]
            categories, inverse_indices = np.unique(info_strings, return_inverse=True)
            unique_indices = [np.where(inverse_indices == i)[0] for i in range(len(categories))]
            conditions.append( (categories, unique_indices) )
        pl_module.conditions = conditions 
        
class get_default_conditions:
    """
    Creates dummy condition structure when trial conditions are not available.

    Fallback for datasets without condition metadata. Creates single catch-all condition
    containing all trials, allowing condition-based callbacks to run without modification.
    """
    def __init__(self, var_name="batch", run_steps=["valid"]):
        self.name = "default_condition"
        self.run_steps = run_steps
        self.var_name = var_name
        self.ran = False
    
    def run(self, trainer, pl_module, **kwargs):
        if self.ran:
            return
        else:
            self.ran = True
            
        info_dict = pl_module.current_info[0]
        print(info_dict.keys())
        batch_size = info_dict[self.var_name].shape[0]
        indices = [np.arange(batch_size).astype(int)]
        categories = [0]
        
        pl_module.conditions = {0: (categories, indices)}

class ComputeInitWeights:
    """
    Initializes readin and readout weights via PCA on condition-averaged PSTHs.

    Computes PSTHs across conditions, performs PCA to find principal activity components,
    then regresses per-session data onto components to initialize linear layers. Ensures
    model starts with weights approximating major modes of population activity. For
    dimensions beyond PCA components, initializes with small random values scaled by PCA
    statistics. Handles zero-neuron areas by creating empty tensors that preserve shapes.
    """
    def __init__(self,
                 normalize: bool = True,
                 filter_cond: bool = True,
                 run_steps: list = ["valid"],
                 var_name: str = "instruction_outcome",
                ):
        self.name = "compute_init_weights"
        self.normalize = normalize
        self.filter_cond = filter_cond
        self.run_steps = run_steps
        self.ran = False
        self.var_name = var_name
    
    def run(self, trainer, pl_module, **kwargs):
        if self.ran:
            return
        else:
            self.ran = True
            
        dm = trainer.datamodule
        all_session_datasets = (
            dm.train_session_datasets + dm.val_session_datasets
        )
        idx_sessions = list(range(len(dm.train_session_datasets))) + \
        list(range(len(dm.val_session_datasets)))
        
        area_arr_dict = {an: [] for an in pl_module.area_names}
        cond_arr = []
        sess_arr = []
        
        for i, session_ds in enumerate(all_session_datasets):
            for batch_idx in session_ds.indices:

                # Get spike count data
                dic = session_ds.dataset.data_list[batch_idx]
                # for area_name, arr in dic.items():
                for area_name in pl_module.area_names:
                    arr = dic[area_name]
                    area_arr_dict[area_name].append(arr)

                # Get condition
                if self.var_name is None:
                    # All trials get the same dummy condition
                    cond = "all_trials"
                else:
                    info = session_ds.dataset.info_list[batch_idx]
                    cond = info[self.var_name]
                cond_arr.append(cond)

                # Get session
                sess_arr.append(idx_sessions[i])
               
        # Find conditions to use 
        conds = list(set(cond_arr))
        if self.filter_cond: # drop if < 5%
            uniq, counts = np.unique(cond_arr, return_counts=True)
            conds = uniq[counts > len(cond_arr) * 0.05]
        cond_arr = np.array(cond_arr)
        
        # Get all sessions
        sessions = np.sort(np.unique(sess_arr))
        sess_arr = np.array(sess_arr)
        
        # Main
        fig, ax = plt.subplots(1, 1, figsize=(4, 3))
        palette = sns.color_palette('husl', len(pl_module.areas))
        
        weights_dict = {}
        for ia, area_name in enumerate(area_arr_dict):
            
            # Compute PSTH
            psths = {} # session --> psths
            exist = [True] * len(conds)
            for sess in sessions:
                idx_sess = np.where(sess_arr == sess)[0]
                
                temp = []
                for ic, cond in enumerate(conds):
                    idx_cond = np.where(cond_arr == cond)[0]
                    indices = np.intersect1d(idx_sess, idx_cond)
                    if len(indices) > 0:
                        data = np.stack(
                            [area_arr_dict[area_name][idx] for idx in indices],
                            axis=0
                        ) # (batch, time, neu)
                        temp.append( data.mean(axis=0) ) # shape = (time, neu)
                    else:
                        temp.append(None)
                        exist[ic] = False
                
                psths[sess] = temp
                
            # Concatenate
            for sess in sessions:
                temp = [psths[sess][ic] for ic in range(len(conds)) if exist[ic]]
                psths[sess] = np.concatenate(temp, axis=0) # shape = (#cond x time, neu)
            
            # Get PCA
            data_dim = pl_module.areas[area_name].hparams.data_dim
            psths_all_session = np.concatenate([psths[s] for s in sessions], axis=1) # (#cond x time, total neu)
            n_neurons = psths_all_session.shape[1]
            n_components = min(data_dim, n_neurons)
            pca = PCA(n_components)
            transformed = pca.fit_transform(psths_all_session) # shape = (#cond x time, n_components)
            
            # Plot PCA
            evr = np.cumsum(pca.explained_variance_ratio_)
            ax.plot(evr, c=palette[ia], marker='.', label=area_name)
            
            # Regress for each session
            reg = LinearRegression(fit_intercept=False)
            weights_dict[area_name] = {}
            offset = 0
            for sess in sessions:
                
                # Centering
                X = psths[sess]
                D_s = X.shape[1]
                mean_slice = pca.mean_[offset:offset + D_s]
                Xc = X - mean_slice
                
                if D_s == 0:
                    # No neurons for this area in this session
                    w_np = np.empty(
                        (data_dim, D_s),
                        dtype=transformed.dtype,
                    )
                else:
                    reg.fit(Xc, transformed)
                    w_np_partial = reg.coef_  # (n_components, D_s)

                    # Pad to full data_dim if n_components < data_dim
                    w_np = np.zeros((data_dim, D_s), dtype=w_np_partial.dtype)
                    w_np[:n_components, :] = w_np_partial

                    if n_components < data_dim:
                        # Initialize remaining dimensions with small random weights scaled by PCA weights
                        scale = 0.01 * np.std(w_np_partial)
                        w_np[n_components:, :] = np.random.randn(data_dim - n_components, D_s) * scale
                offset += D_s
                
                weights_dict[area_name][sess] = w_np # shape = (data_dim, neu)
                
                # Initialize readin, readout weights
                readin = pl_module.areas[area_name].readin
                readout = pl_module.areas[area_name].readout
                w = torch.from_numpy(w_np).to(device=readin[sess].weight.device,
                           dtype=torch.float32)

                # Normalize
                if (w.shape[1] != 0) and self.normalize:
                    sigma_pcr = w.std().clamp_min(1e-8) # guard small std
                    sigma_target = 1.0 / math.sqrt(w.shape[1])
                    w = w * (sigma_target / sigma_pcr)
                    w = w.to(dtype=readin[sess].weight.dtype)

                with torch.no_grad():
                    readin[sess].weight.copy_(w)
                    readout[sess].weight.copy_(w.t())
                
        vis.set_invisible(ax)
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{SAVE_DIR}/init_pca_plot_epoch{trainer.current_epoch}.png")
        plt.close("all")
        return weights_dict

class GradientNormCollector:
    """
    Collects gradient norms during training for downstream monitoring.

    Executes after backward pass to capture gradient norms from encoder, decoder, and
    communicator parameters. Stores results on model instance for GradientNormPlot.
    """
    def __init__(self, collect_every_n_steps=30, run_steps=["on_after_backward"]):
        self.name = "gradient_norm_collector"
        self.run_steps = run_steps
        self.collect_every_n_steps = collect_every_n_steps
        self.step_counter = 0

    def run(self, trainer, pl_module, **kwargs):
        # Initialize buffers on pl_module if not present
        if not hasattr(pl_module, '_gradient_collector_buffer'):
            pl_module._gradient_collector_buffer = defaultdict(list)
            pl_module._gradient_step_counter = 0

        # Collection phase: capture gradients right after backward pass
        if pl_module._gradient_step_counter % self.collect_every_n_steps == 0:
            for area_name, area in pl_module.areas.items():

                # Encoder gradients
                if area.encoder is not None:
                    for param_name, param in area.encoder.named_parameters():
                        if param.grad is not None:
                            grad_norm = param.grad.norm().item()
                            key = (area_name, "encoder", param_name)
                            pl_module._gradient_collector_buffer[key].append(grad_norm)

                # Decoder gradients
                for param_name, param in area.decoder.named_parameters():
                    if param.grad is not None:
                        grad_norm = param.grad.norm().item()
                        key = (area_name, "decoder", param_name)
                        pl_module._gradient_collector_buffer[key].append(grad_norm)

                # Communicator gradients
                if area.communicator is not None:
                    for param_name, param in area.communicator.named_parameters():
                        if param.grad is not None:
                            grad_norm = param.grad.norm().item()
                            key = (area_name, "communicator", param_name)
                            pl_module._gradient_collector_buffer[key].append(grad_norm)

        pl_module._gradient_step_counter += 1
        return

class GradientNormPlot:
    """
    Plots gradient norm history collected by GradientNormCollector.

    Aggregates per-step gradient norms and generates evolution plots with log-scale y-axis.
    Useful for diagnosing vanishing/exploding gradients and understanding training dynamics.
    """
    def __init__(self, log_every_n_epochs=5, run_steps=["train"]):
        self.name = "gradient_norm_plot"
        self.run_steps = run_steps
        self.log_every_n_epochs = log_every_n_epochs
        # key: (area_name, component_name, param_name)
        # value: list of gradient norms over logged epochs
        self.grad_history = defaultdict(list)

    def run(self, trainer, pl_module, **kwargs):
        # Initialize buffer on pl_module if not present (in case collector hasn't run)
        if not hasattr(pl_module, '_gradient_collector_buffer'):
            pl_module._gradient_collector_buffer = defaultdict(list)
            pl_module._gradient_step_counter = 0

        # Aggregation phase at epoch end
        # Aggregate gradients collected during the epoch
        for key, grad_list in pl_module._gradient_collector_buffer.items():
            if len(grad_list) > 0:
                # Store mean gradient norm for this epoch
                self.grad_history[key].append(np.mean(grad_list))

        # Clear temporary buffer and reset step counter
        pl_module._gradient_collector_buffer.clear()
        pl_module._gradient_step_counter = 0

        # Only plot every N epochs
        if (trainer.current_epoch % self.log_every_n_epochs) != 0:
            return

        # Plot gradient history
        n_areas = len(pl_module.areas)
        fig, axs = plt.subplots(
            n_areas,
            1,
            figsize=(8, 3 * n_areas),
            sharex=True,
        )

        # Handle single area case
        if n_areas == 1:
            axs = [axs]

        vis.common_label(fig, "logged epochs", "gradient norm")

        # Generate colors for different components
        all_keys = list(self.grad_history.keys())
        colors = sns.color_palette("husl", len(all_keys))

        for ia, area_name in enumerate(pl_module.areas.keys()):
            # Plot all gradient norms for this area
            color_idx = 0
            for key in all_keys:
                if key[0] == area_name:  # key is (area_name, component, param_name)
                    grad_norms = self.grad_history[key]
                    axs[ia].plot(grad_norms, color=colors[color_idx], alpha=0.7, linewidth=1)
                    color_idx += 1

            axs[ia].set_ylabel(f"{area_name}\ngradient norm")
            axs[ia].set_yscale('log')  # Log scale often useful for gradient norms

        plt.tight_layout()
        plt.savefig(f"{SAVE_DIR}/gradient_norm_plot_epoch{trainer.current_epoch}.png")
        plt.close("all")
        return {}

