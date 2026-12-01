"""
Utility classes and functions for MR-LFADS training and data processing.

Main Classes
------------
CoordinatedDropout
    Implements coordinated dropout by masking neurons across time during training.
HoldoutNeuron
    Manages holdout neuron masking for validation and prediction evaluation.
HParams
    Dictionary-like hyperparameter container with attribute access.
PolyRegression
    Polynomial regression wrapper with Ridge/Lasso regularization.
CCAModel
    Canonical Correlation Analysis with optional scaling and batch support.
"""
import os
import re
import math
import time
import hydra
import torch
import importlib
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F

from scipy.ndimage import gaussian_filter1d
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from torch import nn
from pathlib import Path
from typing import Dict, Any, Optional, List
from collections.abc import Mapping, Sequence
from collections import namedtuple
from dataclasses import dataclass
from distutils.dir_util import copy_tree
from omegaconf import DictConfig
from torch.distributions import Bernoulli

import config.paths as path


# ===== Main Classes ===== #
class CoordinatedDropout:
    """
    Implements coordinated dropout (Keshtkaran & Pandarinath, 2019).

    During training, each input entry (trial, time step, neuron) after the first
    `ic_enc_seq_len` steps is dropped independently with probability `cd_rate`, and
    the kept entries are scaled by 1/(1-rate). The reconstruction loss is then
    back-propagated only through the dropped entries, so the model cannot learn to
    copy its inputs to its outputs.
    """
    def __init__(self, hparams):
        self.hparams = hparams
        self.cd_rate = hparams.cd_rate or 0.0
        self.ic_enc_seq_len = hparams.ic_enc_seq_len
        self.grad_masks = {}   # session -> area_name -> (batch, time, num_neurons)

    def mask_data(self, batch, s):
        encod_data, ext_inp = batch
        self.grad_masks[s] = {}                      # fresh each step
        if self.cd_rate <= 0:
            return Batch(encod_data, ext_inp)
        cd_data = {}
        for area_name, arr in encod_data.items():
            unmaskable = arr[:, : self.ic_enc_seq_len]
            maskable   = arr[:, self.ic_enc_seq_len :].float()
            # sample on-device; avoids a host->device copy per area/session/step
            keep  = (torch.rand_like(maskable) > self.cd_rate).float()
            self.grad_masks[s][area_name] = 1 - keep  # 1 where dropped, 0 where kept
            cd_data[area_name] = torch.cat(
                [unmaskable, maskable * keep / (1 - self.cd_rate)], dim=1
            )
        return Batch(cd_data, ext_inp)

    def mask_loss(self, recon_loss, area_name, s):
        if self.cd_rate <= 0:
            return recon_loss
        grad_mask = self.grad_masks[s][area_name]    # KeyError = real desync, fail loud
        grad_mask = pad_mask(grad_mask, recon_loss, 1.0)
        assert grad_mask.shape == recon_loss.shape, (
            f"CD mask {tuple(grad_mask.shape)} != recon_loss {tuple(recon_loss.shape)} "
            f"({area_name}, session {s}) — is mask_loss running after mask_holdout?"
        )
        return recon_loss * grad_mask + (recon_loss * (1 - grad_mask)).detach()
        

class HoldoutNeuron:
    """
    Manages holdout neuron masking for validation and generalization testing.

    Zeros out specified neurons during training, stores ground truth for evaluation.
    """
    def __init__(self, hparams):
        self.hn_dict = {} # session --> area_name --> store heldout neuron spike counts
        self.hn_mask = {} # session --> area_name --> store heldout neuron indices
        self.hparams = hparams

    def mask_data(self, batch, s):
        """
        Preprocess Batch data to mask out holdout neurons.
        """
        encod_data, ext_inp = batch
        self.hn_dict[s] = {}
        self.hn_mask[s] = {}
        
        # If holdout neurons are not implemented for all areas
        # No operation performed, return original batch
        if len(self.hparams.hn_indices) == 0:
            for area_name, arr in encod_data.items():
                batch_size, time_size, _ = arr.shape
                self.hn_dict[s][area_name] = np.zeros((batch_size, time_size, 0))
                self.hn_mask[s][area_name] = torch.from_numpy(np.zeros(0))
            return Batch(encod_data, ext_inp)
        
        # If there are holdout neurons, modify data in-place
        encod_data_modified = {}
        for area_name, arr in encod_data.items():
            hn_mask = torch.tensor(self.hparams.hn_indices[area_name][s])
            
            # Store heldout neurons, replace with zeros
            if len(hn_mask) > 0:
                hn_arr = arr[..., hn_mask]
                arr[..., hn_mask] = torch.zeros_like(hn_arr)
            else:
                batch_size, time_size, _ = arr.shape
                hn_arr = arr.new_zeros(batch_size, time_size, 0)
                
            encod_data_modified[area_name] = arr
            self.hn_dict[s][area_name] = hn_arr
            self.hn_mask[s][area_name] = hn_mask
            
        return Batch(encod_data_modified, ext_inp)
    
    def mask_holdout(self, recon_loss, area_name, s):
        """
        Postprocess reconstruction loss for holdin neurons per area per session.
        """
        # If holdout neurons are not implemented
        # No operation performed, return original loss
        if len(self.hn_mask[s][area_name]) == 0: return recon_loss
    
        # Remove (not zero out) holdout neuron reconstruction loss
        hn_mask = self.hn_mask[s][area_name]
        idxs = np.arange(recon_loss.shape[-1]) # idxs = all neuron indices
        holdin_idxs = np.setdiff1d(idxs, hn_mask.cpu().detach().numpy())
        return recon_loss[..., holdin_idxs]
    
    def compute_holdout(self, area_name, pred, compute_loss_func, s):
        # If holdout neurons are not implemented
        # Return nothing
        if len(self.hn_mask[s][area_name]) == 0:
            return pred.new_zeros(*pred.shape[:-1], 0)
    
        # Retrieve holdout neuron spike counts from this class to compute loss
        truth = self.hn_dict[s][area_name][:, self.hparams.ic_enc_seq_len:]
        return compute_loss_func(truth, pred)

class HParams:
    """
    Dictionary-like hyperparameter container with attribute access.

    Allows both dict-style (hps['key']) and attribute-style (hps.key) access.
    """
    def __init__(self, hparams):
        for key, value in hparams.items(): setattr(self, key, value)

    def add(self, key, value): setattr(self, key, value)

    def update(self, dic):
        for key, value in dic.items(): self.add(key, value)

    def __getitem__(self, key):
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key)


# ===== Data Containers ===== #

Batch = namedtuple(
    "Batch",
    [
        "encod_data",  # dict: area_name -> (batch, time, neurons) tensor
        "ext_input",   # dict: area_name -> (batch, time, ext_dim) tensor
    ],
)

@dataclass
class SaveVariables:
    """Container for storing intermediate model states and parameters during forward pass."""
    states: torch.Tensor = torch.empty(0)
    inputs: torch.Tensor = torch.empty(0)
    ext_inputs: torch.Tensor = torch.empty(0)
    ic_params: torch.Tensor = torch.empty(0)
    co_params: torch.Tensor = torch.empty(0)
    com_params: torch.Tensor = torch.empty(0)
    gv_params: torch.Tensor = torch.empty(0)

@dataclass
class SaveModulatorVariables:
    """Container for storing modulated communication parameters."""
    com_params:  torch.Tensor = torch.empty(0)
    com_mod_params: torch.Tensor = torch.empty(0)
    com_mod_r_params: torch.Tensor = torch.empty(0)
    com_mod_g_params: torch.Tensor = torch.empty(0)


# ===== Configuration and Path Utilities ===== #
    
def replace_hps_str(string):
    """Convert 'key=value' to Ray Tune format by replacing dots with underscores."""
    hp, val = string.split("=")
    return hp.replace(".", "_") + "=" + val

def flatten_params(source):
    """Flatten nested dict into dot-notation keys (e.g., {'a': {'b': 1}} -> {'a.b': 1})."""
    flat = {}
    stack = [((), source)]

    while stack:
        path, current = stack.pop()
        for k, v in current.items():
            new_path = path + (k,)
            if isinstance(v, dict):
                stack.append((new_path, v))
            else:
                flat[".".join(new_path)] = v
    return flat

def find_directories(base_path, *patterns):
    """Find directories containing all specified patterns in their names."""
    matching_directories = []

    for root, dirs, files in os.walk(base_path):
        for directory in dirs:
            if all(pattern in directory for pattern in patterns):
                matching_directories.append(os.path.join(root, directory))

    return matching_directories

def extract_numbers_after_equal(string):
    """Extract numeric values from 'key=value' pairs in directory names."""
    lists = re.split('[,_]', string)
    lists = [float(elem.split("=")[1]) for elem in lists if "=" in elem]
    return lists

def dir_matches_overrides(dir_name: str, overrides: Dict[str, Any], tol: float = 1e-8):
    """
    Check if a Ray Tune-style directory name matches all overrides.
    Keys in overrides may contain '.' but are stored as '_' in the dir name.
    Floats like 0.1 vs 0.1000 are treated as equal.
    """
    for key, value in overrides.items():
        # Ray-style dir key ('.' -> '_')
        key_folder = str(key).replace(".", "_")

        # Capture the value:   ...<boundary>key=value...
        # boundary = not an alphanumeric char (so '_' is allowed before key)
        pattern = rf"(?<![A-Za-z0-9]){re.escape(key_folder)}=([A-Za-z0-9.\-]+)"
        m = re.search(pattern, dir_name)
        if not m:
            return False

        val_str = m.group(1)

        # Try numeric comparison first (handles 0.1 vs 0.1000)
        try:
            v_float = float(value)
            folder_float = float(val_str)
        except (ValueError, TypeError):
            # Not both floats -> fall back to string equality
            if str(value) != val_str:
                return False
        else:
            if math.isfinite(v_float) and math.isfinite(folder_float):
                if abs(v_float - folder_float) > tol:
                    return False
            else:
                if str(value) != val_str:
                    return False

    return True


# ===== Tensor Operations ===== #

def deep_clone_tensors(x):
    """Recursively clone all tensors in nested containers (dicts, lists, tuples)."""
    # Base case
    if torch.is_tensor(x): return x.clone()

    # Copy for containers
    if isinstance(x, Mapping):
        return {k: deep_clone_tensors(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(deep_clone_tensors(v) for v in x)
    if isinstance(x, list):
        return [deep_clone_tensors(v) for v in x]
    return x

def pad_mask(mask, data, value):
    """Pad mask to match data shape for coordinated dropout and holdout masking."""
    t_forward = data.shape[1] - mask.shape[1]
    n_heldout = data.shape[2] - mask.shape[2]
    pad_shape = (0, n_heldout, 0, t_forward)
    return F.pad(mask, pad_shape, value=value)

def get_insert_func(sizes, return_slice=False):
    """
    Create functions for inserting/excluding/slicing concatenated tensors by segment index.

    Returns closures that operate on tensors concatenated along last dimension.
    """
    data_ends = np.cumsum(sizes)
    data_starts = np.insert(data_ends, 0, 0)[:-1]

    def insert_tensor(tensor, data, index):
        start, end = data_starts[index], data_ends[index]
        tensor[..., start:end] = data.clone()

    def exclude_tensor(tensor, index):
        start, end = data_starts[index], data_ends[index]
        indices_to_include = torch.tensor(list(range(start)) + list(range(end, data_ends[-1]))).to(torch.int64)
        sliced_tensor = torch.index_select(tensor, dim=-1, index=indices_to_include.to(tensor.device))
        return sliced_tensor

    def slice_tensor(tensor, index):
        start, end = data_starts[index], data_ends[index]
        indices_to_include = torch.tensor(list(range(start, end))).to(torch.int64)
        sliced_tensor = torch.index_select(tensor, dim=-1, index=indices_to_include.to(tensor.device))
        return sliced_tensor

    if not return_slice:
        return insert_tensor, exclude_tensor
    else:
        return insert_tensor, exclude_tensor, slice_tensor

def pad_by_index(x, counts, n_params):
    """Pad multi-session parameter tensors and reorder to group by parameter type."""
    def inner(x, idx):
        left = sum(counts[:idx]) * n_params
        right = sum(counts[idx+1:]) * n_params
        return F.pad(x, (left, right), mode='constant', value=0)

    res = [inner(x[idx], idx) for idx in range(len(counts))]
    res = torch.cat(res, dim=0) # join across batch dimension

    # Re-order because now last dim is (s0_mean, s0_std, s1_mean, s1_std, ...)
    n_sess = len(counts)
    tt_counts = np.array([[count] * n_params for count in counts]).flatten()
    res_split = torch.split(res, tuple(tt_counts), dim=-1)

    order = np.arange(n_sess * n_params).reshape(n_sess, n_params).flatten('F')
    return torch.cat([res_split[od] for od in order], dim=-1)

def flatten(arr):
    """Flatten array to (n_samples, n_features) shape."""
    return arr.reshape(-1, arr.shape[-1])


# ===== Data Processing Utilities ===== #

def apply_along_axis(arr, func):
    """Apply function to each element of array."""
    return [func(item) for item in arr]

def convert_byte(byte_string):
    """Decode byte string and attempt to parse as Python literal, float, or string."""
    decoded_str = byte_string.decode('utf-8')

    try:
        return eval(decoded_str)
    except (SyntaxError, ValueError, NameError):
        pass

    try:
        return float(decoded_str)
    except ValueError:
        pass

    return decoded_str

def clean_nan(arr):
    """Remove NaN values from array."""
    arr = np.asarray(arr)
    return arr[~np.isnan(arr)]


# ===== Signal Processing ===== #

def batch_smoothing_func(x):
    """Apply Gaussian smoothing (sigma=10) along time axis for each trial."""
    smoothing_func = lambda x: gaussian_filter1d(x.astype(float), sigma=10)
    return np.apply_along_axis(smoothing_func, axis=1, arr=x)

def make_causal_half_gaussian_kernel(sigma):
    """Create normalized causal half-Gaussian kernel (looks backward in time only)."""
    # Kernel size: go back ~3 sigma
    kernel_size = int(np.ceil(3 * sigma)) + 1
    x = np.arange(kernel_size)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()  # Normalize
    kernel = kernel[::-1]  # Reverse so index 0 is "now", later indices are "past"
    return kernel

def causal_half_gaussian_filter(data, sigma):
    """
    Apply causal half-Gaussian filter using only past and current values (no future leakage).

    Suitable for simulating real-time processing or matching LFADS causal smoothing.
    """
    # Handle different input dimensions
    if data.ndim == 1:
        data = data[np.newaxis, :, np.newaxis]  # (1, n_time, 1)
        squeeze_output = True
    elif data.ndim == 2:
        data = data[:, :, np.newaxis]  # (n_trials, n_time, 1)
        squeeze_output = True
    else:
        squeeze_output = False

    n_trials, n_time, n_neurons = data.shape

    # Create half-Gaussian kernel
    kernel = make_causal_half_gaussian_kernel(sigma)
    kernel_size = len(kernel)

    # Efficient filtering using np.apply_along_axis and convolution
    # Reshape to (n_trials * n_neurons, n_time) for efficient processing
    data_reshaped = data.transpose(0, 2, 1).reshape(-1, n_time)  # (n_trials*n_neurons, n_time)

    smoothed_reshaped = np.zeros_like(data_reshaped)

    # Apply causal convolution to each trace
    for i in range(data_reshaped.shape[0]):
        signal = data_reshaped[i]
        smoothed_signal = np.zeros(n_time)

        for t in range(n_time):
            # Look back in time
            start_idx = max(0, t - kernel_size + 1)
            end_idx = t + 1

            # Extract relevant signal and kernel portions
            signal_chunk = signal[start_idx:end_idx]
            kernel_chunk = kernel[-(end_idx - start_idx):]

            # Weighted average
            smoothed_signal[t] = np.sum(signal_chunk * kernel_chunk) / kernel_chunk.sum()

        smoothed_reshaped[i] = smoothed_signal

    # Reshape back to original format
    smoothed = smoothed_reshaped.reshape(n_trials, n_neurons, n_time).transpose(0, 2, 1)

    if squeeze_output:
        smoothed = smoothed.squeeze()

    return smoothed


# ===== Statistical Models ===== #

class PolyRegression:
    """
    Polynomial regression wrapper with Ridge or Lasso regularization.

    Provides fit/predict interface with optional batch dimension handling (ffit/fpredict).
    """
    def __init__(self, degree, alpha=0.0, tpe="ridge"):
        self.degree = degree
        self.alpha = alpha
        self.poly_features = PolynomialFeatures(degree=degree)

        if tpe == "ridge":
            self.reg = Ridge(alpha=alpha)
        elif tpe == "lasso":
            self.reg = Lasso(alpha=alpha)
        else:
            raise ValueError()

    def fit(self, X, y):
        """Fit polynomial regression on (n_samples, n_features) data."""
        X_poly = self.poly_features.fit_transform(X)
        self.reg.fit(X_poly, y)

    def ffit(self, X, y):
        """Fit on (batch, time, features) data by flattening batch/time dimensions."""
        self.fit(flatten(X), flatten(y))

    def predict(self, X):
        """Predict on (n_samples, n_features) data."""
        X_poly = self.poly_features.transform(X)
        return self.reg.predict(X_poly)

    def fpredict(self, X):
        """Predict on (batch, time, features) data, preserving batch/time structure."""
        X_poly = self.poly_features.transform(flatten(X))
        return self.reg.predict(X_poly).reshape(*X.shape[:2], -1)

    def score(self, X, y):
        """Compute R² score on (n_samples, n_features) data."""
        X_poly = self.poly_features.transform(X)
        return self.reg.score(X_poly, y)

    def fscore(self, X, y):
        """Compute R² score on (batch, time, features) data."""
        pred = self.fpredict(X)
        return r2_score(flatten(y), flatten(pred))


def resolve_callable(path):
    """Import and return callable from module path string (e.g., 'module.submodule.func')."""
    module_path, func_name = path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, func_name)


class CCAModel:
    """
    Canonical Correlation Analysis with optional scaling and batch support.

    Provides fit/transform/predict interface with batch dimension handling (f-prefixed methods).
    """
    def __init__(self, n_components=5, scale=True, max_iter=1000, tol=1e-6):
        self.n_components = n_components
        self.scale = scale

        self.cca = CCA(
            n_components=n_components,
            scale=False,
            max_iter=max_iter,
            tol=tol,
        )

        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()

    def fit(self, X, Y):
        """Fit CCA on (n_samples, n_features) data."""
        if self.scale:
            X = self.x_scaler.fit_transform(X)
            Y = self.y_scaler.fit_transform(Y)

        self.cca.fit(X, Y)
        return self

    def ffit(self, X, Y):
        """Fit on (batch, time, features) data by flattening batch/time dimensions."""
        return self.fit(flatten(X), flatten(Y))

    def transform(self, X, Y=None):
        """Transform to canonical variables on (n_samples, n_features) data."""
        if self.scale:
            X = self.x_scaler.transform(X)
            if Y is not None:
                Y = self.y_scaler.transform(Y)

        if Y is None:
            return self.cca.transform(X)

        return self.cca.transform(X, Y)

    def ftransform(self, X, Y=None):
        """Transform on (batch, time, features) data, preserving batch/time structure."""
        B, T = X.shape[:2]

        if Y is None:
            X_c = self.transform(flatten(X))
            return X_c.reshape(B, T, -1)

        X_c, Y_c = self.transform(flatten(X), flatten(Y))
        return (
            X_c.reshape(B, T, -1),
            Y_c.reshape(B, T, -1),
        )

    def canonical_corrs(self, X, Y):
        """Compute canonical correlations on (n_samples, n_features) data."""
        X_c, Y_c = self.transform(X, Y)

        return np.array([
            np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1]
            for i in range(self.n_components)
        ])

    def fcanonical_corrs(self, X, Y):
        """Compute canonical correlations on (batch, time, features) data."""
        return self.canonical_corrs(flatten(X), flatten(Y))

    def score(self, X, Y):
        """Mean canonical correlation on (n_samples, n_features) data."""
        return np.nanmean(self.canonical_corrs(X, Y))

    def fscore(self, X, Y):
        """Mean canonical correlation on (batch, time, features) data."""
        return self.score(flatten(X), flatten(Y))

    def predict_Y_from_X(self, X):
        """Predict Y from X using CCA on (n_samples, n_features) data."""
        if self.scale:
            X_z = self.x_scaler.transform(X)
        else:
            X_z = X

        Y_pred_z = self.cca.predict(X_z)

        if self.scale:
            Y_pred = self.y_scaler.inverse_transform(Y_pred_z)
        else:
            Y_pred = Y_pred_z

        return Y_pred

    def fpredict_Y_from_X(self, X):
        """Predict Y from X on (batch, time, features) data, preserving batch/time structure."""
        B, T = X.shape[:2]
        Y_pred = self.predict_Y_from_X(flatten(X))
        return Y_pred.reshape(B, T, -1)