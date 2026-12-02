"""Multi-area neural data loading for MR-LFADS.

Provides PyTorch Lightning DataModules for session-based neural datasets with
multi-area structure. Supports neuron subselection, photostimulation inputs, and
flexible session/area configurations.

Core classes:
    BasicDataModule: one HDF5 file (data.h5), randomly split into train/validation
    FixedSplitDataModule: separate train.h5, val.h5 and test.h5 files, used as given
    SessionAreaDataset: per-session dataset wrapping area-indexed data
"""
import os
import h5py
import shutil
import torch
import numpy as np
import pytorch_lightning as pl

from torch import Tensor
from typing import List, Union
from pytorch_lightning.utilities.combined_loader import CombinedLoader
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset, random_split

import config.paths as path
from .utils.common_utils import Batch, convert_byte, apply_along_axis, resolve_callable


# ===== Shared loading functions ===== #

def resolve_sessions(hps):
    """Fill in `session_area_dict` (session index -> areas) and `session_idxs` from it."""
    if hps.session_area_dict is None:
        hps.session_area_dict = {sidx: hps.area_names for sidx in hps.session_idxs}
    hps.session_idxs = list(hps.session_area_dict.keys())


def session_group(file, session_idx):
    """Return one session's HDF5 group.

    Sessions are normally groups named by their index ("0", "1", ...). A file with a
    single session may instead keep its `area-*` datasets at the root, as the IRCB '26
    benchmark files do; that root is then session 0.
    """
    if str(session_idx) in file:
        return file[str(session_idx)]
    if session_idx == 0 and any(key.startswith("area-") for key in file.keys()):
        return file
    raise KeyError(f"Session {session_idx} not found in {file.filename}")


def read_area(group, area_name, hps):
    """Read one area's data, (trials, time, neurons), keeping only the trials and time steps used."""
    ds = group[f"area-{area_name}"]
    assert ds.attrs.get("type") == "hidden_state"
    assert hps.time_dim <= ds.shape[1], \
        f"time_dim ({hps.time_dim}) exceeds dataset time dimension ({ds.shape[1]}) for area {area_name}"

    num_batches = ds.shape[0] if not hps.batch_lim \
        else min(hps.batch_lim, ds.shape[0])
    return ds[:num_batches, :hps.time_dim].astype(np.float32)


def select_neurons(arr, area_label, hps):
    """Indices of the neurons to keep for one area, following nn_lim, nn_select and nn_mask_dict."""
    all_neurons = np.arange(arr.shape[-1]).astype(int)
    if not hps.nn_lim:
        neurons = all_neurons
    elif hps.nn_select == 'maximum':
        # nn_lim neurons with the largest std over trials and time, kept in their original order
        fluctuations = np.std(arr, axis=(0, 1))
        neurons = np.sort(np.argsort(fluctuations)[::-1][:hps.nn_lim])
    else:
        neurons = all_neurons[:hps.nn_lim] # take first nn_lim ones

    if hps.nn_mask_dict and area_label in hps.nn_mask_dict:
        masked = set(hps.nn_mask_dict[area_label])
        neurons = np.array([idx for idx in neurons if idx not in masked]).astype(int)
    return neurons


def load_session(group, session_idx, seidx, hps, neurons=None):
    """Build the SessionAreaDataset for one session.

    Args:
        group: The session's HDF5 group (see `session_group`).
        session_idx: Session index in the file.
        seidx: Position of the session among the selected sessions.
        hps: The datamodule's hyperparameters.
        neurons: Optional dict, area label -> neuron indices to keep. If None, the
            neurons are chosen from this data (see `select_neurons`).

    Returns:
        (SessionAreaDataset, neurons), where `neurons` is the area label -> indices dict
        that was used. Passing it on to another split keeps the same neurons there.
    """
    chosen_neurons = {}

    # Turn data into dictionary, then SessionAreaDataset
    area_data_dict = {}
    for area_name in hps.session_area_dict[session_idx]:

        if isinstance(area_name, str):
            arr = read_area(group, area_name, hps)
            label_area_name = area_name

        elif isinstance(area_name, list):
            arrs = [read_area(group, sub_area_name, hps)
                    for sub_area_name in area_name[1:]]
            arr = np.concatenate(arrs, axis=2)
            label_area_name = area_name[0]

        batch_dim = len(arr)
        n_time = arr.shape[1]
        if neurons is None:
            chosen_neurons[label_area_name] = select_neurons(arr, label_area_name, hps)
        else:
            chosen_neurons[label_area_name] = neurons[label_area_name]

        # Separate data into batches
        for bi in range(batch_dim):
            if bi not in area_data_dict.keys():
                area_data_dict[bi] = {}
            temp = arr[bi] # to avoid axis issues
            area_data_dict[bi][label_area_name] = temp[:, chosen_neurons[label_area_name]]

    # Fillers for missing areas
    # A grouped entry ["Label", "sub1", ...] is stored under "Label"
    session_labels = [
        an if isinstance(an, str) else an[0]
        for an in hps.session_area_dict[session_idx]
    ]
    missing_areas = [an for an in hps.area_names if an not in session_labels]
    for bi in range(batch_dim):
        for missing_area in missing_areas:
            area_data_dict[bi][missing_area] = np.zeros((hps.time_dim, 0))

        # Re-order by area_names
        area_data_dict[bi] = {an: area_data_dict[bi][an] for an in hps.area_names}

    # Get external inputs
    ext_input_dict = {}
    if hps.use_photostim:
        if len(hps.photostim_areas) == 0: photostim_areas = hps.area_names
        else: photostim_areas = hps.photostim_areas

        for area_name in hps.area_names:
            dataset_name = f"inputs-{area_name}"
            ds = group[dataset_name]
            assert ds.attrs.get("type") == "inputs"

            inputs = ds[:]
            for bi in range(len(inputs)):
                if area_name == hps.area_names[0]:
                    ext_input_dict[bi] = {}

                if area_name in photostim_areas:
                    temp = inputs[bi]
                else:
                    temp = np.zeros((hps.time_dim, 1))
                ext_input_dict[bi][area_name] = temp

    # Get metadata: datasets of type "info", or the names listed in info_names_override.
    # Names missing from this file are skipped (e.g. ground truth only in a test split).
    if hps.info_names_override is None:
        info_names = [name for name in group.keys() if group[name].attrs.get("type") == "info"]
    else:
        info_names = [name for name in hps.info_names_override if name in group]

    # Get metadata: trial end time
    if hps.ragged:
        info_names.append( hps.ragged_args['ragged_info_name'] )

    # Process synthetic metadata from info_keys
    other_info_strings = {}
    for info_key, info_values in hps.info_keys.items():
        info_process_func = resolve_callable(info_values['func'])
        info_kwargs = info_values['kwargs']

        if isinstance(info_kwargs, type(None)):
            info_kwargs = {}
        other_info_strings[info_key] = info_process_func(
            group,
            hps,
            **info_kwargs,
        )

    # Read existing metadata
    info_arrays = {}
    if not hps.ignore_info:
        for info_name in info_names:
            info_arrays[info_name] = group[info_name][:]

    # Append metadata
    info_strings = []
    for bi in range(batch_dim):
        info_dict = {"batch": np.zeros((n_time, 0))}
        if not hps.ignore_info:
            for info_name, info_array in info_arrays.items():
                if bi >= len(info_array):
                    continue # trial past the end of this info dataset
                item = info_array[bi]
                if not isinstance(item, bytes):
                    info_dict[info_name] = item
                else:
                    info_dict[info_name] = item.decode('utf-8')
            # Add synthetic metadata from info_keys
            for info_key in hps.info_keys:
                info_dict[info_key] = other_info_strings[info_key][bi]
        info_strings.append(info_dict)

    session_dataset = SessionAreaDataset(
        area_data_dict, info_strings, hps=hps, ext_input_dict=ext_input_dict, session_idx=seidx
    )
    return session_dataset, chosen_neurons


# ===== DataModules ===== #

class _SessionDataModule(pl.LightningDataModule):
    """Dataloaders shared by BasicDataModule and FixedSplitDataModule: one DataLoader per session."""

    def train_dataloader(self, shuffle=True):
        """Return CombinedLoader with per-session DataLoaders in max_size_cycle mode."""
        dataloaders = {
            i: DataLoader(
                ds,
                batch_size=self.hparams.batch_size,
                shuffle=shuffle,
                drop_last=False,
            )
            for i, ds in enumerate(self.train_session_datasets)
        }
        return CombinedLoader(dataloaders, mode="max_size_cycle")

    def val_dataloader(self):
        """Return CombinedLoader for validation, one batch per session (capped by val_batch_size_lim)."""
        return self._eval_dataloader(self.val_session_datasets)

    def _eval_dataloader(self, datasets):
        if self.hparams.val_batch_size_lim is None:
            bs = lambda ds: len(ds)  # Use the entire set in one batch
        else:
            bs = lambda ds: min(len(ds), self.hparams.val_batch_size_lim)
        dataloaders = {
            i: DataLoader(
                ds,
                batch_size=bs(ds),
                shuffle=False,
            )
            for i, ds in enumerate(datasets)
        }
        return CombinedLoader(dataloaders, mode="max_size_cycle")


class BasicDataModule(_SessionDataModule):
    """Load multi-area neural data from a single HDF5 file with random splits.

    Reads session-based neural datasets organized by brain area, applies train/validation
    splitting, and supports neuron subselection, batch limiting, and photostimulation inputs.

    Expected HDF5 structure:
        File/
        ├── 0/  (session index)
        │   ├── area-ALM  (neural data, type="hidden_state")
        │   ├── area-SC
        │   ├── inputs-ALM  (optional, type="inputs")
        │   └── info-*  (metadata, type="info")
        └── 1/
            └── ...

    Each area dataset has shape (trials, time, neurons). Missing areas in a session are
    zero-padded. Returns CombinedLoader dicts keyed by session index.

    Advanced features:
        - session_area_dict: Specify per-session areas or group sub-areas
        - info_keys: Generate synthetic metadata from custom functions
        - ragged_args: Support variable-length trials
    See tutorials/02_Dataset_Preparation.ipynb for the expected data format.
    """
    
    def __init__(
        self,
        # ----- main parameters ---------------------- #
        filename,                                  # HDF5 filename (relative to datapath)
        area_names,                                # List of brain area names
        session_idxs: list = [0],                  # Session indices to load
        time_dim: int = 200,                       # Number of time bins per trial (must be ≤ dataset time dimension)
        datapath: str = path.datapath,             # Base path to data directory

        # ----- train / validation specification ----- #
        batch_size: int = 16,                      # Training batch size per session
        p_split: list = [0.85, 0.15],              # Train/validation split proportions
        train_val_split_seed: int = 42,            # Random seed for reproducible splits
        ragged: bool = False,                      # Enable ragged batch handling (variable-length trials)
        ragged_args: dict = {},                    # Arguments for ragged batch processing

        # ----- data subsampling --------------------- #
        val_batch_size_lim: int = None,            # Validation batch size cap (None = entire validation set)
        batch_lim: int = None,                     # Max trials per session (None = all trials)
        nn_lim: int = None,                        # Max neurons per area (None = all neurons)
        nn_select: str = "maximum",                # Neuron selection strategy: 'maximum' (by std) or first-N
        nn_mask_dict: dict = None,                 # Area → list of neuron indices to exclude
        session_area_dict: dict = None,            # Override per-session areas or use grouped areas ["Label", "sub1", "sub2"]

        # ----- others ------------------------------- #
        ignore_info: bool = False,                 # Skip loading metadata datasets
        use_photostim: bool = False,               # Load photostim inputs from 'inputs-{area}' datasets
        photostim_areas: list = [],                # Areas receiving photostim (empty = all areas)
        info_names_override: list = None,          # Load these datasets as metadata, instead of those of type "info"
        info_keys: dict = {},                      # Synthetic metadata via callables: key → {'func': callable, 'kwargs': dict}
    ):
        super().__init__()
        self.save_hyperparameters()
        
    def setup(self, stage=None):
        hps = self.hparams
        self.train_session_datasets = []
        self.val_session_datasets = []
        self.val_session_indices = []
        resolve_sessions(hps)

        filename = os.path.join(hps.datapath, str(hps.filename), "data.h5")
        with h5py.File(filename, 'r') as file:
            for seidx, session_idx in enumerate(hps.session_idxs):
                group = session_group(file, session_idx)
                session_dataset, _ = load_session(group, session_idx, seidx, hps)

                if not hps.train_val_split_seed:
                    train_ds, val_ds = random_split(session_dataset, hps.p_split)
                else:
                    train_ds, val_ds = random_split(
                        session_dataset,
                        hps.p_split,
                        generator=torch.Generator().manual_seed(hps.train_val_split_seed)
                    )
                self.train_session_datasets.append(train_ds)
                self.val_session_datasets.append(val_ds)
                self.val_session_indices.append(val_ds.indices)


class FixedSplitDataModule(_SessionDataModule):
    """Load data that is already split into train.h5, val.h5 and test.h5.

    Unlike BasicDataModule, which randomly splits one data.h5, this uses the given
    splits as they are: train.h5 for fitting, val.h5 for validation, and test.h5 (if
    present) for `trainer.test`. Use it for benchmarks that define their own splits,
    such as IRCB '26.

    Expected folder structure, under `datapath`:
        <filename>/
        ├── train.h5
        ├── val.h5
        └── test.h5  (optional)

    Each file has the same structure as BasicDataModule's data.h5. A single-session
    file may also keep its `area-*` datasets at the root, as the IRCB '26 files do.
    Neurons selected with nn_lim / nn_mask_dict are chosen on the training split and
    the same neurons are used for validation and test.

    Datasets that are not of type "info" (e.g. the ground truth in an IRCB '26 test
    split) can be loaded as metadata by listing them in `info_names_override`; a name
    missing from a split is skipped for that split.
    """

    def __init__(
        self,
        # ----- main parameters ---------------------- #
        filename,                                  # Folder with train.h5, val.h5, test.h5 (relative to datapath)
        area_names,                                # List of brain area names
        session_idxs: list = [0],                  # Session indices to load
        time_dim: int = 200,                       # Number of time bins per trial (must be ≤ dataset time dimension)
        datapath: str = path.datapath,             # Base path to data directory

        # ----- batches ------------------------------ #
        batch_size: int = 16,                      # Training batch size per session
        val_batch_size_lim: int = None,            # Validation/test batch size cap (None = whole split)
        ragged: bool = False,                      # Enable ragged batch handling (variable-length trials)
        ragged_args: dict = {},                    # Arguments for ragged batch processing

        # ----- data subsampling --------------------- #
        batch_lim: int = None,                     # Max trials per session and split (None = all trials)
        nn_lim: int = None,                        # Max neurons per area (None = all neurons)
        nn_select: str = "maximum",                # Neuron selection strategy: 'maximum' (by std) or first-N
        nn_mask_dict: dict = None,                 # Area → list of neuron indices to exclude
        session_area_dict: dict = None,            # Override per-session areas or use grouped areas ["Label", "sub1", "sub2"]

        # ----- others ------------------------------- #
        ignore_info: bool = False,                 # Skip loading metadata datasets
        use_photostim: bool = False,               # Load photostim inputs from 'inputs-{area}' datasets
        photostim_areas: list = [],                # Areas receiving photostim (empty = all areas)
        info_names_override: list = None,          # Load these datasets as metadata, instead of those of type "info"
        info_keys: dict = {},                      # Synthetic metadata via callables: key → {'func': callable, 'kwargs': dict}
    ):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage=None):
        hps = self.hparams
        resolve_sessions(hps)
        folder = os.path.join(hps.datapath, str(hps.filename))

        # Each split is wrapped in a full-range Subset, like BasicDataModule's random
        # splits, so code that reads `.indices` / `.dataset` works with both.
        neurons = {}
        splits = {}
        for split in ("train", "val", "test"):
            filename = os.path.join(folder, f"{split}.h5")
            if split == "test" and not os.path.exists(filename):
                splits[split] = []
                continue
            splits[split] = []
            with h5py.File(filename, 'r') as file:
                for seidx, session_idx in enumerate(hps.session_idxs):
                    group = session_group(file, session_idx)
                    session_dataset, neurons[session_idx] = load_session(
                        group, session_idx, seidx, hps, neurons.get(session_idx)
                    )
                    splits[split].append(Subset(session_dataset, list(range(len(session_dataset)))))

        self.train_session_datasets = splits["train"]
        self.val_session_datasets = splits["val"]
        self.test_session_datasets = splits["test"]
        self.val_session_indices = [ds.indices for ds in self.val_session_datasets]
        self.test_session_indices = [ds.indices for ds in self.test_session_datasets]

    def test_dataloader(self):
        """Return CombinedLoader for the test split, one batch per session (capped by val_batch_size_lim)."""
        return self._eval_dataloader(self.test_session_datasets)


class SessionAreaDataset(Dataset):
    """Single-session dataset wrapping area-indexed neural data.

    Returns (Batch, info_dict) tuples where Batch contains encod_data and ext_input dicts.
    """

    def __init__(
        self,
        data_dict: dict,                       # trial_idx → area_name → (time, neurons) array
        info_list: list,                       # Per-trial metadata dicts
        hps: dict,
        ext_input_dict: dict = {},             # trial_idx → area_name → (time, inputs) array
        session_idx: int = 0,
    ):
        """Initialize SessionAreaDataset."""
        self.hps = hps
        self.session_idx = session_idx
        
        # Process data, info
        self.data_list = list(data_dict.values())
        self.info_list = info_list
        
        # Get external input, if applicable
        ext_input_list = list(ext_input_dict.values())
        self.empty_dict = {key: np.zeros((*value.shape[:1], 0))
                           for key, value in self.data_list[0].items()
                          }
        
        if len(ext_input_list) > 0:
            self.ext_input_gen = lambda idx: ext_input_list[idx]
        else:
            self.ext_input_gen = lambda idx: self.empty_dict
        
    def __getitem__(self, idx):
        """Return (Batch, info_dict) for trial idx."""
        return Batch(
                    encod_data=self.data_list[idx],
                    ext_input=self.ext_input_gen(idx),
                ), self.info_list[idx]

    def __len__(self):
        """Number of trials in this session."""
        return len(self.data_list)
    
def sample_and_split(
    filepath: str,
    newfilepath: str,
    area_names: list,
    sess_dict: dict,
):
    """Create multi-session HDF5 by subsampling trials and neurons from single-session file."""
    # Create folder and copy everything
    shutil.copytree(os.path.dirname(filepath), os.path.dirname(newfilepath), dirs_exist_ok=True)
    
    with h5py.File(filepath, 'r') as src, h5py.File(newfilepath, 'w') as dst:
        group = src['0']
        
        # Create multiple sessions
        for sess, (batch_idxs, nn_idxs) in sess_dict.items():
            
            dst_group = dst.create_group(str(sess))
            
            # Handle hidden states
            for area_name in area_names:

                # Extract
                if isinstance(area_name, str):
                    dataset_name = f"area-{area_name}"
                    ds = group[dataset_name]
                    assert ds.attrs.get("type") == "hidden_state"

                    arr = ds[:]
                    label_area_name = area_name

                elif isinstance(area_name, list):
                    arrs = []
                    for sub_area_name in area_name[1:]:
                        dataset_name = f"area-{sub_area_name}"
                        ds = group[dataset_name]
                        assert ds.attrs.get("type") == "hidden_state"

                        arr = ds[:]
                        arrs.append(arr)
                    arr = np.concatenate(arrs, axis=2)
                    label_area_name = area_name[0]

                # Sample based on sess_dict
                arr_modified = arr[batch_idxs][..., nn_idxs]
                dst_ds = dst_group.create_dataset('area-'+label_area_name, data=arr_modified)
                dst_ds.attrs["type"] = ds.attrs.get("type", "unknown")
                
            # Handle all other metadata
            for key in group.keys():
                if not key.startswith('area'):
                    ds = group[key]
                    arr_modified = ds[:][batch_idxs]
                    dst_ds = dst_group.create_dataset(key, data=arr_modified)
                    dst_ds.attrs["type"] = ds.attrs.get("type", "unknown")