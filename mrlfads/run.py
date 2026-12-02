"""
Training, loading, and checkpoint management for PyTorch Lightning experiments.

This module provides the main entry points for running MR-LFADS experiments with
Hydra configuration management. It handles model instantiation, training loops,
checkpoint loading, and weight transfer between models.

Main Functions
--------------
run
    Instantiate and train/evaluate a model from Hydra configuration files.
load
    Load a trained model from checkpoint with optional validation.
load_from_hpsearch
    Load a model from hyperparameter search results by matching overrides.
transfer_modules
    Transfer pretrained weights between models (e.g., for transfer learning).
transfer_params
    Low-level parameter copying with shape checking and partial transfers.
register_toggle
    Register callbacks to toggle requires_grad during training.
"""
import os
import re
import math
import time
import shutil
import hashlib
import hydra
import torch
import logging
import warnings
import functools
import numpy as np
import torch.nn as nn
import pytorch_lightning as pl

from itertools import product
from glob import glob
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
from hydra.utils import call, instantiate
from hydra.core.hydra_config import HydraConfig
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

import config.paths as path
from mrlfads.utils.common_utils import replace_hps_str, flatten_params, find_directories, extract_numbers_after_equal, dir_matches_overrides

# Resolvers for reading config files
OmegaConf.register_new_resolver("eval", eval)
OmegaConf.register_new_resolver("relpath", lambda p: Path(__file__).parent / ".." / p)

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

def run(
    config_path: str,              # absolute path for the main config file
    train: bool = True,            # train the model
    nested: bool = False,          # if checkpoint dirs are nested, typically happens for hparam searches
    checkpoint_dir: str = None,    # directory that stores checkpoints
    overrides: dict = {},          # hparam overrides
    checkpoint_override: str = None,  # specific checkpoint filename or pattern to load (e.g., "last.ckpt", "349-5250")
    model_overrides: list = None,  # list of (transform_func, kwargs) tuples to modify model before training
    copy_files: bool = True,       # copy config YAMLs to output directory (disable for resume runs)
):
    """
    Instantiate and run a PyTorch Lightning experiment from Hydra configuration.

    Composes config from YAML files, applies overrides, instantiates model/datamodule,
    and either trains from scratch, resumes from checkpoint, or loads for evaluation.
    Automatically copies config files to output directory for reproducibility.

    Three modes of operation:
    1. Training mode (train=True): Runs trainer.fit(), optionally resuming from checkpoint_dir.
       Returns a dict of the final-epoch logged metrics as floats (e.g. 'valid/hn',
       'valid/recon'), so hyperparameter searches can report them.
    2. Evaluation mode (train=False, checkpoint_dir provided): Loads checkpoint and returns
       (model, datamodule, ckpt) tuple for inference.
    3. Dry-run mode (train=False, no checkpoint_dir): Instantiates model/datamodule/trainer
       without training. Returns {'model': ..., 'datamodule': ..., 'trainer': ...} dict.
    """
    # Assertions
    assert checkpoint_dir is None or model_overrides is None
    
    # Derive relative path
    config_file = Path(config_path).expanduser()
    if not config_file.is_absolute():
        config_file = (Path.cwd() / config_file).resolve()
    cfg_dir = config_file.parent          # absolute directory containing YAMLs
    cfg_name = config_file.stem           # filename without extension, e.g. "main" for main.yaml

    # Compose the main config from that directory
    overrides_list = [f"{k}={v}" for k, v in flatten_params(overrides).items()]
    with initialize_config_dir(version_base="1.1", config_dir=str(cfg_dir)):
        config = compose(config_name=cfg_name, overrides=overrides_list)
    print('Config path: ', config_path)
    print('Checkpoint path: ', checkpoint_dir)

    # Training runs on a CUDA GPU (the default). Fail early, with a clear message,
    # if there is none. Setting `trainer.accelerator: cpu` skips this check; CPU
    # training is only meant for the tests in tests/.
    if train and config.trainer.get("accelerator", "gpu") in ("gpu", "cuda"):
        check_cuda()

    # Copy all config files (only do so in `train` mode)
    if train:
        # Collect hydra metadata to access config file paths
        metadata = {}
        with initialize_config_dir(version_base="1.1", config_dir=str(cfg_dir)):
            cfg = compose(
                config_name=cfg_name,
                return_hydra_config=True  # ensure cfg.hydra exists
            )
            HydraConfig().set_config(cfg)
            hydra_cfg = HydraConfig.get()
            metadata.update(OmegaConf.to_container(hydra_cfg.runtime.choices))

        # Copy config files into result folder (relative to current working dir)
        if copy_files:
            os.makedirs("./configs", exist_ok=True)

            for folder in metadata:
                if "hydra" not in folder:
                    source_path = os.path.join(str(cfg_dir), folder, metadata[folder] + ".yaml")
                    destination_path = os.path.join(".", "configs", folder)
                    os.makedirs(destination_path, exist_ok=True)
                    shutil.copy(source_path, destination_path)

            # Copy the primary config file itself
            shutil.copy(os.path.join(str(cfg_dir), config_file.name), "./configs")

    # Seed and instantiate datamodule/model
    if config.get("seed") is not None:
        pl.seed_everything(config.seed, workers=True)

    datamodule = instantiate(config.datamodule, _convert_="all")
    model = instantiate(config.model)

    # Helper to pick a unique base directory from patterns (for nested checkpoints)
    def get_base_dirs(patterns):
        base_dirs = find_directories(checkpoint_dir, *patterns)
        if len(base_dirs) == 1:
            return base_dirs

        target_vals = [float(p.split("=", 1)[1]) for p in patterns]
        matching_idxs = []
        for i, d in enumerate(base_dirs):
            dir_vals = extract_numbers_after_equal(d)
            if np.all(np.array(target_vals) == np.array(dir_vals)):
                matching_idxs.append(i)

        if len(matching_idxs) == 1:
            return [base_dirs[matching_idxs[0]]]

        if len(base_dirs) == 0:
            raise FileNotFoundError(
                f"No directory in {checkpoint_dir} matches overrides {patterns}"
            )
        raise RuntimeError(
            f"Overrides {patterns} match {len(base_dirs)} directories in {checkpoint_dir}; "
            "add overrides to pick one:\n" + "\n".join(map(str, base_dirs))
        )

    # If a checkpoint directory is provided, locate the most recent checkpoint
    ckpt_path = checkpoint_override
    if checkpoint_dir is not None:
        if nested:
            assert overrides_list != [], "Nested directories require parameter overrides as the pattern finder."
            patterns = [replace_hps_str(override) for override in overrides_list]
            base_dirs = get_base_dirs(patterns)
            base_dir = base_dirs[0]
        else:
            base_dir = str(checkpoint_dir)

        ckpt_pattern = os.path.join(base_dir, "lightning_checkpoints", "*.ckpt")
        candidates = glob(ckpt_pattern)
        # ckpt_path = next((p for p in candidates if p.endswith("last.ckpt")), None)
        if len(candidates) == 0:
            raise FileNotFoundError(
                f"No checkpoints found: nothing matches {ckpt_pattern}. "
                "Check checkpoint_dir, or that training saved checkpoints "
                "(ModelCheckpoint dirpath: lightning_checkpoints)."
            )
        if ckpt_path is None:
            def epoch_key(p):
                stem = Path(p).stem  # e.g. "349-5250"
                m = re.fullmatch(r"(\d+)-(\d+)", stem)
                return int(m.group(1)) if m else -1 # to guard against 'last', 'best', etc.
            ckpt_path = max(candidates, key=epoch_key)
        else:
            matches = [p for p in candidates if ckpt_path in os.path.basename(p)]
            if len(matches) == 0:
                raise FileNotFoundError(
                    f"No checkpoint matching pattern '{ckpt_path}' found in {ckpt_pattern}"
                )
            if len(matches) > 1:
                raise RuntimeError(
                    f"Multiple checkpoints match pattern '{ckpt_path}':\n" +
                    "\n".join(matches)
                )
            ckpt_path = matches[0]
            
    elif model_overrides is not None:
        for (transform, kwargs) in model_overrides: model = transform(model, **kwargs)

    # Training flow
    if train:
        # Used only for keys that the config's `trainer:` section does not set
        trainer_defaults = dict(
            accelerator="gpu",
            devices="auto",
            gradient_clip_val=0.5,
            gradient_clip_algorithm="value",
            num_sanity_val_steps=0,
        )
        trainer_kwargs = {k: v for k, v in trainer_defaults.items() if k not in config.trainer}
        trainer = instantiate(
            config.trainer,
            callbacks=[instantiate(c) for c in config.callbacks.values()],
            logger=[instantiate(lg) for lg in config.logger.values()],
            **trainer_kwargs,
        )
        trainer.fit(
            model=model,
            datamodule=datamodule,
            ckpt_path=ckpt_path if checkpoint_dir else None,
        )
        return {k: float(v) for k, v in trainer.callback_metrics.items()}

    # Evaluation-only flow: restore from checkpoint and return artifacts
    elif checkpoint_dir:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        return model, datamodule, ckpt

    else:
        trainer = pl.Trainer(
            max_epochs=10,
            accelerator="auto",
            devices="auto"
        )
        return {'model': model, 'datamodule': datamodule, 'trainer': trainer}

def _evaluate(model, datamodule, validate=True):
    """Build a write-nothing trainer and optionally run one validation pass.

    The trainer has no logger and no checkpointing, so nothing is written to the
    current directory. `trainer.logged_metrics` is still filled by `validate`.
    """
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
    )
    model.eval()
    if validate:
        trainer.validate(model, datamodule=datamodule, verbose=False)
        metrics = trainer.logged_metrics
    else:
        metrics = None
    return trainer, metrics

def load(
    config_path: str,
    validate: bool=True,
    to_scratch: bool=False,
    checkpoint_override: str = None,
):
    """
    Load trained model from checkpoint with optional validation pass.

    Loads model/datamodule from config and most recent checkpoint in the same directory.
    With `to_scratch=True`, the run folder is first copied to `<homepath>/scratch/` and
    loaded from there, for result folders on read-only filesystems.
    Returns dict with model, datamodule, trainer, validation metrics, and checkpoint.
    """
    # Get config path
    CUR_DIR = os.getcwd()
    config_path = Path(config_path)
    run_dir = str(config_path.parent.parent)
    foldername = config_path.parent.parent.name

    # Optionally copy the run folder to a writable location (read-only result folders)
    if to_scratch:
        new_dir = os.path.join(path.homepath, 'scratch', foldername)
        shutil.copytree(run_dir, new_dir, dirs_exist_ok=True)
        run_dir = new_dir
        config_path = Path(run_dir) / '/'.join(config_path.parts[-2:])
    else:
        pass

    # Switch to the `RUN_DIR` and load the model from checkpoint
    os.chdir(run_dir)
    try:
        model, datamodule, ckpt = run(
            str(config_path),
            train = False,
            checkpoint_dir = run_dir,
            checkpoint_override = checkpoint_override,
        )
    finally:
        os.chdir(CUR_DIR)

    trainer, metrics = _evaluate(model, datamodule, validate)

    # Return
    state_dict = {
        "model": model,
        "datamodule": datamodule,
        "trainer": trainer,
        "metrics": metrics,
        "ckpt": ckpt,
    }
    return state_dict

def load_from_hpsearch(
    run_dir: str,
    rel_config_path: str,
    overrides: dict,
    validate: bool=True,
    to_scratch: bool=False,
    specified_hps: list = [],
    derived_hps: list = [],
    checkpoint_override: str = None,
):
    """
    Load model from Ray Tune hyperparameter search results by matching override patterns.

    Designed for results from a Ray Tune grid search (e.g. examples/01_memory_network/hpsearch.py),
    where Ray Tune creates subdirectories with
    key=value naming (e.g., "trainable_abc_model_lr_init=0.001,model_gen_dim=50").
    Searches run_dir for subdirectory matching specified_hps, then loads config and
    checkpoint with derived_hps applied as overrides.

    Expected directory structure:
        run_dir/
        ├── trainable_xxxxx_key1=value1,key2=value2/
        │   ├── configs/main.yaml
        │   └── lightning_checkpoints/*.ckpt
        └── trainable_yyyyy_key1=value3,key2=value4/
            └── ...

    Example:
        load_from_hpsearch(
            run_dir="project1/",
            rel_config_path="configs/main.yaml",
            overrides={'model.lr_init': 0.001, 'model.gen_dim': 50},
            specified_hps=['model.lr_init'],  # match dir by lr only
            derived_hps=['model.gen_dim'],    # apply gen_dim after loading
        )

    Note: Dots in keys are replaced with underscores in directory names (Ray convention).
    With `to_scratch=True`, run_dir is first copied to `<homepath>/scratch/` (for
    read-only result folders).
    """
    # Get config path
    CUR_DIR = os.getcwd()
    run_dir = Path(run_dir)

    # Optionally copy the run folder to a writable location (read-only result folders)
    foldername = run_dir.name
    if to_scratch:
        new_dir = os.path.join(path.homepath, 'scratch', foldername)
        shutil.copytree(str(run_dir), new_dir, dirs_exist_ok=True)
        run_dir = Path(new_dir)
    else:
        pass

    # Separate out 'specified' versus 'derived' hps
    if len(specified_hps) == 0: specified_hps = list(overrides.keys())
    if len(derived_hps) == 0: derived_hps = list(overrides.keys())

    temp = {k: overrides[k] for k in specified_hps}
    candidates = [
        sub for sub in run_dir.iterdir()
        if sub.is_dir() and dir_matches_overrides(sub.name, temp)
    ]
    
    if len(candidates) == 0:
        raise FileNotFoundError(f"No trial directory in {run_dir} matches {temp}")
    if len(candidates) > 1:
        raise RuntimeError(
            f"{len(candidates)} trial directories in {run_dir} match {temp}; "
            "add keys to `specified_hps` to pick one:\n"
            + "\n".join(str(c) for c in candidates)
        )

    sub = candidates[0]
    config_path = run_dir / sub / rel_config_path

    # Switch to the `RUN_DIR` and load the model from checkpoint
    os.chdir(run_dir)
    try:
        model, datamodule, ckpt = run(
            str(config_path),
            overrides = {k:v for k, v in overrides.items() if k in derived_hps},
            train = False,
            checkpoint_dir = str(run_dir / sub),
            checkpoint_override = checkpoint_override,
        )
    finally:
        os.chdir(CUR_DIR)

    trainer, metrics = _evaluate(model, datamodule, validate)

    # Return
    state_dict = {
        "model": model,
        "datamodule": datamodule,
        "trainer": trainer,
        "metrics": metrics,
        "ckpt": ckpt,
    }
    return state_dict


# ---------- Copy model weights ---------- #

def transfer_modules(
    new_model,
    load_type: str,
    load_type_kwargs: dict,
    transfer_dict: dict,
    requires_grad_off: bool = False,
):
    """
    Transfer pretrained module weights from old model to new model.

    Loads old model via load_type ('single', 'hpsearch', 'preloaded'), then copies
    specified components (encoder, decoder, communicator, etc.) per area according
    to transfer_dict. Useful for transfer learning or initializing from pretrained.
    """
    # Load model according to load type
    if load_type == 'single':
        old_state_dict = load(**load_type_kwargs)
    elif load_type == 'hpsearch':
        old_state_dict = load_from_hpsearch(**load_type_kwargs)
    elif load_type == 'preloaded':
        old_state_dict = {'model': load_type_kwargs}
    else:
        raise ValueError()
        
    old_model = old_state_dict['model']
    
    # Transfer
    for area_name, transfer_comps in transfer_dict.items():
        print(f'Transfering weights of {area_name}...')
        old_area = old_model.areas[area_name]
        new_area = new_model.areas[area_name]

        for comp in transfer_comps:
            old_comp = getattr(old_area, comp, None)
            new_comp = getattr(new_area, comp, None)

            if old_comp is None or new_comp is None:
                raise ValueError(f"component '{comp}' not found on area '{area_name}'")

            transfer_params(old_comp, new_comp, requires_grad_off=requires_grad_off)
    
    return new_model

def transfer_params(
    old: nn.Module,
    new: nn.Module,
    verbose: bool = True,
    requires_grad_off: bool = False,
):
    """
    Copy parameters from old module to new module with shape-aware matching.

    Transfers exact matches and performs partial front-aligned copies when old tensor
    fits within new tensor dimensions. Optionally freezes transferred parameters by
    setting requires_grad=False. Useful for partial weight initialization.
    """
    old_sd = old.state_dict()
    new_sd = new.state_dict()

    transferred_keys = set()

    for key, old_tensor in old_sd.items():
        if key not in new_sd:
            if verbose:
                print(f"[transfer] '{key}' not present in new component – skipping")
            continue

        new_tensor = new_sd[key]

        if old_tensor.shape == new_tensor.shape:
            new_tensor.copy_(old_tensor)
            transferred_keys.add(key)
            if verbose:
                print(f"[transfer] copied '{key}'")
            continue

        if verbose:
            print(
                f"[transfer] shape mismatch for '{key}': "
                f"{tuple(old_tensor.shape)} vs {tuple(new_tensor.shape)}"
            )

        # Partial front-aligned copy if old fits inside new
        if (
            old_tensor.ndim == new_tensor.ndim
            and all(o <= n for o, n in zip(old_tensor.shape, new_tensor.shape))
        ):
            slices = tuple(slice(0, s) for s in old_tensor.shape)
            new_tensor[slices].copy_(old_tensor)
            transferred_keys.add(key)
            if verbose:
                print(
                    f"[transfer] partially copied '{key}' into leading slice "
                    f"{slices}"
                )
        else:
            if verbose:
                print(f"[transfer] '{key}' does not fit in new tensor – skipping")

    if requires_grad_off:
        for key, param in new.named_parameters():
            if key in transferred_keys:
                param.requires_grad_(False)
                if verbose:
                    print(f"[transfer] turned requires_grad off for '{key}'")
                    
def register_toggle(
    new_model,
    components: list,
    trigger: int,
    verbose: bool= True,
):
    """
    Register callback to toggle requires_grad for specified components at given epoch.

    Stores toggle function in model's registered_funcs dict for all areas. Useful for
    staged training (e.g., freeze encoder initially, unfreeze after warmup).
    """
    for area in new_model.areas.values():
        area.registered_funcs['toggle'] = (trigger, {'components': components, 'requires_grad': True, 'verbose': verbose})
    return new_model
