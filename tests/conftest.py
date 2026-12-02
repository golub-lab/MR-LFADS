"""Shared setup for the smoke tests.

mrlfads reads its data and result folders from `config/paths.py`, which each user
creates locally (see README, step 4). Before mrlfads is imported, this file builds a
throwaway `config` package pointing at a temporary folder, and writes a tiny
synthetic dataset there in the format of the memory-network example.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

REPO = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO / "examples" / "01_memory_network" / "main.yaml"

N_TRIALS, N_TIME, N_NEURONS = 24, 30, 64  # 64 neurons per area, as in the example config
AREAS = ["A0", "A1", "A2"]

# Small, fast settings for the memory-network example config
OVERRIDES = {
    "+model.do_compile": False,
    "model.seq_len": N_TIME,
    "model.ic_enc_seq_len": 5,
    "+datamodule.time_dim": N_TIME,
    "+trainer.accelerator": "cpu",
    "+trainer.devices": 1,
    "trainer.max_epochs": 1,
    "trainer.log_every_n_steps": 1,
}

_WORKDIR = Path(tempfile.mkdtemp(prefix="mrlfads_tests_"))


def _make_config_package(root):
    pkg = root / "stub" / "config"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "paths.py").write_text(
        f"homepath = {str(REPO)!r}\n"
        f"datapath = {str(root / 'data')!r}\n"
        f"resultpath = {str(root / 'results')!r}\n"
    )
    sys.path.insert(0, str(root / "stub"))


def _make_dataset(root):
    folder = root / "data" / "memory_network_icml2025"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    with h5py.File(folder / "data.h5", "w") as f:
        group = f.create_group("0")
        for area in AREAS:
            data = rng.normal(size=(N_TRIALS, N_TIME, N_NEURONS)).astype("float32")
            group.create_dataset(f"area-{area}", data=data).attrs["type"] = "hidden_state"


_make_config_package(_WORKDIR)
_make_dataset(_WORKDIR)


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_WORKDIR, ignore_errors=True)


@pytest.fixture
def data_file():
    return _WORKDIR / "data" / "memory_network_icml2025" / "data.h5"


@pytest.fixture
def example_config():
    return str(EXAMPLE_CONFIG)


@pytest.fixture
def overrides():
    return dict(OVERRIDES)
