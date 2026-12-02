"""Shared setup for the tests.

The tests train the memory-network example on the delayed-memory task from the
IRCB '26 benchmark (https://huggingface.co/datasets/ircb/IRCB-26). Only its
validation split is used (about 130 MB). It is downloaded once into
`$MRLFADS_TEST_CACHE` (default `~/.cache/mrlfads`) and reused afterwards.

mrlfads reads its data and result folders from `config/paths.py`, which each user
creates locally (see README, step 4). So that the tests never touch those folders,
this file points a throwaway `config` package at a temporary folder before mrlfads
is imported.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

REPO = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO / "examples" / "01_memory_network" / "main.yaml"
CACHE_DIR = Path(os.environ.get("MRLFADS_TEST_CACHE", Path.home() / ".cache" / "mrlfads"))
DATASET = "ircb_delayed_memory_gaussian"

N_TIME = 30  # time steps per trial used by the tests (the data has 200)
NN_LIM = 64  # the data has 512 neurons per area; the example config expects 64

# Small, fast settings for the memory-network example config. Training on the CPU
# is only meant for these tests; real training needs a CUDA GPU.
OVERRIDES = {
    "datamodule.filename": DATASET,
    "+datamodule.nn_lim": NN_LIM,
    "+datamodule.time_dim": N_TIME,
    "+model.do_compile": False,
    "model.seq_len": N_TIME,
    "model.ic_enc_seq_len": 5,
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


_make_config_package(_WORKDIR)


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_WORKDIR, ignore_errors=True)


@pytest.fixture(scope="session")
def data_file():
    """data.h5 for the delayed-memory task (validation split), in the temp datapath."""
    from mrlfads.download import download

    return download(
        "delayed_memory", obs="gaussian", splits=["val"],
        out_dir=_WORKDIR / "data" / DATASET,
        cache_dir=CACHE_DIR,
    )


@pytest.fixture
def example_config():
    return str(EXAMPLE_CONFIG)


@pytest.fixture
def overrides():
    return dict(OVERRIDES)
