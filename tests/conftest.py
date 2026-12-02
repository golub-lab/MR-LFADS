"""Shared setup for the tests.

The tests train the example in examples/01_delayed_memory on the delayed-memory
task from the IRCB '26 benchmark (https://huggingface.co/datasets/ircb/IRCB-26).
To keep the download small, the tests use its validation and test splits (about
250 MB), with the validation split also standing in for the training split. They
are downloaded once into `$MRLFADS_TEST_CACHE` (default `~/.cache/mrlfads`) and
reused afterwards.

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
EXAMPLE_CONFIG = REPO / "examples" / "01_delayed_memory" / "main.yaml"
CACHE_DIR = Path(os.environ.get("MRLFADS_TEST_CACHE", Path.home() / ".cache" / "mrlfads"))

sys.path.insert(0, str(REPO / "tutorials"))
import download_data  # noqa: E402

DATASET = download_data.dataset_name("delayed_memory", "gaussian")

N_TIME = 30  # time steps per trial used by the tests (the data has 200)

# Small, fast settings for the example config. Training on the CPU
# is only meant for these tests; real training needs a CUDA GPU.
OVERRIDES = {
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
def data_dir():
    """The example dataset folder (train.h5, val.h5, test.h5) in the temp datapath.

    train.h5 and val.h5 both link to the cached validation split; test.h5 links to
    the cached test split.
    """
    cached = download_data.download("delayed_memory", "gaussian", CACHE_DIR, splits=["val", "test"])
    folder = _WORKDIR / "data" / DATASET
    folder.mkdir(parents=True, exist_ok=True)
    for split, source in [("train", "val"), ("val", "val"), ("test", "test")]:
        (folder / f"{split}.h5").symlink_to(cached / f"{source}.h5")
    return folder


@pytest.fixture
def example_config():
    return str(EXAMPLE_CONFIG)


@pytest.fixture
def overrides():
    return dict(OVERRIDES)
