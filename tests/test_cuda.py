"""Training needs a working CUDA GPU; these tests check that requirement both ways."""
import math

import pytest
import torch

from mrlfads.run import run
from mrlfads.utils.torch_utils import check_cuda

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")


@pytest.mark.skipif(torch.cuda.is_available(), reason="machine has a CUDA GPU")
def test_training_without_gpu_raises(example_config, overrides, tmp_path, monkeypatch):
    """Without a GPU, the default (GPU) training fails early with a clear message."""
    monkeypatch.chdir(tmp_path)
    overrides.pop("+trainer.accelerator")
    overrides.pop("+trainer.devices")
    with pytest.raises(RuntimeError, match="needs a CUDA GPU"):
        run(example_config, train=True, overrides=overrides)
    assert not (tmp_path / "configs").exists()  # failed before writing anything


@needs_gpu
def test_check_cuda_passes():
    check_cuda()


@needs_gpu
def test_train_one_epoch_on_gpu(example_config, overrides, data_dir, tmp_path, monkeypatch):
    """One epoch on the GPU, as in real training (checks the CUDA install end to end)."""
    monkeypatch.chdir(tmp_path)
    overrides.pop("+trainer.accelerator")
    overrides.pop("+trainer.devices")
    metrics = run(example_config, train=True, overrides=overrides)
    assert math.isfinite(metrics["valid/recon"])
