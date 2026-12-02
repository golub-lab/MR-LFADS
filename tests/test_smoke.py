"""End-to-end smoke tests: train for one epoch on the CPU, reload, evaluate, plot."""
import math

import matplotlib.pyplot as plt
import pytest
import torch

from mrlfads.run import run, _evaluate
from mrlfads.evals.metrics import fit_metrics
from mrlfads.evals import visualization


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory, data_file):
    """Train the memory-network example for one epoch; everything is written to a temp dir."""
    from conftest import EXAMPLE_CONFIG, OVERRIDES

    run_dir = tmp_path_factory.mktemp("run")
    mp = pytest.MonkeyPatch()
    mp.chdir(run_dir)
    try:
        torch.manual_seed(0)
        metrics = run(str(EXAMPLE_CONFIG), train=True, overrides=dict(OVERRIDES))
    finally:
        mp.undo()
    return run_dir, metrics


def test_train_one_epoch(trained_run):
    run_dir, metrics = trained_run
    for key in ["train/loss", "valid/recon", "valid/hn", "valid/r2"]:
        assert key in metrics, key
        assert math.isfinite(metrics[key]), (key, metrics[key])
    assert (run_dir / "configs" / "main.yaml").exists()
    assert list((run_dir / "lightning_checkpoints").glob("*.ckpt"))


def test_reload_and_evaluate(trained_run, example_config, overrides):
    run_dir, _ = trained_run
    model, datamodule, ckpt = run(
        example_config, train=False, checkpoint_dir=str(run_dir), overrides=overrides,
        checkpoint_override="last",
    )
    assert ckpt["epoch"] == 0

    trainer, metrics = _evaluate(model, datamodule, validate=True)
    assert math.isfinite(float(metrics["valid/recon"]))

    res = fit_metrics(model, metrics)
    assert set(res) >= {"total_loss", "heldin_bps", "heldout_bps"}
    assert all(math.isfinite(v) for v in res.values())

    visualization.plot_heldin_recon(model)
    visualization.plot_heldout_recon(model)
    visualization.plot_qc(model)
    plt.close("all")


def test_nn_lim_keeps_highest_variance_neurons(example_config, overrides, data_file):
    """With nn_lim, each area keeps its own top-std neurons, in their original order."""
    import h5py
    import numpy as np
    from conftest import N_TIME

    nn_lim = 5
    overrides.update({"+datamodule.nn_lim": nn_lim, "+datamodule.nn_select": "maximum"})
    datamodule = run(example_config, train=False, overrides=overrides)["datamodule"]
    datamodule.setup()
    subset = datamodule.train_session_datasets[0]
    trial = subset.indices[0]
    batch, _ = subset[0]

    with h5py.File(data_file, "r") as f:
        for area, data in batch.encod_data.items():
            raw = f["0"][f"area-{area}"][:, :N_TIME]  # the datamodule reads time_dim steps
            keep = np.sort(np.argsort(raw.std(axis=(0, 1)))[::-1][:nn_lim])
            np.testing.assert_allclose(np.asarray(data), raw[trial][:, keep], rtol=1e-6)
