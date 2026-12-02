"""End-to-end smoke tests: train for one epoch on the CPU, reload, evaluate, plot."""
import math

import matplotlib.pyplot as plt
import pytest
import torch

from mrlfads.run import run, _evaluate
from mrlfads.evals.metrics import fit_metrics
from mrlfads.evals import visualization


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory, data_dir):
    """Train the example for one epoch; everything is written to a temp dir."""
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

    # Test split, with the ground truth as metadata (as in tutorial 04)
    trainer.test(model, datamodule=datamodule, verbose=False)
    assert math.isfinite(float(trainer.logged_metrics["test/recon"]))
    info = model.current_info[0]
    assert info["truth-inp"].shape[0] == len(datamodule.test_session_datasets[0])
    assert "message-mesgs" in info
