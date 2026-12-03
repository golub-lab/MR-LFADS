"""RandomSplitDataModule and PresplitDataModule on the IRCB '26 delayed-memory files."""
import h5py
import numpy as np

from conftest import N_TIME
from mrlfads.datamodules import RandomSplitDataModule, PresplitDataModule

AREAS = ["A0", "A1", "A2"]


def _top_std(raw, n):
    return np.sort(np.argsort(raw.std(axis=(0, 1)))[::-1][:n])


def test_fixed_split_uses_given_splits(data_dir):
    dm = PresplitDataModule(
        filename=data_dir.name, area_names=AREAS, time_dim=N_TIME,
        nn_lim=5, info=["truth-inp"],
    )
    dm.setup()

    with h5py.File(data_dir / "val.h5") as val, h5py.File(data_dir / "test.h5") as test:
        assert len(dm.val_session_datasets[0]) == val["area-A0"].shape[0]
        assert len(dm.test_session_datasets[0]) == test["area-A0"].shape[0]

        # Neurons are chosen on the training split and reused for the test split
        batch, info = dm.test_session_datasets[0][3]
        for area in AREAS:
            keep = _top_std(val[f"area-{area}"][:, :N_TIME], 5)  # train.h5 is the val split here
            np.testing.assert_allclose(batch.encod_data[area], test[f"area-{area}"][3, :N_TIME][:, keep])

        # Ground truth only exists in the test split
        np.testing.assert_allclose(info["truth-inp"], test["truth-inp"][3])
    assert "truth-inp" not in dm.train_session_datasets[0][0][1]


def test_random_split_datamodule(data_dir):
    folder = data_dir.parent / "random_from_val"
    folder.mkdir(exist_ok=True)
    if not (folder / "data.h5").exists():
        (folder / "data.h5").symlink_to(data_dir / "val.h5")

    dm = RandomSplitDataModule(filename=folder.name, area_names=AREAS, time_dim=N_TIME, nn_lim=5)
    dm.setup()
    n_train, n_val = len(dm.train_session_datasets[0]), len(dm.val_session_datasets[0])

    with h5py.File(folder / "data.h5") as f:
        assert n_train + n_val == f["area-A0"].shape[0]
        assert n_val == round(0.15 * (n_train + n_val))
        subset = dm.train_session_datasets[0]
        batch, _ = subset[0]
        for area in AREAS:
            raw = f[f"area-{area}"][:, :N_TIME]
            keep = _top_std(raw, 5)
            np.testing.assert_allclose(batch.encod_data[area], raw[subset.indices[0]][:, keep])


def trial_number(group, hps, offset=0):
    """Custom metadata for the test below: each trial's position in the file, plus `offset`."""
    return np.arange(group["area-A0"].shape[0]) + offset


def test_info_names_and_custom_functions(data_dir):
    custom = {"name": "trial", "func": "test_datamodules.trial_number", "kwargs": {"offset": 100}}
    dm = PresplitDataModule(filename=data_dir.name, area_names=AREAS, time_dim=N_TIME,
                              info=["truth-inp", custom])
    dm.setup()
    _, info = dm.test_session_datasets[0][7]
    assert info["trial"] == 107 and info["truth-inp"].shape[-1] == 3
    _, info = dm.train_session_datasets[0][7]
    assert info["trial"] == 107 and "truth-inp" not in info

    dm = PresplitDataModule(filename=data_dir.name, area_names=AREAS, time_dim=N_TIME,
                              load_info=False, info=["truth-inp", custom])
    dm.setup()
    assert set(dm.test_session_datasets[0][0][1]) == {"batch"}
