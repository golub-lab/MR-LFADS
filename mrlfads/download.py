"""Download IRCB '26 benchmark data and convert it to the MR-LFADS data format.

The Inter-Regional Communication Benchmark (IRCB '26) hosts its datasets at
https://huggingface.co/datasets/ircb/IRCB-26 (CC BY 4.0). Each task has train,
val and test splits. Every split has one dataset per area at the top level,
`area-<name>` with shape (trials, time, neurons). The test split also holds the
ground truth, for example `truth-inp` (the stimulus to each area) and
`message-mesgs` (the true messages between areas).

MR-LFADS expects one `data.h5` per dataset, with one group per session (here a
single session, "0"). `python -m mrlfads.download <task>` writes two datasets
under `config.paths.datapath`:

    ircb_<task>_<obs>/data.h5        train + val splits, for fitting the model
                                     (MR-LFADS makes its own train/validation split)
    ircb_<task>_<obs>_test/data.h5   test split, with the ground truth stored as
                                     trial metadata (HDF5 type "info")

Usage:
    python -m mrlfads.download delayed_memory
    python -m mrlfads.download relay_decision --obs poisson
"""
import argparse
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import h5py
import numpy as np

HF_URL = "https://huggingface.co/datasets/ircb/IRCB-26/resolve/main"
SPLITS = ("train", "val", "test")


def dataset_name(task, obs, test=False):
    """Folder name under datapath, e.g. 'ircb_delayed_memory_gaussian'; use it as `filename`."""
    name = "ircb_" + task.replace("/", "_") + "_" + obs
    return name + "_test" if test else name


def download_split(task, obs, split, cache_dir):
    """Download one split file into `cache_dir` (skipped if already there); return its path."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    dest = Path(cache_dir) / task / obs / f"{split}.h5"
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HF_URL}/{task}/{obs}/{split}.h5"
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as response, tempfile.NamedTemporaryFile(
        dir=dest.parent, delete=False
    ) as tmp:
        shutil.copyfileobj(response, tmp)
    os.replace(tmp.name, dest)
    return dest


def convert(split_files, out_dir, session="0"):
    """Write the splits, concatenated along trials, as `<out_dir>/data.h5`.

    `area-*` datasets become neural activity. Any other dataset present in every
    split (the ground truth in the test split) is stored as trial metadata.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [h5py.File(f, "r") for f in split_files]
    try:
        keys = sorted(set.intersection(*(set(src.keys()) for src in sources)))
        if not any(k.startswith("area-") for k in keys):
            raise ValueError(f"No 'area-*' datasets found in {split_files}")
        with h5py.File(out_dir / "data.h5", "w") as out:
            group = out.create_group(session)
            for key in keys:
                parts = [src[key][:] for src in sources]
                data = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
                dset = group.create_dataset(key, data=data)
                dset.attrs.update(dict(sources[0][key].attrs))
                dset.attrs["type"] = "hidden_state" if key.startswith("area-") else "info"
            out.attrs["source"] = HF_URL.rsplit("/resolve", 1)[0]
            out.attrs["splits"] = ",".join(Path(f).stem for f in split_files)
    finally:
        for src in sources:
            src.close()
    return out_dir / "data.h5"


def _summary(path):
    with h5py.File(path, "r") as f:
        group = f["0"]
        lines = [f"Wrote {path}"]
        for key in group:
            shape = group[key].shape
            kind = group[key].attrs["type"]
            lines.append(f"  {key} ({kind}): {' x '.join(map(str, shape))}")
    print("\n".join(lines))


def download(task, obs="gaussian", splits=("train", "val"), out_dir=None, cache_dir=None):
    """Download the given splits of `task` and write them as one `<out_dir>/data.h5`.

    Args:
        task: Task path in the dataset repo, e.g. "delayed_memory", "relay_decision",
            or "cognitive_task_suite/dm_1/network_1".
        obs: Observation model, "gaussian" or "poisson".
        splits: Which of "train", "val", "test" to download and concatenate.
        out_dir: Output folder. Defaults to `<datapath>/<dataset_name(task, obs)>`,
            with a `_test` suffix when `splits` is ["test"].
        cache_dir: Where the raw split files are kept. Defaults to `<out_dir>/raw`.

    Returns:
        Path to the written data.h5.
    """
    splits = list(splits)
    if out_dir is None:
        import config.paths as path

        out_dir = Path(path.datapath) / dataset_name(task, obs, test=(splits == ["test"]))
    out_dir = Path(out_dir)
    cache_dir = Path(cache_dir) if cache_dir is not None else out_dir / "raw"
    files = [download_split(task, obs, s, cache_dir) for s in splits]
    path = convert(files, out_dir)
    _summary(path)
    return path


def download_task(task, obs="gaussian", datapath=None, cache_dir=None):
    """Write both datasets for `task`: train + val for fitting, and test with ground truth."""
    if datapath is None:
        import config.paths as path

        datapath = path.datapath
    datapath = Path(datapath)
    cache_dir = Path(cache_dir) if cache_dir is not None else datapath / "ircb_raw"
    train = download(task, obs, ["train", "val"], datapath / dataset_name(task, obs), cache_dir)
    test = download(task, obs, ["test"], datapath / dataset_name(task, obs, test=True), cache_dir)
    return train, test


def main():
    parser = argparse.ArgumentParser(
        description="Download an IRCB '26 task and convert it to the MR-LFADS data format."
    )
    parser.add_argument("task", help='e.g. "delayed_memory" or "cognitive_task_suite/dm_1/network_1"')
    parser.add_argument("--obs", default="gaussian", choices=["gaussian", "poisson"])
    parser.add_argument("--datapath", default=None, help="default: datapath in config/paths.py")
    parser.add_argument("--cache-dir", default=None, help="raw downloads; default: <datapath>/ircb_raw")
    args = parser.parse_args()
    download_task(args.task, args.obs, args.datapath, args.cache_dir)


if __name__ == "__main__":
    main()
