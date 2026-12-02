"""Download IRCB '26 benchmark data and convert it to the MR-LFADS data format.

The Inter-Regional Communication Benchmark (IRCB '26) hosts its datasets at
https://huggingface.co/datasets/ircb/IRCB-26 (CC BY 4.0). Each split is an HDF5
file with one dataset per area at the top level, `area-<name>` with shape
(trials, time, neurons). MR-LFADS expects one `data.h5` per dataset, with one
group per session (here a single session, "0") holding those area datasets.
This module downloads the requested splits, concatenates them along trials and
writes `<out_dir>/data.h5`; MR-LFADS makes its own train/validation split.

The number of neurons differs between tasks and from the example configs.
For example, the delayed-memory task has 512 units per area, while
`examples/01_memory_network` is configured for 64. Either set the area's
`num_neurons` in the model config to match the data, or keep the config and
add `nn_lim: 64` to the datamodule config, which keeps each area's 64 most
variable neurons.

Usage:
    python -m mrlfads.download delayed_memory --obs gaussian
    python -m mrlfads.download cognitive_task_suite/dm_1/network_1 --obs poisson --splits train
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


def default_out_dir(task, obs):
    """`<datapath>/ircb_<task>_<obs>`, using `datapath` from config/paths.py."""
    import config.paths as path

    name = "ircb_" + task.replace("/", "_") + "_" + obs
    return Path(path.datapath) / name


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
    """Concatenate the splits along trials into `<out_dir>/data.h5` (one session group)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [h5py.File(f, "r") for f in split_files]
    try:
        area_keys = sorted(k for k in sources[0].keys() if k.startswith("area-"))
        if not area_keys:
            raise ValueError(f"No 'area-*' datasets found in {split_files[0]}")
        with h5py.File(out_dir / "data.h5", "w") as out:
            group = out.create_group(session)
            for key in area_keys:
                data = np.concatenate([src[key][:] for src in sources], axis=0)
                dset = group.create_dataset(key, data=data)
                dset.attrs.update(dict(sources[0][key].attrs))
                dset.attrs["type"] = "hidden_state"
            out.attrs["source"] = HF_URL.rsplit("/resolve", 1)[0]
            out.attrs["splits"] = ",".join(Path(f).stem for f in split_files)
    finally:
        for src in sources:
            src.close()
    return out_dir / "data.h5"


def download(task, obs="gaussian", splits=("train", "val"), out_dir=None, cache_dir=None):
    """Download `task` from IRCB '26 and write it as `<out_dir>/data.h5`.

    Args:
        task: Task path in the dataset repo, e.g. "delayed_memory", "relay_decision",
            or "cognitive_task_suite/dm_1/network_1".
        obs: Observation model, "gaussian" or "poisson".
        splits: Which of "train", "val", "test" to download and concatenate.
        out_dir: Output folder. Defaults to `<datapath>/ircb_<task>_<obs>`.
        cache_dir: Where the raw split files are kept. Defaults to `<out_dir>/raw`.

    Returns:
        Path to the written data.h5. Use the folder name as the datamodule's `filename`.
    """
    out_dir = Path(out_dir) if out_dir is not None else default_out_dir(task, obs)
    cache_dir = Path(cache_dir) if cache_dir is not None else out_dir / "raw"
    files = [download_split(task, obs, s, cache_dir) for s in splits]
    path = convert(files, out_dir)
    with h5py.File(path, "r") as f:
        shapes = {k: f["0"][k].shape for k in f["0"]}
    print(f"Wrote {path}")
    for key, shape in shapes.items():
        print(f"  {key}: {shape[0]} trials x {shape[1]} time steps x {shape[2]} neurons")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", help='e.g. "delayed_memory" or "cognitive_task_suite/dm_1/network_1"')
    parser.add_argument("--obs", default="gaussian", choices=["gaussian", "poisson"])
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=SPLITS)
    parser.add_argument("--out-dir", default=None, help="default: <datapath>/ircb_<task>_<obs>")
    parser.add_argument("--cache-dir", default=None, help="default: <out-dir>/raw")
    args = parser.parse_args()
    download(args.task, args.obs, args.splits, args.out_dir, args.cache_dir)


if __name__ == "__main__":
    main()
