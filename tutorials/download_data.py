"""Download a task from the IRCB '26 benchmark for the tutorials.

The Inter-Regional Communication Benchmark (IRCB '26) hosts its datasets at
https://huggingface.co/datasets/ircb/IRCB-26 (CC BY 4.0). Each task comes as
train.h5, val.h5 and test.h5. Every file has one dataset per area at its root,
`area-<name>` with shape (trials, time, neurons); the test file also holds the
ground truth, e.g. `truth-inp` (the stimulus to each area) and `message-mesgs`
(the messages between areas).

The files are saved unchanged as `<datapath>/ircb_<task>_<obs>/{train,val,test}.h5`,
which `mrlfads.datamodules.FixedSplitDataModule` reads directly.

Usage (from the repository root):
    python tutorials/download_data.py delayed_memory
    python tutorials/download_data.py relay_decision --obs poisson
"""
import argparse
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

HF_URL = "https://huggingface.co/datasets/ircb/IRCB-26/resolve/main"
SPLITS = ("train", "val", "test")


def dataset_name(task, obs):
    """Folder name under datapath, e.g. 'ircb_delayed_memory_gaussian'; use it as `filename`."""
    return "ircb_" + task.replace("/", "_") + "_" + obs


def download_split(task, obs, split, folder):
    """Download one split to `<folder>/<split>.h5`, unless it is already there; return the path."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    dest = Path(folder) / f"{split}.h5"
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


def download(task, obs="gaussian", datapath=None, splits=SPLITS):
    """Download `task` into `<datapath>/<dataset_name(task, obs)>/`; return that folder."""
    if datapath is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root, for config/
        import config.paths as path

        datapath = path.datapath
    folder = Path(datapath) / dataset_name(task, obs)
    for split in splits:
        download_split(task, obs, split, folder)
    print(f"Saved {', '.join(splits)} to {folder}")
    return folder


def main():
    parser = argparse.ArgumentParser(description="Download a task from the IRCB '26 benchmark.")
    parser.add_argument("task", help='e.g. "delayed_memory" or "cognitive_task_suite/dm_1/network_1"')
    parser.add_argument("--obs", default="gaussian", choices=["gaussian", "poisson"])
    parser.add_argument("--datapath", default=None, help="default: datapath in config/paths.py")
    args = parser.parse_args()
    download(args.task, args.obs, args.datapath)


if __name__ == "__main__":
    main()
