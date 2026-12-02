<h2 align="center">
  Multi-Region Latent Factor Analysis via Dynamical Systems (MR-LFADS)
</h2>

  Neural recording technologies now enable simultaneous recording of population activity across many brain regions, motivating the development of data-driven models of communication between brain regions. However, existing models can struggle to disentangle the sources that influence recorded neural populations, leading to inaccurate portraits of inter-regional communication. Here, we introduce Multi-Region Latent Factor Analysis via Dynamical Systems (MR-LFADS), a sequential variational autoencoder designed to disentangle inter-regional communication, inputs from unobserved regions, and local neural population dynamics. In our paper [1], we showed that MR-LFADS outperforms existing approaches at identifying communication across dozens of simulations of task-trained multi-region networks. We also showed that, when applied to large-scale electrophysiology, MR-LFADS predicts brain-wide effects of circuit perturbations that were held out during model fitting. These validations on synthetic and real neural data position MR-LFADS as a promising tool for discovering principles of brain-wide information processing.

<p align="center">
  <a href="https://arxiv.org/abs/2506.19094">
    <img src="https://img.shields.io/badge/Publication-Our%20ICML%202025%20paper-blue?style=for-the-badge" alt="Publication">
  </a>
</p>

<!-- TABLE OF CONTENTS -->
<details open="open">
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#installation-and-setup">Installation and Setup</a></li>
    <li><a href="#tutorial">Tutorial</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#reference">Reference</a></li>
  </ol>
</details>


## Installation and Setup

> **Requirement:** A CUDA-capable GPU is required to train MR-LFADS.  
> CPU-only execution is not supported for training.

1. Clone the repository:
   ```sh
   git clone https://github.com/golub-lab/MR-LFADS.git
   cd MR-LFADS/
   ```
2. Create and activate a conda environment:
   ```sh
   conda create -n mrlfads_env python=3.11 -y
   conda activate mrlfads_env
   ```

3. (Optional) Install system dependencies required for `torch.compile`:

  > **Note:** This step is optional but recommended, as `torch.compile` can significantly speed up training.  
  > The instructions below are specific to **Ubuntu/Debian** systems (`apt-get`).
  > If `gcc` and `g++` are already installed, you can skip this step.

  Ubuntu / Debian:
  ```sh
  sudo apt-get update
  sudo apt-get install -y build-essential
  ```

  Verify required tools:
  ```sh
  gcc --version
  g++ --version
  make --version
  ```

4. Create a `config/` folder in the repository root, containing a file `paths.py`:
   ```sh
   mkdir config
   touch config/paths.py
   ```
   Then define the following paths in `config/paths.py` to match your local environment:
   ```python
   homepath = "/absolute/path/to/MR-LFADS"   # root directory of the repository
   datapath = "/absolute/path/to/data"       # directory for datasets
   resultpath = "/absolute/path/to/results"  # directory for training outputs
   ```
   > **Note:** `config/` is listed in `.gitignore`, so your local paths are never committed.
   > This step must be done before step 5, because `config` is installed as a package alongside `mrlfads`.

5. Run the setup script:
   ```sh
   bash env.sh
   ```
   This installs the pinned package versions from `requirements.txt` and then installs
   `mrlfads` in editable mode, with the extras for hyperparameter search (Ray Tune) and
   the tutorials (Jupyter). On Linux inside a conda environment, it also points
   `torch.compile` at `gcc`/`g++`. To install only the core package instead, run
   `pip install -e .`; the extras are `[hpsearch]`, `[notebooks]` and `[dev]`.

6. (Optional) Run the tests:
   ```sh
   pip install -e ".[dev]"
   pytest
   ```
   The tests download the validation split of the IRCB '26 delayed-memory task
   (about 130 MB, cached in `~/.cache/mrlfads`) and train the example model on it for one
   epoch. On a machine with a CUDA GPU, they also check that training runs on the GPU.
   (They train on the CPU as well, which is only meant for testing; real training needs
   a GPU.)

### Benchmark data

`mrlfads.download` fetches a task from the
[IRCB '26 benchmark](https://huggingface.co/datasets/ircb/IRCB-26) and converts it to
the MR-LFADS format, as `<datapath>/ircb_<task>_<obs>/data.h5`:
```sh
python -m mrlfads.download delayed_memory --obs gaussian
```
Use the folder name (here `ircb_delayed_memory_gaussian`) as `filename` in the datamodule
config. The number of neurons varies by task (512 per area for delayed memory, versus 64
in `examples/01_memory_network`), so either set `num_neurons` in the model config to
match, or add `nn_lim: 64` to the datamodule config to keep the 64 most variable neurons
per area. Run `python -m mrlfads.download --help` for the other tasks and options.

<!-- TUTORIAL -->
## Tutorial

See `tutorials/` for step-by-step instructions on how to prepare your dataset, configurate the MR-LFADS model, and perform inference on the trained model.

<!-- LICENSE -->
## License

See the LICENSE file.

<!-- CONTACT -->
## Contact

For questions or feedback, please contact: belleliu@uw.edu

## Reference
[1] Belle Liu, Jacob Sacks, and Matthew D. Golub. "Accurate Identification of Communication Between Multiple Interacting Neural Populations." *Proceedings of the 42nd International Conference on Machine Learning (ICML)*, 2025. https://arxiv.org/abs/2506.19094

If you use MR-LFADS, please cite:

```bibtex
@inproceedings{liu2025mrlfads,
  title     = {Accurate Identification of Communication Between Multiple Interacting Neural Populations},
  author    = {Liu, Belle and Sacks, Jacob and Golub, Matthew D.},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {267},
  year      = {2025},
  url       = {https://arxiv.org/abs/2506.19094}
}
```
