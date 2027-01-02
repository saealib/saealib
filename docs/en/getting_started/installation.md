---
primary_layer: layer1
---

# Installation

## Requirements
- Python 3.11–3.15

See [pyproject.toml](https://github.com/saealib/saealib/blob/main/pyproject.toml) for the exact versions of the dependencies.

## Installing the beta

The current beta, `0.2.0b1`, is published as a pre-release. In a fresh environment, pin this beta first; an exact version installs without `--pre` and installs only the minimal dependencies.
```bash
pip install "saealib==0.2.0b1"
```
Using `pip install --pre saealib` without a pin installs the latest pre-release, but `--pre` also allows pre-releases of dependencies: at the time of writing it selected `scipy 2.0.0rc1` instead of the stable `scipy 1.18.1`.
To install with all dependencies:
```bash
pip install "saealib[all]==0.2.0b1"
```
If 0.1.0 is already installed, upgrade it; the unpinned `pip install --pre saealib` can leave 0.1.0 installed because it already satisfies the requirement:
```bash
pip install --upgrade "saealib==0.2.0b1"
# or follow the latest eligible pre-release (this also allows dependency pre-releases)
pip install --upgrade --pre saealib
```
On a fresh install, `pip install saealib` without `--pre` installs the latest stable release (0.1.0), not this beta.
See [here](#install-options) for the available options.

:::{warning}
Public names and APIs of this beta may change across beta releases. The Fidelity planners (`sl.evaluation_planner.Fidelity` and `sl.evaluation_planner.FidelityPromotion`) are refused before a run, and saving or resuming a run is not supported; `saealib --help` lists only `run`, while `saealib resume --run ...` is still accepted and refused with the same message. `max_fe` is a soft limit that a started step can exceed; `Problem.hard_max_fe` is a strict limit that is never exceeded.
:::

## Specifying a version
Specify a version as follows.
```bash
pip install "saealib==X.Y.Z"
# example for this beta:
pip install "saealib==0.2.0b1"
```
Specify the latest pre-release version as follows. Add `--upgrade` to either command when an older version is already installed. An unpinned `--pre` also allows pre-releases of dependencies, such as `scipy 2.0.0rc1`.
```bash
pip install --pre saealib
```

(install-options)=
## Specifying options
Some packages are enabled by adding extra dependencies.
Install these dependencies at the same time by specifying options as follows.
```bash
pip install "saealib[opt1,opt2,...]==0.2.0b1"
# example:
pip install "saealib[sklearn,parallel]==0.2.0b1"
```
To install all dependencies:
```bash
pip install "saealib[all]==0.2.0b1"
```
All options are shown in the following table.
| Option | Adds |
|---|---|
| `sklearn` | scikit-learn-based surrogate models |
| `xgboost` | XGBoost surrogate model |
| `lightgbm` | LightGBM surrogate model |
| `torch` | PyTorch-based components |
| `pymoo` | `sl.crossover.Pymoo`/`sl.mutation.Pymoo`/`sl.algorithm.Pymoo`/`PymooProblem` adapters |
| `parallel` | Parallel evaluation via joblib |
| `deap` | DEAP algorithm and operator adapters |
| `viz` | Matplotlib-based result and history plots |
| `tqdm` | tqdm progress bars for experiment sweeps |
| `rich` | Rich progress bars for experiment sweeps |
| `hdf5` | HDF5 trial-result storage and loading via h5py |
| `all` | All optional dependencies listed above |

On Python 3.15, the `hdf5` extra omits `h5py` because no h5py wheel for Python 3.15 is available yet.

## Optional packages for examples

Examples that use `sl.surrogate.SklearnGPR` (EGO, GP-UCB, and MaxUnc) require the `sklearn` extra (`pip install "saealib[sklearn]==0.2.0b1"`).
The example scripts under `examples/` that import `opfunu` (`sample_custom_evaluator.py`, `sample_initial_evaluation_callbacks.py`, `sample_saga_rbf_gb.py`, `sample_saga_rbf_ib.py`, `sample_saga_rbf_novelty_ensemble.py`, and `sample_saga_rbf_ps.py`) require `opfunu>=1.2.0`.
`opfunu` is a development-only dependency in `pyproject.toml`, and no extra, including `all`, installs it; install it separately in that environment.

## Verifying the installation
Once installation is complete, check the version with the following command.
```bash
python -c "import saealib; print(saealib.__version__)"
```

:::{seealso}
See [CONTRIBUTING.md](https://github.com/saealib/saealib/blob/main/CONTRIBUTING.md) for a development install from source.
:::
