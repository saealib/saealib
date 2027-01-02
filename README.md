<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/saealib/saealib/main/docs/_static/logo-dark.svg">
  <img alt="saealib" src="https://raw.githubusercontent.com/saealib/saealib/main/docs/_static/logo-light.svg" height="60">
</picture>

![Status: Beta](https://img.shields.io/badge/Status-Beta-orange)
![ci-tests](https://img.shields.io/github/actions/workflow/status/saealib/saealib/test.yml?branch=main&label=tests)
[![codecov](https://codecov.io/gh/saealib/saealib/branch/main/graph/badge.svg)](https://codecov.io/gh/saealib/saealib)
![pypi-saealib-v](https://img.shields.io/pypi/v/saealib)
![pypi-python-v](https://img.shields.io/pypi/pyversions/saealib)
[![Apache-2.0](https://custom-icon-badges.herokuapp.com/badge/license-Apache%202.0-8BB80A.svg?logo=law&logoColor=white)](https://github.com/saealib/saealib/blob/main/LICENSE)
[![Downloads](https://static.pepy.tech/badge/saealib)](https://pepy.tech/project/saealib)

[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
![ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)
![ty](https://custom-icon-badges.demolab.com/badge/ty-261230.svg?logo=ty-astral-logo)
[![NumPy](https://custom-icon-badges.herokuapp.com/badge/NumPy-9C8AF9.svg?logo=NumPy&logoColor=white)](https://numpy.org/)

</div>

**Status: Active Development (Beta)**
> **Warning**: This project is under active development. APIs are subject to change without notice. Operation is not guaranteed in production environments.

A comprehensive library for **Surrogate-Assisted Evolutionary Algorithms (SAEAs)** in Python.  
Designed for expensive optimization problems where function evaluations are costly, `saealib` provides a modular framework to combine evolutionary algorithms, surrogate models, and model management strategies.

## Table of Contents

- [Why saealib](#why-saealib)
- [Documents](#documents)
- [Key Features](#key-features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Contributing](#contributing)
- [License](#license)

## Why saealib

`saealib` is designed around composable components for surrogate-assisted evolutionary optimization.
Surrogates, acquisition functions, model-management strategies, evaluation strategies, and operators can be replaced
independently, making it suitable for researchers and practitioners who want to experiment with SAEA
structure rather than treat an algorithm as monolithic.

General-purpose libraries such as [pymoo](https://github.com/anyoptimization/pymoo) provide broad evolutionary
optimization coverage. `saealib` complements them by focusing on modular surrogate-assisted optimization and
the surrogate/strategy layer.

## Documents
See the [official documentation](https://saealib.github.io/saealib/dev/) for the architecture,
component reference, tutorials, and API.

## Key Features

- **Composable SAEA architecture**: major optimization components — Algorithm, Surrogate, SurrogateManager, AcquisitionFunction, OptimizationStrategy, EvaluationPlanner, Evaluator, and more — are independently replaceable and are configured through `Optimizer` constructor arguments and runtime commit-point commands.

- **First-class evaluation decisions**: separate candidate generation, surrogate scoring, and true-evaluation planning. New surrogate-assisted strategies or batch-selection ideas can often be implemented by replacing a single component without rewriting the optimization loop.

- **Validated composition**: execution preparation checks structural compatibility — including required services, strategy children, directions, planner and evaluator setup — before optimization begins, with structured `Diagnostic` findings and a concise `Optimizer.validate()` error list.

- **Surrogate and model-management toolkit**: built-in RBF plus adapters for scikit-learn, XGBoost, LightGBM, and PyTorch, with regression, feasibility-classification, and pairwise-comparison workflows.

- **Evolutionary and multi-objective optimization**: GA and PSO with configurable operators, mixed-variable support, Pareto/epsilon-dominance ranking, NSGA-II/III and R-NSGA-II comparators, hypervolume indicators, and decomposition methods for MOEA/D-style setups.

- **Constraint handling**: equality and inequality constraints, epsilon-constraint tolerance scheduling, feasibility surrogates, and gradient-based repair.

- **Interoperability**: reuse implementations from other optimization ecosystems through adapters for pymoo and DEAP, from individual crossover/mutation operators to complete algorithms and problems.

- **Experimentation and observability**: typed callbacks, controllers for commit-point configuration changes, execution history, result visualization, asynchronous evaluation, and experiment tooling for multi-trial sweeps and parallel execution.

## Installation

### Requirements
- Python 3.11–3.15

### Beta release

The current beta is `0.2.0b1` and is published as a pre-release. In a fresh environment, pin this beta first; an exact version installs without `--pre`:

```bash
pip install "saealib==0.2.0b1"
# or with uv
uv add "saealib==0.2.0b1"
```

`pip install --pre saealib` installs the latest pre-release when the version is not pinned, but `--pre` also allows pre-releases of dependencies: at the time of writing it selected `scipy 2.0.0rc1` instead of the stable `scipy 1.18.1`.

If 0.1.0 is already installed, upgrade it; an unpinned `pip install --pre saealib` can leave
0.1.0 in place because it already satisfies the requirement:

```bash
pip install --upgrade "saealib==0.2.0b1"
# or follow the latest eligible pre-release (this also allows dependency pre-releases)
pip install --upgrade --pre saealib
```

`saealib` is still pre-1.0. Public names and APIs may change across beta releases. The
Fidelity planners (`sl.evaluation_planner.Fidelity` and `sl.evaluation_planner.FidelityPromotion`)
are refused before a run, and saving or resuming a run is not supported; `saealib --help`
lists only `run`, while the direct `saealib resume --run ...` command is still accepted
and refused with the same message. `max_fe` is a soft
limit that a started step can exceed, while `Problem.hard_max_fe` is a strict limit that is
never exceeded. See the [migration guide](https://saealib.github.io/saealib/dev/migration.html) for changes from 0.1.0.

On a fresh install, `pip install saealib` without `--pre` installs the latest stable release
(0.1.0), not this beta.

### Optional extras

| Extra | Adds |
|---|---|
| `sklearn` | scikit-learn-based surrogates |
| `xgboost` | XGBoost surrogate |
| `lightgbm` | LightGBM surrogate |
| `torch` | PyTorch-based components |
| `parallel` | joblib-based parallel evaluation |
| `pymoo` | pymoo adapters for crossover, mutation, algorithm, and problem |
| `deap` | DEAP adapters for crossover, mutation, and generate/update algorithms |
| `viz` | Matplotlib-based result and history plots |
| `tqdm` | tqdm progress bars for experiment sweeps |
| `rich` | Rich progress bars for experiment sweeps |
| `hdf5` | HDF5 trial-result storage and loading via h5py |
| `all` | All optional dependencies listed above |

On Python 3.15, the `hdf5` extra omits `h5py` because no h5py wheel for Python 3.15 is available yet.

```bash
pip install "saealib[sklearn,parallel]==0.2.0b1"
# or install everything
pip install "saealib[all]==0.2.0b1"
```

Some examples need optional packages. The algorithm examples that use
`sl.surrogate.SklearnGPR` (EGO, GP-UCB, and MaxUnc) require the `sklearn` extra
(`pip install "saealib[sklearn]==0.2.0b1"`). The example scripts under `examples/` that import
`opfunu` (`sample_custom_evaluator.py`, `sample_initial_evaluation_callbacks.py`,
`sample_saga_rbf_gb.py`, `sample_saga_rbf_ib.py`, `sample_saga_rbf_novelty_ensemble.py`,
and `sample_saga_rbf_ps.py`) require `opfunu>=1.2.0`. `opfunu` is a development-only
dependency in `pyproject.toml`, and no extra, including `all`, installs it; install it
separately in that environment.

### Install from source

For contributing or a development setup, see [CONTRIBUTING.md](https://github.com/saealib/saealib/blob/main/CONTRIBUTING.md).

## Quick Start

`minimize()` / `maximize()` run a surrogate-assisted optimization end-to-end with sensible defaults
(GA algorithm, RBF surrogate, individual-based strategy):

```python
import numpy as np
from saealib import minimize


def sphere(x):
    return np.sum(x**2)


result = minimize(
    sphere,
    dim=5,
    lb=[-5.0] * 5,
    ub=[5.0] * 5,
    max_fe=500,
    seed=0,
)

print(result.x, result.f)
```

Every default is overridable — pass `algorithm='PSO'`, `surrogate='rbf'`, `strategy='gb'`/`'ps'`, or
your own component instances (`Algorithm`, `Surrogate`/`SurrogateManager`, `OptimizationStrategy`).

For per-step inspection, custom components, or research-style control loops, build an `Optimizer`
directly and drive `optimizer.create_runtime(seed=...)` with `runtime.iterate()` or `runtime.run()`.
See [the documentation](https://saealib.github.io/saealib/dev/) for the low-level API and full component
reference.

## Contributing

Contributions are welcome! Please refer to [CONTRIBUTING.md](https://github.com/saealib/saealib/blob/main/CONTRIBUTING.md) for guidelines on how to contribute to this project.

## License

[Apache License 2.0](https://github.com/saealib/saealib/blob/main/LICENSE)
