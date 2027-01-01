---
primary_layer: layer3
page_type: guide
---

# Integrating External Libraries

`saealib` provides adapters that thinly wrap external machine learning and evolutionary-computation libraries behind its own abstract base classes.

The adapter only translates `saealib`-side data representations such as `Problem`/`Population`/`ctx`; the learning algorithm or search operator itself uses the external library's implementation as-is.

Adapters for scikit-learn, XGBoost, LightGBM, and PyTorch surrogate models, and for the evolutionary-computation libraries pymoo and DEAP, are implemented.
The DEAP adapters are `sl.crossover.Deap`, `sl.mutation.Deap`, and `sl.algorithm.DeapGenerateUpdate`, and are included in the `deap` extra.
For users who want to remove the runtime dependency on an external evolutionary-computation library, {ref}`Porting operators to native saealib code <port-operators-to-native-saealib-code>` covers rewriting a pymoo- or DEAP-style operator as a native `sl.crossover.Crossover`/`sl.mutation.Mutation` subclass.

:::{admonition} What you'll be able to do
:class: tip

By the end of this page, you'll be able to install external-library dependencies and use models or operators through saealib adapters.
:::

Use the [High-level API](highlevel_api.md) when built-in models or operators are sufficient, and see [Custom components](custom_components.md) when you want to port an implementation.
This page covers installing extras and integrating Surrogate and pymoo adapters into a configuration.

## Install the adapter extras

Each adapter can only be used once the corresponding `extra` is installed.

```bash
pip install "saealib[sklearn]"
```

See [Installation](../getting_started/installation.md) for how to install and the full list of extras.

Importing an adapter without the corresponding `extra` installed raises `ImportError`.

## Use surrogate adapters

Each adapter implements `saealib`'s `sl.surrogate.Surrogate` base class, and can be passed to the `surrogate` argument just like the built-in `sl.surrogate.RBF`.

| Class | Required `extra` | Wrapped model |
|--------|--------|--------|
| `sl.surrogate.SklearnGPR` | `sklearn` | Gaussian Process Regressor |
| `sl.surrogate.SklearnRFR` | `sklearn` | Random Forest Regressor |
| `sl.surrogate.SklearnSVM` | `sklearn` | Support Vector Regression |
| `sl.surrogate.SklearnNN` | `sklearn` | Multi-layer Perceptron |
| `sl.surrogate.SklearnXGB` | `xgboost` | XGBoost regression |
| `sl.surrogate.SklearnLGBM` | `lightgbm` | LightGBM regression |
| `sl.surrogate.Torch` | `torch` | Any PyTorch `nn.Module` |

Keyword arguments to the constructor are passed straight through to the corresponding library's model.

```python
import numpy as np
import saealib as sl
from saealib import minimize


def expensive_func(x):
    return np.sum(x**2)


DIM = 10

result = minimize(
    expensive_func,
    dim=DIM,
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
    surrogate=sl.surrogate.SklearnGPR(),
    max_fe=300,
    seed=0,
)
```

When you pass a `sl.surrogate.Surrogate` instance to `minimize(..., surrogate=...)`, it is wrapped in a `sl.surrogate.manager.Local` internally.

See [sl.surrogate.Surrogate](../concepts/surrogate_modeling/surrogate.md) for adapters aimed at classification problems (e.g. feasibility classification) and the detailed arguments of each adapter.

## Use pymoo adapters

Each adapter wraps an already-constructed pymoo object and implements the corresponding `saealib` base class, so it can be passed anywhere that base class is expected.

| Class | Wraps |
|--------|--------|
| `sl.crossover.Pymoo` | A pymoo `sl.crossover.Crossover` (e.g. `SBX()`) |
| `sl.mutation.Pymoo` | A pymoo `sl.mutation.Mutation` (e.g. `PM()`) |
| `sl.algorithm.Pymoo` | A pymoo `sl.algorithm.Algorithm` (e.g. `NSGA2()`, `DE()`) |
| `PymooProblem` | A pymoo `Problem` (a benchmark, or existing research code) |

`sl.crossover.Pymoo`/`sl.mutation.Pymoo` drop straight into `sl.algorithm.GA`:

```python
import numpy as np
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
import saealib as sl
from saealib import minimize


def expensive_func(x):
    return np.sum(x**2)


DIM = 10

result = minimize(
    expensive_func,
    dim=DIM,
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
    algorithm=sl.algorithm.GA(
        crossover=sl.crossover.Pymoo(SBX(eta=15)),
        mutation=sl.mutation.Pymoo(PM(eta=20)),
        parent_selection=sl.parent_selection.Tournament(2),
        survivor_selection=sl.survivor_selection.Truncation(),
    ),
    surrogate="rbf",
    max_fe=300,
    seed=0,
)
```

`sl.algorithm.Pymoo` reuses a whole pymoo algorithm's own search and survival logic, and `PymooProblem` reuses an existing pymoo problem definition unchanged:

```python
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.problems import get_problem
from saealib import minimize, PymooProblem
import saealib as sl

problem = PymooProblem(get_problem("zdt1"))
result = minimize(
    problem,
    algorithm=sl.algorithm.Pymoo(NSGA2(pop_size=20)),
    strategy=sl.strategy.Direct(),
    max_fe=200,
    pop_size=20,
    seed=0,
)
```

`sl.algorithm.Pymoo` runs in engine mode: the wrapped pymoo algorithm owns its own population and internal survival state, and the working population is refreshed from it after every generation rather than being the source of truth.
A `seed` configured on the wrapped pymoo algorithm applies only when that engine is used directly outside saealib. Inside the adapter, the first setup of the private working copy receives one integer seed drawn from the component's position stream, and the wrapped engine itself is left unchanged.
See [sl.algorithm.Algorithm](../concepts/search_algorithms/algorithm.md) for what this means in practice (saving and resuming a run is not supported, `n_offspring` is ignored, and `sl.strategy.PreSelection`'s partial `tell()` needs an explicit opt-in).

## Use DEAP adapters

`sl.crossover.Deap` and `sl.mutation.Deap` use DEAP crossover and mutation functions as `sl.crossover.Crossover` and `sl.mutation.Mutation` components.
`sl.algorithm.DeapGenerateUpdate` uses a DEAP Strategy with `generate` and `update` methods, such as `deap.cma.Strategy`, as an algorithm.
`sl.algorithm.DeapGenerateUpdate` supports unconstrained single-objective problems only; `sl.crossover.Deap` and `sl.mutation.Deap` support fixed-length numeric sequences.
For `sl.algorithm.DeapGenerateUpdate`, both Python's `random` and NumPy's legacy global RNGs are seeded from the component's stream around each `generate` (including iteration) and `update` call and restored afterward, even if the strategy raises; this process-global patching is not safe for concurrent use in one process.
`sl.crossover.Deap` and `sl.mutation.Deap` seed and restore only Python's `random`, so an operator that draws from NumPy's global RNG does not follow the run seed.
These adapters require the `deap` extra.

## Related concepts and reference

- {py:class}`sl.surrogate.Surrogate`
- {py:class}`saealib.surrogate.SklearnGPR` / {py:class}`saealib.surrogate.SklearnRFR` / {py:class}`saealib.surrogate.SklearnSVM` / {py:class}`saealib.surrogate.SklearnNN`
- {py:class}`saealib.surrogate.SklearnXGB` / {py:class}`saealib.surrogate.SklearnLGBM`
- {py:class}`saealib.surrogate.Torch`
- {py:class}`saealib.crossover.Pymoo` / {py:class}`saealib.mutation.Pymoo`
- {py:class}`saealib.algorithm.Pymoo`
- {py:class}`saealib.PymooProblem`
- {py:class}`saealib.crossover.Deap` / {py:class}`saealib.mutation.Deap`
- {py:class}`saealib.algorithm.DeapGenerateUpdate`
- {py:func}`saealib.minimize`
