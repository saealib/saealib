---
primary_layer: layer2
related_layers: []
page_type: guide
---

# Choose and swap built-in components

The prerequisite is using the high-level API or an `Optimizer` execution path.
:::{admonition} What you'll be able to do
:class: tip

By the end of this page, you'll be able to choose the built-in component for the responsibility you want to change and pass it to the appropriate swap point.
:::

See the [optimization components](../concepts/index.md) index; if you need a custom component, see [Custom components](custom_components.md).

The [Canonical Imports](../api/imports.md) page summarizes import choices.

## Choose by responsibility

Components are swap points for choosing another implementation of the same operation.
`sl.acquisition.AcquisitionFunction` and `sl.surrogate.manager.SurrogateManager` are independent swap points; neither contains the other.

| What to change | Component to swap | Where to look |
|---|---|---|
| Search method that generates candidates | `sl.algorithm.Algorithm` | [Algorithm concept](../concepts/search_algorithms/algorithm.md), [Algorithm reference](../api/algorithms.md) |
| Crossover, mutation, and selection | Operator | [Crossover concept](../concepts/search_algorithms/crossover.md), [Mutation concept](../concepts/search_algorithms/mutation.md), [Operator reference](../api/operators.md) |
| Prediction model | `sl.surrogate.Surrogate` | [Surrogate concept](../concepts/surrogate_modeling/surrogate.md), [Surrogate reference](../api/surrogate.md) |
| Training data and prediction process | `sl.surrogate.manager.SurrogateManager` | [SurrogateManager concept](../concepts/surrogate_modeling/surrogate_manager.md), [Reference](../api/surrogate.md) |
| Rule that converts predictions into candidate scores | `sl.acquisition.AcquisitionFunction` | [AcquisitionFunction concept](../concepts/surrogate_modeling/acquisition_functions.md), [Reference](../api/acquisition.md) |
| Fraction or order of surrogate candidates sent for true evaluation | `sl.strategy.OptimizationStrategy` | [Strategy concept](../concepts/execution_and_evaluation/strategies.md), [Reference](../api/strategies.md) |
| Initial candidates of step 0 | `sl.initializer.Initializer` | [Initializer concept](../concepts/execution_and_evaluation/initialization.md), [Reference](../api/initialization.md) |
| Solution ranking | `sl.comparator.Comparator` | [Comparator concept](../concepts/problem_and_ranking/comparators.md), [Reference](../api/comparators.md) |
| Evaluation backend | `sl.evaluator.Evaluator` | [Evaluator concept](../concepts/execution_and_evaluation/evaluation.md), [Reference](../api/evaluation.md) |

## Swap through the high-level API

The high-level API accepts strings or instances for `algorithm`, `surrogate`, and `strategy`.
The available strings are `"GA"` and `"PSO"` for algorithms, `"rbf"` for Surrogate, and `"ib"`, `"gb"`, and `"ps"` for Strategy.

```python
import numpy as np
from saealib import minimize


def objective(x):
    return np.sum(x**2)


result = minimize(
    objective,
    dim=3,
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
    algorithm="PSO",
    strategy="ib",
    max_fe=100,
    seed=0,
    verbose=False,
)
```

A standalone Surrogate instance is wrapped in the default surrogate manager internally.
Use `Optimizer` when configuring a Manager or AcquisitionFunction separately.

## Configure independent swap points with Optimizer

`Optimizer` takes components as constructor arguments.
For example, `surrogate=` and `acquisition=` are separate arguments; `surrogate` accepts a `sl.surrogate.Surrogate` or a `sl.surrogate.manager.SurrogateManager`.

```python
import numpy as np
import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    max_fe,
)


def objective(x):
    return np.sum(x**2)


problem = Problem(
    objective,
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
manager = sl.surrogate.manager.Global(sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian()))

optimizer = Optimizer(
    problem,
    surrogate=manager,
    acquisition=sl.acquisition.MeanPrediction(),
    termination=max_fe(20),
)
```

Omitted components are filled from the bundled composition and strategy defaults when `create_runtime()` prepares a copy.
`optimizer.validate()` returns formatted ERROR findings for the prepared configuration, `optimizer.diagnose()` returns every diagnostic severity, and `optimizer.describe()` lists the prepared component tree with positions.
Continue to [Implement custom components](custom_components.md) only when built-in components cannot meet the responsibility.

## Related concepts and reference

- [Optimization components overview](../concepts/index.md)
- [Optimizer reference](../api/optimizer.md)
- [Runtime](../framework/runtime.md)
- [Registry reference](../api/registry.md)
