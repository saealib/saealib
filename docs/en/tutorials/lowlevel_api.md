---
primary_layer: layer2
page_type: guide
---

# Assembling an Optimizer with the Low-Level API

This page assumes you can express your objective function as a `Problem`.

:::{admonition} What you'll be able to do
:class: tip

By the end of this page, you'll be able to give an `Optimizer` the components the defaults don't cover, run it through a `Runtime`, and read the observation after every step.
:::

Move to the low-level API when a single run of the high-level API isn't enough.
If you only need to pick individual built-in components, start with [Swapping Built-in Components](component_swap.md); come here when you need per-step state or want to change components mid-run.
The import policy is collected in [Canonical Imports](../api/imports.md).

## Construct an Optimizer

`Optimizer` takes the problem and the components as constructor arguments.
Every component is optional.
Nothing runs when the `Optimizer` is built: `create_runtime()` copies it, fills in what is missing, and validates the configuration, and the run starts when you step the runtime.

```python
import numpy as np
from saealib import Optimizer, Problem, max_fe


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

optimizer = Optimizer(problem, termination=max_fe(100))
```

The constructor takes `strategy`, `initializer`, `termination`, and `comparator`.
It also takes `algorithm`, `surrogate`, and `acquisition`, which it places in the matching position of the strategy.
A strategy that already holds one of those children refuses the same argument, and so does a strategy that has no such position.

## Assemble a full configuration with a surrogate

`minimize` wires up each component with a default combination, but doesn't let you tune individual parameters.
Instantiating components individually and passing them to `Optimizer` removes this limitation.

`surrogate` takes a `sl.surrogate.Surrogate` or a `sl.surrogate.manager.SurrogateManager`.
A bare `sl.surrogate.Surrogate` is wrapped in a default manager for the problem; pass a `sl.surrogate.manager.Local` or `sl.surrogate.manager.Global` to choose how its training data is built.
The acquisition function is a separate argument; do not treat the two as the same constructor argument.

```python
import numpy as np

import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    max_fe,
)

DIM = 10

problem = Problem(
    objective,
    dim=DIM,
    n_obj=1,
    direction=np.array([-1.0]),  # -1: minimize
    lb=[-5.0] * DIM,
    ub=[5.0] * DIM,
)

algorithm = sl.algorithm.GA(
    crossover=sl.crossover.BLXAlpha(0.7, 0.4),
    mutation=sl.mutation.Uniform(prob_var=0.3),
    parent_selection=sl.parent_selection.Sequential(),
    survivor_selection=sl.survivor_selection.Truncation(),
)

surrogate_manager = sl.surrogate.manager.Local(
    sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian()),
    training_set=sl.surrogate.training_set.KNNObjective(n_neighbors=50),
)

optimizer = Optimizer(
    problem,
    initializer=sl.initializer.LHS(n_init_archive=5 * DIM, n_init_population=4 * DIM),
    algorithm=algorithm,
    surrogate=surrogate_manager,
    acquisition=sl.acquisition.MeanPrediction(),
    strategy=sl.strategy.IndividualBased(evaluation_ratio=0.1),
    termination=max_fe(500),
)

with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
    result = runtime.result()

x, f = result.best()
print("Best solution:", x)
print("Objective value:", f[0])
print("Evaluations:", result.fe)
```

The seed belongs to the run, not to the optimizer: pass it to `create_runtime(seed=...)`.
`sl.initializer.LHS` also has an optional `seed` of its own. A component's explicit `seed` replaces its derived stream, so it draws the same values under every run seed and branch key. For independent streams in each branch, leave out both this `seed` and the `common` argument of `branch()`/`solve()`, and use different keys.

## Combine termination conditions

`sl.termination.Termination` accepts multiple conditions.

The run ends as soon as any one of the listed conditions is met (logical OR).

```python
import saealib as sl
from saealib import (
    max_fe,
    max_gen,
)

termination = sl.termination.Termination(max_fe(500), max_gen(200))
```

You can also add a custom condition with a lambda.
The condition receives the observation the run published.

```python
import saealib as sl
termination = sl.termination.Termination(
    max_fe(500),
    lambda state: state.archive.get_array("f")[:, 0].min() < 1e-4,
)
```

## Run, step, or iterate

`create_runtime()` returns a `Runtime`.
Use it as a context manager so the run's resources are released.

| Call | What it does |
|---|---|
| `runtime.run()` | Runs to termination and returns the last observation. |
| `runtime.iterate()` | Yields the observation of every step that advances the run. |
| `runtime.step()` | Advances by one step and returns its status. |
| `runtime.result()` | Returns the current and final `Result` of the run. |

```{mermaid}
flowchart LR
    A["Configure the Optimizer"] --> B["create_runtime"]
    B --> C["Fill defaults, validate"]
    C --> D["Run a step"]
    D --> E{"Termination met?"}
    E -- No --> D
    E -- Yes --> F["Result"]
```

```python
optimizer = Optimizer(problem, termination=max_fe(100))
with optimizer.create_runtime(seed=0) as runtime:
    history = []
    for state in runtime.iterate():
        best_f = state.archive.get_array("f")[:, 0].min()
        history.append((state.gen, state.fe, float(best_f)))
    result = runtime.result()

print("Evaluations:", result.fe)
```

`state.archive` holds the evaluated solutions, and `state.fe` and `state.gen` give the evaluation count and the number of completed generations.
The observation is read-only: read a column with `get_array()` instead of indexing a row.

To change a component or a parameter mid-run, do not write to it directly.
Ask the runtime with `runtime.request(...)` using `SetParameter` or `ReplaceComponent`, or register a controller with `runtime.add_controller(...)`; the run applies the change at its next commit point.
For the root optimizer, `runtime.optimizer.pending.name = value` holds a change for the same commit point.
See [Runtime](../framework/runtime.md) for the commands and [sl.strategy.OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md) for swapping a strategy mid-run.
Saving and resuming a run is covered in [Checkpointing](checkpoint.md).

## Related concepts and reference

- [OptimizationState](../concepts/observation_and_state/optimization_state.md)
- [Runtime](../framework/runtime.md)
- [Optimizer reference](../api/optimizer.md)
- [Termination reference](../api/termination.md)
- {py:class}`saealib.surrogate.manager.Local`
- {py:class}`saealib.surrogate.RBF`
- {py:class}`sl.acquisition.MeanPrediction`
- {py:class}`saealib.initializer.LHS`
- {py:class}`saealib.strategy.IndividualBased`
- {py:class}`sl.termination.Termination` / {py:func}`saealib.max_fe` / {py:func}`saealib.max_gen`
