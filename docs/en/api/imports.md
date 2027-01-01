---
primary_layer: cross
page_type: reference
---

# Canonical Imports

`saealib` is still pre-1.0, so public APIs may evolve before the first stable
release. Within that constraint, use the following public layers when choosing
an import path.

## 1. Root package

`import saealib as sl` exposes the common entry points, events, commands,
and shared data types. Components, their base classes, and controllers are
reached through their kind module, such as `sl.crossover.SBX`:


```python
import saealib as sl

result = sl.minimize(sl.benchmarks.sphere(n_var=2), max_fe=50, seed=0)
optimizer = sl.Optimizer(
    sl.benchmarks.zdt1(n_var=6),
    surrogate=sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian()),
    termination=sl.max_fe(100),
)
```

Benchmark functions are available through the `sl.benchmarks` subpackage
attribute without a separate import.

## 2. Domain namespaces

Each public domain namespace is also available as a subpackage of `saealib`.
Examples include:

```python
import saealib as sl

surrogate = sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
acquisition = sl.acquisition.MeanPrediction()
mutation = sl.mutation.Polynomial()
crossover = sl.crossover.SBX()
parent_selection = sl.parent_selection.Tournament()
controller = sl.controller.Threshold
evaluator = sl.evaluator.Async(sl.evaluator.Serial())
strategy = sl.strategy.IndividualBased(0.1)
```

The public namespaces are `saealib.acquisition`, `saealib.algorithm`,
`saealib.benchmarks`, `saealib.callback`, `saealib.comparator`,
`saealib.component`, `saealib.controller`, `saealib.core`, `saealib.crossover`,
`saealib.evaluator`, `saealib.execution`, `saealib.feedback`, `saealib.indicators`,
`saealib.initializer`, `saealib.mutation`, `saealib.evaluation_planner`,
`saealib.population`, `saealib.problem`, `saealib.repair`, `saealib.parent_selection`,
`saealib.space`, `saealib.strategy`, `saealib.surrogate`,
`saealib.termination`, `saealib.transition`, and `saealib.variables`.

Use the kind module for components and the root or execution namespace for
entry points, events, commands, and data types.

## 3. Framework and runtime extension APIs

Use `saealib.component` for the component base class, roles, parameters,
and `standalone`:

```python
from saealib.component import (
    Component,
    Role,
    RoleMethod,
    runtime_parameters,
    standalone,
)
```

Use `saealib.core` for shared framework types such as positions,
configuration values, component trees, observation states, problem views,
archive mixins, identity helpers, and space service protocols:

```python
from saealib.core import (
    OptimizationState,
    Position,
    ProblemView,
    RoleCallEvent,
)
```

Use `saealib.execution` for runtime handles and commit commands:

```python
from saealib.execution import (
    History,
    Islands,
    ReplaceComponent,
    Runtime,
    SetParameter,
)
```

Use `saealib.transition` for replacement-transition base types and helpers:

```python
from saealib.transition import (
    Chain,
    EvaluateRows,
    EvaluatedRows,
    StagedColumns,
    Transition,
    TransitionContext,
    chain,
)
```

`Runtime` is created by `Optimizer.create_runtime()`, not constructed directly.

## 4. Deep implementation paths

Paths below the public facades, such as `saealib.execution._step_execution`, are
implementation paths. Modules beginning with an underscore are private and
carry no compatibility guarantee; do not use them as the basis for application
imports or extension documentation.
