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
mutation = sl.mutation.Polynomial(eta=20)
crossover = sl.crossover.SBX(prob=0.9, eta=15)
decomposition = sl.decomposition.Tchebycheff()
parent_selection = sl.parent_selection.Tournament(tournament_size=2)
controller = sl.controller.Threshold
evaluator = sl.evaluator.Async(sl.evaluator.Serial())
strategy = sl.strategy.IndividualBased(0.1)
```

The public namespaces are `saealib.acquisition`, `saealib.algorithm`,
`saealib.benchmarks`, `saealib.callback`, `saealib.comparator`,
`saealib.component`, `saealib.controller`, `saealib.core`, `saealib.crossover`,
`saealib.decomposition`, `saealib.evaluator`, `saealib.execution`, `saealib.feedback`, `saealib.indicators`,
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
import saealib as sl

component = sl.component.Component
role = sl.component.Role
role_method = sl.component.RoleMethod
runtime_parameters = sl.component.runtime_parameters
standalone = sl.component.standalone
```

Use `saealib.core` for shared framework types such as positions,
configuration values, component trees, observation states, problem views,
archive mixins, identity helpers, and space service protocols:

```python
import saealib as sl

state = sl.core.OptimizationState
position = sl.core.Position
view = sl.core.ProblemView
call_event = sl.core.RoleCallEvent
```

Use `saealib.execution` for runtime handles and commit commands:

```python
import saealib as sl

history = sl.execution.History
islands = sl.execution.Islands
runtime = sl.execution.Runtime
replace = sl.execution.ReplaceComponent
set_parameter = sl.execution.SetParameter
```

Use `saealib.transition` for replacement-transition base types and helpers:

```python
import saealib as sl

transition = sl.transition.Transition
context = sl.transition.TransitionContext
chain = sl.transition.chain
evaluate_rows = sl.transition.EvaluateRows
evaluated_rows = sl.transition.EvaluatedRows
staged_columns = sl.transition.StagedColumns
```

`Runtime` is created by `Optimizer.create_runtime()`, not constructed directly.
See the [Migration guide](../migration.md) for earlier names and settings.

## 4. Deep implementation paths

Paths below the public facades, such as `saealib.execution._step_execution`, are
implementation paths. Modules beginning with an underscore are private and
carry no compatibility guarantee; do not use them as the basis for application
imports or extension documentation. Python's own displays, such as a class
`repr`, an object's default `repr`, and tracebacks, may show the implementation
module of a public class.
