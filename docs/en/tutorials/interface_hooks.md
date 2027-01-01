---
primary_layer: cross
related_layers: []
page_type: guide
---

# Choose a Hook, Controller, or Callback

The prerequisite is wanting to add observation, post-processing, or configuration changes to an existing execution path.
:::{admonition} What you'll be able to do
:class: tip

By the end of this page, you'll be able to distinguish Hooks that change data, Controllers that change configuration at commit points, and Callbacks that observe events.
:::

See the [optimization components](../concepts/index.md) index; for a custom role, continue to [Custom components](custom_components.md).

## Compare the boundaries

| Mechanism | Purpose | Execution point | Can change state? | Suitable uses |
|---|---|---|---|---|
| `with_post` | Post-process an existing Operator's output | After Crossover or Mutation | Can change candidates through its return value | Repair, rounding, and bounding |
| `with_post_fit` | Process after a Surrogate fit | After `fit()` | Can update the model or external state in the Hook | Fit records and model post-processing |
| `sl.controller.Controller` / `runtime.request` | Change a parameter or component from an observation | At the next commit point | Applies validated `SetParameter` / `ReplaceComponent` commands | Switching components or parameters mid-run |
| `Transition` | Add work to a replacement | At a replacement commit point | Can stage collection columns and request true evaluations | Column alignment and replacement-time evaluation |
| `CallbackManager` | Observe events | When a registered Event fires | `event.ctx` is read-only; do not use it to replace run input | Logging, history, and condition checks |

## Change data with a Hook

To change an Operator's candidate array, use `with_post()` rather than `CallbackManager`.
`with_post()` returns a copy with the Hook added without modifying the original instance.

```python
import numpy as np
import saealib as sl


def snap_to_grid(offspring, parents, rng, ctx):
    return np.round(offspring * 10.0) / 10.0


mutation = sl.mutation.Uniform(prob_var=0.3).with_post(snap_to_grid)
```

For post-processing after a Surrogate fit, pass `fn(train_x, train_y, progress) -> None` to `with_post_fit()`.
See the [Surrogate concept](../concepts/surrogate_modeling/surrogate.md) for the contract used by this Hook.

The selections take a trailing, keyword-only, required `comparator` they borrow, and an `rng` that defaults to the generator the run bound to them.
The acquisition functions take an `rng` that defaults to the generator the run bound to them, and read the counters of the decision being made through `self.progress`.
The feedback builders borrow the population and comparator of the run as keyword-only, required arguments.
The context-dependent component arguments — `sl.evaluation_planner.EvaluationPlanner.plan`, `sl.surrogate.training_set.TrainingSet.build`, and `sl.surrogate.manager.SurrogateManager.fit`/`predict` — have their own named keyword arguments; check the base-class signature before overriding.
See [Extension guidelines](../concepts/extension_guidelines.md) for the rule and how custom implementations declare it.

## Change configuration at a commit point

Use a `sl.controller.Controller` or `runtime.request()` to change a parameter or component.
The change is queued and applied at the next commit point; direct writes to a bound component's attributes are refused.

```python
import numpy as np
import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    ReplaceComponent,
    max_fe,
)

problem = Problem(
    lambda x: np.sum(x**2),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
optimizer = Optimizer(
    problem,
    initializer=sl.initializer.LHS(10, 5),
    termination=max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.add_controller(
        sl.controller.FixedSchedule({1: [ReplaceComponent("strategy.algorithm", sl.algorithm.PSO())]})
    )
    runtime.run()
    result = runtime.result()
print(result.fe)
```

Controllers return `SetParameter(position, name, value)` or `ReplaceComponent(position, component, transition=None)` commands.
Use `Optimizer.describe()` to see component positions.
Replacement-time column changes and true-evaluation requests belong in a `Transition`; see [Runtime](../framework/runtime.md) and [Extension guidelines](../concepts/extension_guidelines.md).

## Observe with a Callback

`runtime.callbacks.register()` registers a function that receives an Event type and `event`.
The `event.ctx` read by the handler is the public read boundary for generation and evaluation counts.

```python
import numpy as np
import saealib as sl
from saealib import (
    GenerationEndEvent,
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
optimizer = Optimizer(
    problem,
    initializer=sl.initializer.LHS(10, 5),
    termination=max_fe(20),
)

history = []


def record(event):
    history.append((event.ctx.gen, event.ctx.fe))


with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(GenerationEndEvent, record)
    runtime.run()
print(len(history) > 0)
```

Replacing candidate arrays or rewriting state is outside a Callback's responsibility.
Use Callbacks for event observation, logging, and recording history.

Use [Custom components](custom_components.md) when you need to implement a component role, and see [Framework extensions](../framework/extensions.md) when adding a controller or transition.

## Related concepts and reference

- [Callback concept](../concepts/observation_and_state/callbacks.md)
- [Extension guidelines](../concepts/extension_guidelines.md)
- [Runtime](../framework/runtime.md)
- [Callback reference](../api/callbacks.md)
