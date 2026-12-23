---
primary_layer: layer4
related_layers: [layer3]
page_type: concept
---

# Runtime

`Optimizer.create_runtime()` prepares a run and returns a `Runtime`.
The runtime advances the optimization one step at a time and exposes the published observation, callbacks, and result.

## Runtime's role

`Runtime` owns the executing copy of the optimizer, the evaluation ledger, the published `OptimizationState`, and the callback manager.
It drives a component tree: the root optimizer holds a strategy, initializer, termination, comparator and child components; the runtime calls the role methods, evaluates proposals through the selected evaluator, and publishes an observation at every boundary.

A `Runtime` does not evaluate anything until `step()`, `iterate()`, or `run()` asks it to advance.
Use it as a context manager so resources and bindings are closed:

```python
import numpy as np
from saealib import GenerationEndEvent, LHSInitializer, Optimizer, Problem, max_fe

problem = Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = Optimizer(
    problem,
    initializer=LHSInitializer(8, 4),
    termination=max_fe(20),
)
seen = []
with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(GenerationEndEvent, lambda event: seen.append(event.ctx.gen))
    runtime.run()
    result = runtime.result()
print(result.fe, len(seen) > 0)
```

## Step, iterate, run, and result

| Call | What it does |
|---|---|
| `runtime.step()` | Advances one step and returns a `StepStatus`: `ADVANCED`, `WAITING`, or `FINISHED`. |
| `runtime.iterate()` | Yields the `OptimizationState` observation of every advancing publication until the run ends. |
| `runtime.run()` | Drives the run to its end and returns its last observation. |
| `runtime.result()` | Returns the current `Result` of the outermost optimization or another long-lived optimization given by argument. |
| `runtime.close()` | Releases the run's resources and bindings. The context manager calls it. |

`runtime.optimizer` is the run's prepared copy of the optimizer. `runtime.callbacks` is the run's `CallbackManager`. `runtime.histories` returns the recorded histories of the run.

## Construction time and use time

`Optimizer.create_runtime(seed=..., evaluator=..., history_channels=..., on_rejection=...)` copies the optimizer, fills omitted components from the bundled composition and strategy defaults, binds `rng` and `problem`, and validates the configuration.
The original optimizer is not modified by the run.

To reproduce a run, pass the same `seed` to `create_runtime` (or to `minimize`/`maximize`) in the same environment with the same component configuration. Components must take random numbers only from the generators the run gives them and otherwise be deterministic. The objective function must be deterministic, evaluation must be serial, and the termination condition must not depend on time.
With asynchronous evaluation, the condition that replaces serial evaluation is that the same results are applied in the same order and in the same groups; the seed does not fix this, and the runtime does not record or replay it.

A component's own explicit `seed` replaces its derived stream, so the component draws the same values under every run seed and branch key.
Copies that one optimization makes in one step with `branch()` or `solve()` and the same `common` value also draw the same random numbers, whatever their template and key.
For independent streams in each branch, leave out both the component `seed` and `common`, and give the branches different keys.

`Optimizer.validate()` returns formatted ERROR findings for a prepared copy; `Optimizer.diagnose()` returns every diagnostic severity; `Optimizer.describe()` lists the prepared component tree with positions, classes, and parents.

## Changing configuration at runtime

Changes made while a run is active are applied at the next commit point, after the current step completes and before the next proposal:

- `runtime.request(SetParameter(position, name, value))` queues a parameter write.
- `runtime.request(ReplaceComponent(position, component, transition=None))` queues a structural replacement. A `Transition` can stage population, archive, or Pareto-archive column changes and request true evaluation of population rows with `EvaluateRequest`.
- `runtime.add_controller(controller)` registers a `Controller` whose `decide(state)` returns `SetParameter` and `ReplaceComponent` commands once per committed step. Built-in controllers include `FixedSchedule`, `ThresholdController`, `SmoothedController`, `StagnationController`, and `EpsilonSchedule`.
- `component.pending.name = value` and `del component.pending.name` hold or cancel a change on a bound component. For the root, use `runtime.optimizer.pending.name`. For a descendant, use a positioned command so the target path is explicit.

`on_rejection` chooses what happens when a change is refused at the commit point. A `ValidationError` raised while parameter values are applied, and any rejection before an evaluation is issued, restores the attributes and slots its setters and handlers changed, including all parameter writes the commit point applied, and closes its transition generators. With `"continue"` the runtime warns and runs the next trial with the published configuration; with `"stop"` it raises `ReplacementRejectedError` and the run stays usable. Any other exception or interrupt raised while values are applied, or any failure after an evaluation is issued, is not undone and stops the run. An in-place change inside a container or state outside the run is not restored.

A parameter write that no contract declares changes the component's value without republishing the binding version when the component's role reads it directly; a structural replacement publishes a new binding version and fires `ConfigurationCommittedEvent` when the configuration changes.
A replacement that lacks required population columns can be rejected; use a transition that stages the columns, or add them with `Population.add_columns()`.
An explicit assignment to a component attribute from outside its role method is refused while the component is bound; use `pending` or a command instead.

## Callbacks and observation

`runtime.callbacks.register(EventType, handler)` receives lifecycle events such as `RunStartEvent`, `RunEndEvent`, `GenerationStartEvent`, `GenerationEndEvent`, `PostEvaluationEvent`, `PostEvaluationRequestEvent`, and `ConfigurationCommittedEvent`.
Handlers receive an event with `event.ctx`, a read-only observation protocol exposing `archive`, `comparator`, `n_obj`, `gen`, `fe`, `problem`, and `population`.
Observation fields such as `state.population`, `state.archive`, and `state.pareto_archive` are read-only views; read arrays with `get_array()`.
After a publication, a handler exception or `KeyboardInterrupt` is re-raised after the remaining handlers and events of that publication, keeping the published state and the run usable; later failures are attached to it after delivery or reported with a warning when notes cannot be attached. A deferred SIGINT from publication through delivery joins failures in arrival order and a second SIGINT stops immediately; a handler that closes stops the remaining handlers and events, and events sent before publication and role-method errors keep fail-fast behavior. See [CallbackManager](../concepts/observation_and_state/callbacks.md) for details.

## Related pages

See [OptimizationState](../concepts/observation_and_state/optimization_state.md) for observation fields, [OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md) for strategy proposals, and [Framework extensions](extensions.md) for extension procedures.
See the [API reference](../api/index.md) for public import paths.

## References

- {py:class}`saealib.Runtime`
- {py:class}`saealib.Optimizer`
- {py:class}`saealib.SetParameter`
- {py:class}`saealib.ReplaceComponent`
- {py:class}`saealib.Controller`
- {py:class}`saealib.Transition`
