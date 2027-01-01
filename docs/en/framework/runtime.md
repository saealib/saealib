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
import saealib as sl
from saealib import (
    GenerationEndEvent,
    Optimizer,
    Problem,
    max_fe,
)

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
    initializer=sl.initializer.LHS(8, 4),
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
| `runtime.close()` | Releases the run's resources and bindings. The context manager calls it. An evaluator passed to `create_runtime(evaluator=...)` stays open; close an `sl.evaluator.Async` with its own `close()` when no run needs it any more. |

An evaluation failure with `on_failure="raise"` raises from `step()` or `run()`. Calling `step()` or `run()` again continues from the last published observation: rows that had already been computed keep their candidate IDs and values, while the failing row and rows not yet evaluated are retried and charged again. Until a later call succeeds, `runtime.result()` and the observation still describe the last publication.

`runtime.optimizer` is the run's prepared copy of the optimizer. `runtime.callbacks` is the run's `CallbackManager`. `runtime.histories` returns the recorded histories of the run.

## Construction time and use time

`Optimizer.create_runtime(seed=..., evaluator=..., history_channels=..., on_rejection=...)` copies the optimizer, fills omitted components from the bundled composition and strategy defaults, binds `rng` and `problem`, and validates the configuration.
The original optimizer is not modified by the run.

`create_runtime()` raises `ConfigurationError` before any evaluation when the configuration has an ERROR that `validate()` reports, such as a missing component or a component whose role does not fit its place. The error lists the problems of the parts together in `diagnostics`; those a component reports from its own `check_problem()` hook come after the parts are sound. A WARNING does not refuse the run. An optimization started with `solve()` or `branch()` gets the same checks.

To reproduce a run, pass the same `seed` to `create_runtime` (or to `minimize`/`maximize`) in the same environment with the same component configuration. Components must take random numbers only from the generators the run gives them and otherwise be deterministic. The objective function must be deterministic, evaluation must be serial, and the termination condition must not depend on time.
With asynchronous evaluation, the condition that replaces serial evaluation is that the same results are applied in the same order and in the same groups; the seed does not fix this, and the runtime does not record or replay it.

A component's own explicit `seed` replaces its derived stream, so the component draws the same values under every run seed and branch key.
Copies that one optimization makes in one step with `branch()` or `solve()` and the same `common` value also draw the same random numbers, whatever their template and key.
For independent streams in each branch, leave out both the component `seed` and `common`, and give the branches different keys.

`Optimizer.validate()` returns formatted ERROR findings for a prepared copy; `Optimizer.diagnose()` returns every diagnostic severity; `Optimizer.describe()` lists the prepared component tree with positions, classes, and parents.

## Changing configuration at runtime

Changes made while a run is active are applied at the next commit point, after the current step completes and before the next proposal:

- `runtime.request(SetParameter(position, name, value))` queues a parameter write.
- `runtime.request(ReplaceComponent(position, component, transition=None))` queues a structural replacement. A `Transition` can stage population, archive, or Pareto-archive column changes and request true evaluation of population rows with `EvaluateRows`.
- `runtime.add_controller(controller)` registers a `sl.controller.Controller` whose `decide(state)` returns `SetParameter` and `ReplaceComponent` commands once per committed step. Built-in controllers include `sl.controller.FixedSchedule`, `sl.controller.Threshold`, `sl.controller.Smoothed`, `sl.controller.Stagnation`, `sl.controller.EpsilonSchedule`, and `sl.controller.ParameterSchedule`.
- `component.pending.name = value` and `del component.pending.name` hold or cancel a change on a bound component. For the root, use `runtime.optimizer.pending.name`. For a descendant, use a positioned command so the target path is explicit.

A change gets the checks of `create_runtime()`. When the commit point also writes parameter values, checks that can depend on them, such as `check_problem()`, run once with the new values. If a replacement removes the component that declared a scheduled parameter, the replacement still applies and only writes to that orphaned parameter are skipped with a `RuntimeWarning`; other invalid writes are still refused.

The slots of `Optimizer`, the bundled strategies, `sl.algorithm.GA`, `sl.algorithm.GenomeGA`, and the surrogate managers that take one component refuse a list or dictionary of components, and `sl.surrogate.manager.Composite.managers` refuses anything but a dictionary. An attribute whose role no class declares keeps the role of the component it holds: `None`, an empty container, and a component of another role are refused there. A strategy you write can hold several components in one slot, for example a list of algorithms under `algorithm`; each of them needs the role of the slot.
A class that inherits from `Component` directly has no role and is refused at a place with a role. Inherit from the base class of the role instead, for example `sl.mutation.Mutation` for a mutation operator.

After the run has finished, `request()` and a write through `pending` raise `ConfigurationError` with the code `runtime_finished`, also in a `RunEndEvent` handler. The initializer gives its candidates in step 0 only, so a change of it or of its parameters, such as `n_init_archive`, is refused after that step.

### Controller random numbers

A controller that inherits `sl.controller.Controller` reads `self.rng` inside `decide()` and while the commands it returns are iterated.
The run derives each controller's generator from its seed and the controller's position in the registration order, and keeps it for the run; nothing is stored on the controller.
Controller streams are separate from component streams, so adding a controller does not change component random numbers or evaluated points.
The stream belongs to the run's call of `decide()`, not to the controller object, so a controller that calls the `decide()` of another controller shares its stream with it.

Reading `self.rng` outside a run's call of `decide()` and its returned commands raises `ConfigurationError` with the code `component_unbound`.
A thread started inside `decide()` has no `self.rng`.
Assigning `self.rng` or defining `rng` on a controller class or a mixin it inherits raises `ConfigurationError` with the code `reserved_attribute`.
A controller that does not inherit `sl.controller.Controller` is still registered and called without `self.rng`.

```python
import numpy as np
import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    SetParameter,
    max_gen,
)


class RandomRelaxation(sl.controller.Controller):
    def decide(self, state):
        return (
            SetParameter(
                "comparator.constraint_rule",
                "eps_cv",
                float(self.rng.uniform(0.0, 0.1)),
            ),
        )


problem = Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-1.0, -1.0],
    ub=[1.0, 1.0],
)
optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    initializer=sl.initializer.LHS(4, 2),
    termination=max_gen(2),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.add_controller(RandomRelaxation())
    runtime.run()
print(float(runtime.optimizer.comparator.constraint_rule.eps_cv))
```

### Order of the changes of one commit point

- Two `ReplaceComponent` requests for one position, or two `SetParameter` requests for one parameter: the last one counts.
- Replacements are placed in the order of the requests. A child requested before its parent is lost with the parent it was placed in; a child requested after its parent enters the new parent.
- Declared runtime parameters are written after every replacement, so they reach the new component whichever request came first.
- A parameter that is not declared is changed by rebuilding the component. The rebuild counts as a replacement: a later `ReplaceComponent` for the position wins, and `request()` refuses the parameter when a replacement of the position, or of a place inside it, is already queued. Request such a parameter first.

### Components handed to a run

The run places a copy of the component in a request, as `create_runtime()` does with the optimizer. The component you pass keeps no state of the run and can be used in several runs. Read the placed copy from `runtime.optimizer`.

Within one run the same object stands for the same copy. Requesting it again while it is in place changes nothing, and requesting it after another component brings back the copy with the state it had. This holds for every component inside the one you pass, so a child can be requested by itself later and keeps its state and random numbers. A request is refused when a component in it was edited after the run copied it, that is, when its constructor arguments or its children differ from the ones at that time. To change a value, request `SetParameter` for the placed copy, or pass a new component. Undoing the edit makes the component usable again. A component whose first request was refused has no copy yet, so you can correct it and request it again. An edit inside an object that is neither a component nor a number, string, array, list, tuple, or dictionary is not noticed, also when a list or an array holds that object. Neither is an argument that a class keeps under an attribute other than `name` or `_name`. A component whose class does not record its constructor arguments keeps the first copy; pass a new component in these cases.
A component is refused when `copy.deepcopy` fails for it, or when its `__deepcopy__` returns something other than a component or a copy that shares a component with the original.
A component taken from the optimizer that created the run is a new component to the run: requesting it starts from a new copy.

### Refused changes

`on_rejection` chooses what happens when a commit point refuses a change. Either way the published configuration stays in effect, every change of that commit point leaves the queue, and changes that wait for a running evaluation stay queued.

- `"continue"` warns with the reasons and runs the next trial.
- `"stop"` raises `ReplacementRejectedError`. The next `step()` goes on with the published configuration.

`diagnostics` of the error holds every reason that can be found before the refused configuration has to be used: a structural error hides the errors that depend on the structure, and applying parameter values stops at the first failure. `commands` holds the `SetParameter` and `ReplaceComponent` commands of the commit point with the objects you passed. A write through `pending` appears as the command with the same meaning. Correct the wrong command and request all of them again in the same order:

```python
import saealib as sl
from saealib import (
    ReplaceComponent,
    SetParameter,
    max_gen,
)
from saealib.exceptions import ReplacementRejectedError

optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(4),
    initializer=sl.initializer.Random(8, 8),
    termination=max_gen(3),
)
with optimizer.create_runtime(seed=0, on_rejection="stop") as runtime:
    runtime.step()
    runtime.request(SetParameter("strategy", "n_offspring", 6))
    runtime.request(
        ReplaceComponent("strategy.algorithm.parent_selection", sl.survivor_selection.Truncation())
    )
    try:
        runtime.step()
    except ReplacementRejectedError as error:
        for diagnostic in error.diagnostics:
            print(diagnostic.path, diagnostic.message)
        for command in error.commands:
            if isinstance(command, ReplaceComponent):
                command = ReplaceComponent(command.position, sl.parent_selection.Sequential())
            runtime.request(command)
    runtime.run()
    print(runtime.optimizer.strategy.n_offspring)
```

The path of a reason can be a child of the requested position, for example `strategy.surrogate_manager` for a strategy that has none.

A `ValidationError` or `ConfigurationError` raised while parameter values are applied, or a rejected change of the violation aggregator, is refused in the same way: the attributes and slots that setters and handlers changed for every parameter write of the commit point are restored, and so are the random generators of the components. An in-place change inside a container or state outside the run is not restored.

A change that is already invalid when it is made is refused on its own. `request()` and a write through `pending` raise `ConfigurationError` at once, and the changes already queued stay. This also holds inside `decide()` of a controller for a write through `pending`: the error leaves `step()` whatever `on_rejection` says. Return the command from `decide()` instead to have it handled by `on_rejection`. A refused command drops the other commands of its controller; with `"stop"` it also refuses the changes that were due at the same commit point.

These failures stop the run, and `ReplacementRejectedError.recoverable` is `False`: any other exception or interrupt raised while values are applied, a failing `Transition`, and any failure after an evaluation is issued. Every later `step()` raises the same error, while `runtime.result()` and the last observation still show the state before the change. `runtime.optimizer`, and so `runtime.optimizer.describe()`, already shows the components of the failed change; the tree of the observation shows the published ones. Create a new runtime to go on.

### Effects of a change

A parameter write that no contract declares changes the component's value without republishing the binding version when the component's role reads it directly; a structural replacement publishes a new binding version and fires `ConfigurationCommittedEvent` when the configuration changes.
A replacement that lacks required population columns can be rejected; use a transition that stages the columns, or add them with `Population.add_columns()`.
An explicit assignment to a component attribute from outside its role method is refused while the component is bound; use `pending` or a command instead.

## Callbacks and observation

`runtime.callbacks.register(EventType, handler)` receives lifecycle events such as `RunStartEvent`, `RunEndEvent`, `GenerationStartEvent`, `GenerationEndEvent`, `PostEvaluationEvent`, `PostEvaluationRequestEvent`, and `ConfigurationCommittedEvent`.
Handlers receive an event with `event.ctx`, a read-only observation protocol exposing `archive`, `comparator`, `n_obj`, `gen`, `fe`, `problem`, and `population`.
Observation fields such as `state.population`, `state.archive`, and `state.pareto_archive` are read-only views; read arrays with `get_array()`.
After a publication, a handler exception or `KeyboardInterrupt` is re-raised after the remaining handlers and events of that publication, keeping the published state and the run usable; later failures are attached to it after delivery or reported with a warning when notes cannot be attached. A deferred SIGINT from publication through delivery joins failures in arrival order and a second SIGINT stops immediately; a handler that closes stops the remaining handlers and events, and events sent before publication and role-method errors keep fail-fast behavior. See [CallbackManager](../concepts/observation_and_state/callbacks.md) for details.

## Related pages

See [OptimizationState](../concepts/observation_and_state/optimization_state.md) for observation fields, [sl.strategy.OptimizationStrategy](../concepts/execution_and_evaluation/strategies.md) for strategy proposals, and [Framework extensions](extensions.md) for extension procedures.
See the [API reference](../api/index.md) for public import paths.

## References

- {py:class}`saealib.Runtime`
- {py:class}`saealib.Optimizer`
- {py:class}`saealib.SetParameter`
- {py:class}`saealib.ReplaceComponent`
- {py:class}`sl.controller.Controller`
- {py:class}`saealib.transition.Transition`
