---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# CallbackManager

`Runtime` exposes a `CallbackManager` that notifies external code about execution progress.
CallbackManager supports {term}`observation <observation>` such as logging, collecting convergence history, and making conditional decisions.
Events observe execution boundaries; changing an Event field does not change the run's inputs.

## CallbackManager's role

`CallbackManager` keeps a list of handlers per event type.

| Method | Description |
|---|---|
| `register(event_type, func)` | Registers `func(event)` to be called every time an event of `event_type` fires |
| `dispatch(event)` | Calls every registered handler, in registration order |
| `unregister(event_type, func)` | Removes a registered handler |
| `replace(event_type, old, new)` | Replaces a registered handler with a different one |

An Event's `ctx` is a read-only observation protocol exposing values such as `archive`, `comparator`, `n_obj`, `gen`, `fe`, `problem`, and `population`.
Its concrete value is an `OptimizationState` for runtime events.
Published {term}`collections <collection>` are read-only views: `ctx.population`, `ctx.archive`, and `ctx.pareto_archive` refuse item assignment and iteration, and arrays returned by `get_array()` are read-only.
Treat `ctx` as read-only; use `with_post`, a controller, `pending`, or `runtime.request` to change behavior.

## List of available events

| Event | Fired when | Main fields |
|---|---|---|
| `RunStartEvent` | Once, at the start of a run | — |
| `RunEndEvent` | Once, at the end of a run | — |
| `GenerationStartEvent` | At the start of each generation | — |
| `GenerationEndEvent` | At the end of each generation | — |
| `SurrogateStartEvent` / `SurrogateEndEvent` | Before/after surrogate-based scoring | `offspring` |
| `AcquisitionStartEvent` / `AcquisitionEndEvent` | Before/after acquisition scoring | `offspring` at start; `offspring` and `result` at end |
| `PostCrossoverEvent` | After crossover, before repair | `candidates` |
| `PostMutationEvent` | After mutation, before repair | `candidates` |
| `PostAskEvent` | After all of `ask()` (crossover and mutation) | `candidates` |
| `PostSurrogateFitEvent` | After the surrogate is fitted | `surrogate`; `train_x` and `train_f` are optional |
| `PostEvaluationEvent` | Once per evaluation plan, after true evaluation of the chosen candidates; evaluations a transition requests at a {term}`commit point <commit point>` fire `PostEvaluationRequestEvent` instead | `offspring`, optional `request_id`, `candidate_ids`, `status` |
| `PostEvaluationRequestEvent` | Once for every evaluation request whose results are counted, including initial evaluation and transition requests | `request_id`, `candidate_ids`, `size`, `status`, `origin_kind` |
| `InitialEvaluationStartEvent` | After initial sampling and repair, before initial evaluation | `candidates_x` |
| `InitialEvaluationEndEvent` | After initial evaluation, before the archive is sorted | `archive` |
| `ConfigurationCommittedEvent` | After a {term}`publication <publication>` raises the {term}`binding <binding>` version | `version`, `changes` |
| `RoleCallEvent` | Before and after a {term}`role <role>`-method call of a bound component | `position`, `role`, `method`, `phase`, `inputs`, `output`, `component`, `progress` |

`PostEvaluationRequestEvent` reports each confirmed evaluation request with its request ID, candidate IDs, size, status, and `origin_kind` (`0` for a request of the {term}`flow <flow>`, `1` for a transition request).
`ConfigurationCommittedEvent.changes` holds `ConfigurationChange(slot, previous, current, source, position)` entries for the replaced {term}`positions <position>`.
A commit point that leaves the configuration unchanged publishes nothing and fires no configuration event.

`RunStartEvent` and `RunEndEvent` fire once per run.
`InitialEvaluationStartEvent` and `InitialEvaluationEndEvent` fire once around the initial evaluation when initial candidates need evaluation.
Each later step around a strategy fires `GenerationStartEvent` before {term}`proposing <propose>` and `GenerationEndEvent` after publishing: `sl.strategy.Direct`, `sl.strategy.SteadyState`, `sl.strategy.IndividualBased`, and `sl.strategy.PreSelection` advance one counted generation per step, while `sl.strategy.GenerationBased(gen_ctrl)` advances `gen_ctrl + 1` counted generations per step and still fires both events once per step.
`sl.strategy.Direct` and `sl.strategy.SteadyState` fire no surrogate or acquisition events.
`sl.strategy.IndividualBased` and `sl.strategy.PreSelection` fire `PostSurrogateFitEvent` once per step and `SurrogateStartEvent` and `SurrogateEndEvent` once per surrogate prediction and `AcquisitionStartEvent` and `AcquisitionEndEvent` once per acquisition evaluation.
`sl.strategy.GenerationBased(gen_ctrl)` with `gen_ctrl > 0` fits once per step, predicts and evaluates the acquisition once for each of its `gen_ctrl` inner generations, and does so once more for the last generation when it predicts or scores it; with `gen_ctrl = 0` it fits, predicts, or scores only when its planner, {term}`feedback <feedback>` builder, or accuracy measurement needs it. `PostSurrogateFitEvent` also fires after a prediction that refits.
`PostAskEvent` fires once per `sl.algorithm.Algorithm.ask()` call that returns dense `x` candidates, so `sl.strategy.GenerationBased(gen_ctrl)` fires it `gen_ctrl + 1` times per step; `PostCrossoverEvent` and `PostMutationEvent` fire once per crossover or mutation call, so `sl.algorithm.GA` fires them with `PostAskEvent`, while `sl.algorithm.PSO` fires only `PostAskEvent`.
`PostEvaluationEvent` fires once per published evaluation plan and not for evaluations a transition requests; `PostEvaluationRequestEvent` fires once for every counted evaluation request, including the initial request and transition requests.
`ConfigurationCommittedEvent` fires only on a publication that changes the configuration, and `RoleCallEvent` fires before and after each observed role-method call.
`RoleCallEvent` notifications are queued until the outermost step commits, so after a failed and retried step, the `violation_aggregator` calls for rows evaluated before the failure still happen, but their `RoleCallEvent` notifications are not delivered.
`RoleCallEvent.progress` is the `Progress` of the component's optimization when the event was built, so queued notifications and `solve()` or `branch()` copies carry the counters of their call; it is `None` for a call of an optimization that has not started.

## Handler failures and closing

Events delivered after a publication keep their order when a handler fails.
This covers a generation publication, the initial publication, child publication events before their parent, a commit point's evaluation-request events and `ConfigurationCommittedEvent`, queued `RoleCallEvent` notifications, and the end of the run.
When a handler raises an exception or `KeyboardInterrupt`, the later handlers of the same event and the remaining events of that sequence still run, then the first exception is raised unchanged.
Later failures are collected during {term}`delivery <delivery>` and attached as notes to the first exception afterwards (`__notes__` on Python 3.10). If the exception cannot carry notes, a `RuntimeWarning` reports the later failures; neither that warning nor a warning turned into an error replaces the first exception or stops delivery. `SystemExit` and `GeneratorExit` propagate immediately.
The published state stays published, the run stays usable, and the next `step()` advances.
Registration changes made during delivery affect later handlers as they do in direct `CallbackManager.dispatch(event)`: unregistering a handler before its turn prevents its call.

During a publication and the delivery of its events, including configuration publications and a standalone run finish, the default SIGINT handler is deferred: the first SIGINT joins the failures in delivery order, a second SIGINT stops immediately, and the handler is restored before failures are raised. A custom SIGINT handler is left untouched.

A handler that calls `runtime.close()` stops the later handlers of that event and the remaining events. With an ordinary first failure, the caller receives `runtime_closed` with that failure as its cause; if the first failure is a `KeyboardInterrupt` (including a deferred SIGINT), the run still closes but the interrupt propagates unchanged instead of `runtime_closed`.
Events sent before a publication (for example a translated role event during a {term}`trial <trial>`, a generation start before its trial, or the initial evaluation request before the initial publication) and exceptions raised by role methods keep fail-fast behavior: a trial rolls back, and an initial request handler failure remains fatal.
When a transition fails after its evaluation, the caller receives the error of the transition, and a failure of a `PostEvaluationRequestEvent` handler for that evaluation is reported with a `RuntimeWarning`.
Direct `CallbackManager.dispatch(event)` also stops at the first handler exception.

## Default logging output

`Optimizer.create_runtime()` registers `logging_generation` on `GenerationStartEvent` for the run's callback manager.
Configuring the standard library's `logging` module makes per-generation progress (evaluation count, best objective value, or for multi-objective, the size and range of the first front) appear in the log.

## Registering custom handlers and recording convergence history

Register any handler with `runtime.callbacks.register(EventType, handler)`.
To record convergence history, register a handler holding a list accumulated via closure.

```python
import saealib as sl
import numpy as np

problem = sl.Problem(
    lambda x: np.array([x[0], 1.0 - x[0]]),
    dim=2,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[0.0, 0.0],
    ub=[1.0, 1.0],
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(20))

history = []


def record_best(event):
    f = event.ctx.archive.get_array("f")
    history.append(float(f[:, 0].min()))


with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(sl.GenerationEndEvent, record_best)
    runtime.run()
print(len(history) > 0)
```

## Tracking hypervolume

`logging_generation_hv(reference_point)` returns a handler that logs the first front's hypervolume relative to the specified reference point, every generation. When INFO logging is disabled the handler does nothing; otherwise the reference point must have shape `(n_obj,)` (a scalar or 0-d array is accepted for one objective), and another shape raises `ValidationError` naming both shapes.

```python
import saealib as sl
import numpy as np

problem = sl.Problem(
    lambda x: np.array([x[0], 1.0 - x[0]]),
    dim=1,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[0.0],
    ub=[1.0],
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(20))

with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(
        sl.GenerationStartEvent,
        sl.logging_generation_hv(reference_point=np.array([1.1, 1.1])),
    )
    runtime.run()
```

## Replacing the default handler

You can remove the auto-registered `logging_generation` with `unregister(event_type, func)`, or replace it with a different handler via `replace(event_type, old, new)`.

```python
import saealib as sl
import numpy as np

problem = sl.Problem(
    lambda x: np.array([x[0], 1.0 - x[0]]),
    dim=1,
    n_obj=2,
    direction=np.array([-1.0, -1.0]),
    lb=[0.0],
    ub=[1.0],
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(20))

with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.unregister(sl.GenerationStartEvent, sl.logging_generation)
    runtime.run()
```

## The candidates field is for observation only

The `candidates` field on `PostCrossoverEvent`/`PostMutationEvent`/`PostAskEvent` is a read-only array view of the candidates at that boundary.
Reassigning it inside a handler (`event.candidates = new_array`) has no effect on the algorithm's output, and changing it in place (`event.candidates[:] = ...`) raises `ValueError` because the array is read-only.

If you want to actually swap out the candidate array, use `with_post(fn)` on [sl.crossover.Crossover](../search_algorithms/crossover.md)/[sl.mutation.Mutation](../search_algorithms/mutation.md) instead of `CallbackManager`.
Think of `CallbackManager` as a mechanism for observation (logging, recording, conditional branching decisions) by design, not a means of rewriting algorithm data.

## Switching configuration at runtime

`Event` is for observation, and directly changing `Optimizer` internals from a callback closure is not the standard procedure.
Use `with_post()` or `with_post_fit()` to change data flow, and queue a runtime change with `runtime.request(SetParameter(...))` or `runtime.request(ReplaceComponent(...))`, or register a `sl.controller.Controller` with `runtime.add_controller()`.
Changes are applied at the next commit point and raise `ConfigurationCommittedEvent` when they publish a new binding version.
A callback handler cannot return a runtime command; register a separate controller for conditional configuration changes.

## When to use CallbackManager vs. a controller

| Aspect | CallbackManager | Controller / `iterate()` |
|---|---|---|
| Granularity of invocation | When a specific event occurs | Once per committed step (a `for` loop on the host side or `sl.controller.Controller.decide`) |
| Main use | Logging, observation, conditional side effects | Intervening in configuration, e.g. switching components based on surrogate accuracy |
| Relationship to `run()` | Works with either `run()` or `iterate()` | Applied at commit points while the run advances |

The controller classes in [Surrogate accuracy evaluation and dynamic switching](../surrogate_modeling/surrogate_switching.md) are meant to be registered on a runtime.

## CheckpointCallback

`CheckpointCallback` is exported for compatibility, but the current runtime does not support saving or resuming a run; constructing it raises `ConfigurationError`.
See [Checkpointing](../../tutorials/checkpoint.md) for reproducibility and the current checkpoint status.

## Related components

- [Extension guidelines](../extension_guidelines.md): When to use `with_post`-style hooks or controllers instead
- [sl.crossover.Crossover](../search_algorithms/crossover.md) / [sl.mutation.Mutation](../search_algorithms/mutation.md): The actual means of swapping the candidate array
- [strategies](../execution_and_evaluation/strategies.md): Proposal and result-application roles
- [Surrogate accuracy evaluation and dynamic switching](../surrogate_modeling/surrogate_switching.md): Dynamic switching with controllers
- [Checkpointing](../../tutorials/checkpoint.md): Checkpoint status and reproducibility

## References

- {py:class}`saealib.CallbackManager`
- {py:class}`saealib.RunStartEvent`
- {py:class}`saealib.RunEndEvent`
- {py:class}`saealib.GenerationStartEvent`
- {py:class}`saealib.GenerationEndEvent`
- {py:class}`saealib.AcquisitionStartEvent`
- {py:class}`saealib.AcquisitionEndEvent`
- {py:class}`saealib.PostSurrogateFitEvent`
- {py:class}`saealib.PostEvaluationEvent`
- {py:class}`saealib.PostEvaluationRequestEvent`
- {py:class}`saealib.ConfigurationCommittedEvent`
- {py:class}`saealib.InitialEvaluationStartEvent`
- {py:class}`saealib.InitialEvaluationEndEvent`
- {py:func}`saealib.logging_generation`
- {py:func}`saealib.logging_generation_hv`
- {py:class}`saealib.CheckpointCallback`
