---
primary_layer: layer4
related_layers: [layer3]
page_type: concept
---

# OptimizationState

`OptimizationState` is the read-only {term}`observation <observation>` published by a `Runtime` after a step.
It carries the run's counters, working {term}`collections <collection>`, problem view, comparator, and diagnostic metadata for callbacks, termination conditions, and controllers.

## OptimizationState's role

`OptimizationState` is a snapshot returned by `Runtime.step()` indirectly through `Runtime.iterate()` or `Runtime.run()`.
All attributes are read-only: assigning or deleting a field raises `AttributeError`. Collections such as `population`, `archive`, `pareto_archive`, and the values in `archives` are read-only views; read their arrays with `get_array()`. The `archives` mapping exposes the library archives `main`, `pareto`, and `evaluations` plus the declared method archives of that optimization; snapshots keep their own frozen rows and arrays.
A component does not receive the whole state as a mutable store; a strategy receives the working population and archive as arguments, and a controller receives the observation only to decide commands.

The runtime creates a new observation at each {term}`publication <publication>` boundary. Use `runtime.result()` to turn the current observation into a `Result` with `x`, `f`, `fe`, `gen`, `history`, and `ctx`.

When the main archive holds no true answer inside the bounds, `Result.x` and `Result.f` are `None`, `Result.feasible` is `False`, `Result.best()` returns `None`, `Result.front()` returns `(None, None)`, and `Result.pareto_archive` is empty. Building such a result emits one `RuntimeWarning` naming the first skipped failure when there is one; the finish reason and evaluation history remain available on the observation and `Result.history`.

## What OptimizationState holds

| Value | Contents |
|---|---|
| `step` | Last published step number |
| `gen` | Generations the run counted |
| `fe` | Rows charged to the problem at publication |
| `remaining_fe` | Smallest remaining budget over the problem chain, or `None` |
| `decision_count` | Evaluated plans published so far |
| `population` | Read-only view of the current `Population` |
| `archive` | Read-only view of the `Archive` of evaluated solutions |
| `pareto_archive` | Read-only view of the Pareto archive |
| `archives` | Read-only mapping of named archives: `main`, `pareto`, `evaluations`, and declared method archives |
| `problem` | Read-only `ProblemView`; direct objective entry points are refused and constraints are read-only references |
| `direction` | Read-only objective direction array |
| `n_obj` | Number of objectives |
| `comparator` | `sl.comparator.Comparator` resolved for the optimization |
| `tree` | Read-only component tree of the optimization |
| `surrogate_accuracy` | Read-only mapping from component {term}`position <position>` to reported accuracy |
| `key` | Branch or solve key of the optimization, or `None` |
| `position` | Typed position of the optimization in the run |
| `seed` | Immutable seed view |
| `entropy` | Root entropy of the run's stream table |
| `derivation_version` | Version of the random-stream derivation |
| `explicit_seeds` | Read-only mapping from component position to explicit seed |
| `data` | User data mapping attached to the run |
| `resumed` | Whether the run continued from saved state |
| `finish_reason` | Reason the optimization finished, or `None` while running |

`finish_reason` takes one of these values:

| Value | Meaning |
|---|---|
| `"termination"` | The termination condition held |
| `"hard_max_fe"` | The evaluation limit `Problem.hard_max_fe` left no evaluation for the next step |
| `"empty_proposal"` | The strategy proposed nothing and no inner optimization advanced |
| `"children_finished"` | An optimization without a strategy of its own has no unfinished inner optimization left |
| `"enclosing_finished"` | The optimization around this one finished first |

A run that would finish with `"empty_proposal"` before any evaluation and with an empty archive or population raises `ConfigurationError` instead; use an initializer, or a strategy that {term}`proposes <propose>` candidates from an empty population.

By default each component position derives its stream from the run entropy, position, replacement number, and branch key. A component's explicit `seed` replaces that derived stream, so the component draws the same values under every run seed and branch key. Branches that one optimization makes in one step with the same `common` value draw the same random numbers even when their keys differ. For independent streams in each branch, leave out both `seed` and `common`, and use different keys.

`runtime.histories` exposes the recorded `History` of the run separately from an observation.

`record` accepts these names: `"summary"` (one row per advancing publication with counters and summary statistics), `"front"` (Pareto archive objective values), `"population"` (published population objective values, and dense `x` when available), `"surrogate_accuracy"` (predicted and true objective values from confirmed evaluation requests of strategy steps that carried predictions), `"decision_candidates"` (each evaluated plan's candidates, selected mask, acquisition scores, predictions, and dense candidate rows when available), and `"evaluation"` (each confirmed evaluation request with candidate IDs, raw `f` and `g`, `cv`, `cost`, `noise`, status, and counters). `None` records `("summary",)` and `()` records nothing. An unknown name raises `ValidationError` listing these accepted names. The `"evaluation"` table records every attempt, including failed attempts and failed rows; failures appear only there, not in the main archive.

Arrays returned by `History.table()`, `History.blocks()`, `History.get()`, and `History.records()` are read-only. For dtypes with a Python buffer format they share recorded memory and `setflags(write=True)` raises; datetime and timedelta blocks are independent read-only copies.

## Reading a run

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = sl.Optimizer(
    problem,
    initializer=sl.initializer.LHS(8, 4),
    termination=sl.max_fe(20),
)
counts = []
with optimizer.create_runtime(seed=0) as runtime:
    runtime.callbacks.register(
        sl.GenerationEndEvent,
        lambda event: counts.append((event.ctx.step, event.ctx.fe, event.ctx.gen)),
    )
    final = runtime.run()
    result = runtime.result()
print(final.fe, result.x.shape, len(counts) > 0)
```

## State boundaries

| Boundary | Value passed | Who uses it |
|---|---|---|
| Observation to callbacks and termination | Read-only `OptimizationState` | `CallbackManager` handlers, termination conditions, controllers |
| Strategy {term}`role <role>` | Working `Population` and `Archive` arguments | `sl.strategy.OptimizationStrategy.propose()` / `apply_results()` |
| Algorithm role | Working collections and `FeedbackResult` | `sl.algorithm.Algorithm.ask()` / `tell()` |
| Published collection | Read-only views with `get_array()`, `get()`, `extract()` | User inspection and result selection |

A runtime change is made with `runtime.request(SetParameter(...))`, `runtime.request(ReplaceComponent(...))`, a `sl.controller.Controller`, or `component.pending.name = value`; it is applied at the next {term}`commit point <commit point>` rather than by mutating a published state.

## Related components

- [CallbackManager](callbacks.md): Observes events that carry an observation as `event.ctx`
- [Population](population.md): The `Population`, `Archive`, and `ParetoArchive` data structures
- [Runtime](../../framework/runtime.md): Steps, commit points, controllers, and commands
- [Result](../../tutorials/highlevel_api.md): The final result value built from an observation
- [Checkpointing](../../tutorials/checkpoint.md): Reproducibility and current checkpoint status

## References

- {py:class}`saealib.core.OptimizationState`
- {py:class}`saealib.Runtime`
- {py:class}`saealib.Result`
- {py:class}`saealib.execution.History`
