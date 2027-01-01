---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Termination

`Optimizer` delegates the decision of when to stop optimizing to `sl.termination.Termination`, a swappable top-level component.
Pass it via `Optimizer(problem, termination=...)` or `minimize(..., termination=...)`.
A plain callable is wrapped in `sl.termination.Termination` when it enters the slot. The runtime evaluates the condition on each published observation while the run may still propose.

## Termination's role

`sl.termination.Termination(*conditions)` takes one or more conditions, and stops as soon as any single one becomes true (logical OR).
Passing multiple conditions to the constructor is equivalent to `any_of`, described below.

```python
import saealib as sl
from saealib import (
    max_fe,
    max_gen,
)

termination = sl.termination.Termination(max_fe(2000), max_gen(100))
```

Class methods are also available.

| Class method | Meaning |
|---|---|
| `sl.termination.Termination.any_of(*conditions)` | Stops when any one is met (synonymous with `sl.termination.Termination(*conditions)`) |
| `sl.termination.Termination.all_of(*conditions)` | Doesn't stop until every condition is met |
| `sl.termination.Termination.not_(condition)` | Doesn't stop as long as the condition is not met |

`sl.termination.Termination` and every condition are components.
A condition reads the current `OptimizationState` through its role method `is_terminated(state)`, which is what a run calls; the `condition(ctx)` call form is an ordinary entry that forwards the same state to it.
`sl.termination.Termination.conditions` holds the children in the order they were given, the run evaluates them left to right, and it stops at the first one that holds.
The read-only `condition` property returns that one child, or, with several conditions, an equivalent left-associative OR view built when it is read; its value and type are stable, but each read returns a new view.

## Built-in termination conditions

Each condition passed to `sl.termination.Termination` is a component that derives from `sl.termination.TerminationCondition`. Every built-in factory function returns one.

| Function | Termination condition |
|---|---|
| `max_fe(value)` | The evaluation count reaches `value` (`state.fe >= value`); a loose limit checked between steps |
| `max_gen(value)` | The generation count reaches `value` (`state.gen >= value`) |
| `max_steps(value)` | The number of completed steps reaches `value` (`state.step >= value`) |
| `f_target(value)` | The archive's best feasible objective value reaches `value`. For single-objective use; uses `state.direction` to handle minimize and maximize. Doesn't trigger while the archive is empty or has no feasible row |
| `stalled(window, tol=1e-8)` | Stops if no improvement exceeding `tol` occurs in the best feasible score for `window` consecutive generations |

`stalled` is the one stateful built-in condition: it keeps the best feasible score so far, and the generation it was seen at, in its own attributes.
Before the first feasible row appears it returns false and records no best score or stall generation; infeasible rows never improve or advance its history.
It's meant to be used as one instance per run — reusing it across multiple runs leaves the previous state behind.
Its history is internal, not a runtime parameter, so a parameter write neither exposes nor resets it; the decision it makes after a `window` or `tol` change uses the history it already has.

With constraints, both `f_target` and `stalled` wait for the first feasible row and return false before it appears, and `stalled` records no history until then.
Neither condition stops on its own while a run has not reached feasibility, so combine it with a limit such as `max_fe(...) | f_target(...)` or `max_fe(...) | stalled(...)`.
Combining with `&` or `sl.termination.Termination.all_of` does not provide that limit.
Feasibility used by these conditions comes from the constraint definitions (each constraint's threshold or tolerance), not from the search-time `eps_cv` relaxation or the optimizer's `violation_aggregator`.

`max_fe` is a loose limit checked between steps: a step that has begun is finished, so it can exceed `max_fe`, and all initial candidates are evaluated even when there are more of them than `max_fe`. `Problem.hard_max_fe` is never exceeded: evaluations that would go over the remaining hard budget are not run.

After 100 consecutive committed steps of the outermost optimization with no new evaluation charged anywhere in the run (inner optimizations included) and no evaluation outstanding, the run emits one `RuntimeWarning` naming the strategy and the count. The run keeps going, so `max_fe` alone does not end a run whose steps evaluate nothing; bound it with `max_steps(...)` or `max_gen(...)`.

## Evaluation bound components can read

A component reads `self.progress.max_fe` and `self.progress.ratio` inside a run or a `standalone` block. `max_fe` is the smallest of the number the termination determines and the `hard_max_fe` of the optimization's problem and every problem in its `source` chain. In a termination, `max_fe(...)` gives its value; several `sl.termination.Termination.conditions` and `|` give the smallest known number; `&` gives the larger number only when both sides are known; `~`, custom conditions, other built-in conditions, and any subclass that overrides `is_terminated` (of a condition or of `sl.termination.Termination`) are unknown, and `max_fe` comes from the termination also when an `Optimizer` subclass overrides `should_stop`.

`ratio` is `min(1, fe / max_fe)`, and `1` when `max_fe` is `0`. Reading either property when the bound is unknown raises `ConfigurationError` with code `unknown_max_fe`. Declare `reads = ("progress.max_fe",)` on a component that reads them (or use a property for a computed declaration), to have the run refused at `create_runtime()`, at a commit point that replaces the component or the termination or changes a parameter to make the bound unknown, and at the call that copies a `solve()` or `branch()` template whose problem is not known before the call. A declaration that is not a tuple of dotted names or a property raises `unknown_declared_value` when the class is defined; an invalid property value is refused before the run. Each island uses its own termination and problem chain; islands that share the budget of a `source` problem do not reach ratio 1 each, so give each island its own `max_fe`.

```python
import numpy as np
import saealib as sl


class Halfway(sl.termination.TerminationCondition):
    reads = ("progress.max_fe",)

    def __init__(self) -> None:
        pass

    def is_terminated(self, state):
        return self.progress.ratio >= 0.5


optimizer = sl.Optimizer(
    sl.Problem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=[-1.0],
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    ),
    strategy=sl.strategy.Direct(
        algorithm=sl.algorithm.GA(
            sl.crossover.SBX(prob=0.9, eta=15),
            sl.mutation.Polynomial(eta=20),
            sl.parent_selection.Tournament(2),
            sl.survivor_selection.Truncation(),
        )
    ),
    initializer=sl.initializer.Random(4, 4),
    termination=sl.termination.Termination(sl.max_fe(40), Halfway()),
)
with optimizer.create_runtime(seed=0) as runtime:
    runtime.run()
```

## Changing a threshold during a run

`value` (on `max_fe`, `max_gen`, `max_steps`, `f_target`) and `window`/`tol` (on `stalled`) are runtime parameters: a controller or `runtime.request` can change them at a commit point, and the change applies from the next observation the run consults. Counts accept an integer or integral float and are stored as integers: `max_fe`, `max_gen`, and `max_steps` require >= 0, `stalled` requires `window` >= 1, and `tol` must be finite and >= 0; `f_target` refuses NaN. A change of several parameters validates all of them before assigning any. Invalid constructor values and parameter writes raise `ValidationError` naming the parameter, value, and allowed range.

```python
from saealib import SetParameter

# Termination(max_fe(100) | stalled(10)) placed on the root optimizer
SetParameter("termination.conditions[0].left", "value", 200)
SetParameter("termination.conditions[0].right", "window", 20)
```

Queue the command with `runtime.request(...)` or return it from a `sl.controller.Controller.decide()` method. The construction configuration and the registry spec of the condition follow the change; a write to any other name is refused and leaves the values and the history untouched.
A replacement of the root termination uses `ReplaceComponent("termination", sl.termination.Termination(...))` or `runtime.optimizer.pending.termination = sl.termination.Termination(...)`.

## Extending Termination

`sl.termination.TerminationCondition` isn't an abstract base class — it's a composition wrapper that accepts any callable and provides operator overloads for `|` (OR), `&` (AND), and `~` (NOT).
A plain function returning `OptimizationState -> bool` is automatically converted into a `sl.termination.TerminationCondition` wherever it's used, so you don't need to subclass a base class to add a custom termination condition.

```python
import saealib as sl
from saealib import max_fe


def my_condition(ctx):
    f = ctx.archive.get("f")
    return f is not None and len(f) > 0 and f.min() < 1e-6


termination = sl.termination.Termination(max_fe(2000), my_condition)
```

The example reads every archived objective value, including infeasible rows; when the problem has constraints, `f.min()` is not the best feasible objective. Decide feasibility from the constraint definitions (or from `ctx.problem.constraints`) when writing a custom condition.
Wrap it explicitly with `sl.termination.TerminationCondition(func, name=..., doc=...)` to give it an explicit name or description, or when the construction configuration has to be exported.
A `sl.termination.TerminationCondition` subclass that declares its own `is_terminated(self, state)` decides through that method; the callable the wrapper holds is then not consulted. Rename that method, or wrap the function directly in `sl.termination.TerminationCondition(func)`, when the callable has to decide.
`sl.termination.TerminationCondition` and `sl.termination.Termination` are components, so they reserve `rng`, `problem` and `pending` like every other component: a subclass keeps its own values under other names.

Multiple conditions can be combined declaratively via operators.
Each operator result is a component that holds its operands as children, in the order written; there is no flattening, and an operand shared between two positions is not copied.

```python
from saealib import max_fe, max_gen, stalled

both = max_fe(2000) & max_gen(100)  # continues until both are met
either = max_gen(100) | max_fe(2000)  # stops on whichever comes first
not_stalled = ~stalled(20)  # while not stalled
```

OR evaluates the right operand when the left is false, and AND evaluates it when the left is true, so an operand shared by two positions (for example `condition | condition`) is evaluated in the left position first and in the right position only when OR finds the left false or AND finds it true.
The component tree refuses such a tree when it builds it, because one component cannot occupy two positions; a registry spec of it is refused as well.

## Copies, registry specs, and pickling

The conditions follow the ordinary component rules.

- A deep copy duplicates the children and the `stalled` history; a shallow copy of `sl.termination.Termination` shares its children.
- `max_fe`, `max_gen`, `max_steps`, `f_target` and `stalled` can be written as a registry spec (`to_spec`/`build`), and the spec of a threshold follows a change.
- A combination of such conditions can be written as a registry spec as well; a combination that shares an operand, and a condition built from a plain function or a lambda, cannot, because the registry refuses a spec it cannot rebuild faithfully.
- Built-in conditions, including `f_target` and `stalled`, and their combinations can be pickled; a pickled `stalled` keeps its history and gives the same next decision.
- A `sl.termination.Termination` built from a plain function wraps it inside the constructor, so the component configuration export (`Configuration.to_spec`) cannot express that one form; build the wrapper yourself with `sl.termination.Termination(sl.termination.TerminationCondition(func))` when the configuration must be exported.

```{note}
The `spec` argument on `sl.termination.TerminationCondition`'s constructor is an internal field used when the [Registry](../extension_guidelines.md) serializes a wrapped callable to a preset, and normal user code doesn't need to be aware of it.
```

## Related components

- [OptimizationState](../observation_and_state/optimization_state.md): The state each termination condition receives
- [Extension guidelines](../extension_guidelines.md): Configuration-based construction via `Registry`

## References

- {py:class}`sl.termination.Termination`
- {py:class}`sl.termination.TerminationCondition`
- {py:func}`saealib.max_fe`
- {py:func}`saealib.max_gen`
- {py:func}`saealib.f_target`
- {py:func}`saealib.stalled`
- {py:func}`saealib.max_steps`
