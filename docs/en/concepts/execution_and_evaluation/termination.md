---
primary_layer: layer2
related_layers: [layer3]
page_type: concept
---

# Termination

`Optimizer` delegates the decision of when to stop optimizing to `Termination`, a swappable top-level component.
Pass it via `Optimizer.set_termination(termination)`.
On the Stage compatibility path (the synchronous Pipeline), `is_terminated(state) -> bool` is called at the end of each generation.

## Termination's role

`Termination(*conditions)` takes one or more conditions, and stops as soon as any single one becomes true (logical OR).
Passing multiple conditions to the constructor is equivalent to `any_of`, described below.

```python
from saealib import Termination, max_fe, max_gen

termination = Termination(max_fe(2000), max_gen(100))
```

Class methods are also available.

| Class method | Meaning |
|---|---|
| `Termination.any_of(*conditions)` | Stops when any one is met (synonymous with `Termination(*conditions)`) |
| `Termination.all_of(*conditions)` | Doesn't stop until every condition is met |
| `Termination.not_(condition)` | Doesn't stop as long as the condition is not met |

`Termination` and every condition are components.
A condition reads the current `OptimizationState` through its role method `is_terminated(state)`, which is what a run calls; the `condition(ctx)` call form is an ordinary entry that forwards the same state to it.
`Termination.conditions` holds the children in the order they were given, the run evaluates them left to right, and it stops at the first one that holds.
The read-only `condition` property returns that one child, or, with several conditions, an equivalent left-associative OR view built when it is read; its value and type are stable, but each read returns a new view.
Passing several conditions to the constructor and reading `condition` both take the plain OR over the children, so the `__or__` method of a condition subclass is not called by either, while the conditions themselves are still evaluated left to right with short-circuit; write `Termination(a | b)` where that override has to apply.

## Built-in termination conditions

Each condition passed to `Termination` is a component that derives from `TerminationCondition`. Every built-in factory function returns one.

| Function | Termination condition |
|---|---|
| `max_fe(value)` | The evaluation count reaches `value` (`ctx.fe >= value`) |
| `max_gen(value)` | The generation count reaches `value` (`ctx.gen >= value`) |
| `max_steps(value)` | The number of completed flow executions reaches `value` (`ctx.step >= value`) |
| `f_target(value)` | The archive's best objective value reaches `value`. For single-objective use; automatically determines minimize/maximize from `ctx.direction`. Doesn't trigger while the archive is empty |
| `stalled(window, tol=1e-8)` | Stops if no improvement exceeding `tol` occurs for `window` consecutive generations |

`stalled` is the one stateful built-in condition: it keeps the best score so far, and the generation it was seen at, in its own attributes.
It's meant to be used as one instance per `run` — reusing it across multiple `run`s leaves the previous state behind.
Its history is internal, not a runtime parameter, so a parameter write neither exposes nor resets it; the decision it makes after a `window` or `tol` change uses the history it already has.

## Changing a threshold during a run

`value` (on `max_fe`, `max_gen`, `max_steps`, `f_target`) and `window`/`tol` (on `stalled`) are runtime parameters: a controller or the optimizer can change them at a commit point, and the change applies from the next observation the run consults.
This is the position/name `SetParameter` of the 0.2 driver, which places the conditions in the run's component tree and names their position; the slot/path `SetParameter` of the 0.1 runtime does not cover termination.

```python
from saealib.execution.commit import SetParameter

# Termination(max_fe(100) | stalled(10)) placed on the root optimizer
SetParameter("termination.conditions[0].left", "value", 200)
SetParameter("termination.conditions[0].right", "window", 20)
```

The construction configuration and the registry spec of the condition follow the change; a write to any other name is refused and leaves the values and the history untouched.
The root's own `termination` update is unchanged: it replaces a plain function by another plain function, and a whole condition component placed in the tree is not replaced through it.

## Extending Termination

`TerminationCondition` isn't an abstract base class — it's a composition wrapper that accepts any callable and provides operator overloads for `|` (OR), `&` (AND), and `~` (NOT).
A plain function returning `OptimizationState -> bool` is automatically converted into a `TerminationCondition` wherever it's used, so you don't need to subclass a base class to add a custom termination condition.

```python
from saealib import Termination, max_fe


def my_condition(ctx):
    f = ctx.archive.get("f")
    return f is not None and len(f) > 0 and f.min() < 1e-6


termination = Termination(max_fe(2000), my_condition)
```

Wrap it explicitly with `TerminationCondition(func, name=..., doc=...)` to give it an explicit name or description, or when the construction configuration has to be exported (see "Copies, registry specs, and checkpoints" below).

A `TerminationCondition` subclass that declares its own `is_terminated(self, state)` decides through that method, because a condition is evaluated through its role method `is_terminated` and the subclass method matches it; the callable the wrapper holds is then not consulted. Rename that method, or wrap the function directly in `TerminationCondition(func)`, when the callable has to decide.

`TerminationCondition` and `Termination` are components, so they reserve `rng`, `problem` and `pending` like every other component: a subclass keeps its own values under other names.

Multiple conditions can be combined declaratively via operators.
Each operator result is a component that holds its operands as children, in the order written; there is no flattening, and an operand shared between two positions is not copied.

```python
from saealib import max_fe, max_gen, stalled

both = max_fe(2000) & max_gen(100)  # continues until both are met
either = max_gen(100) | max_fe(2000)  # stops on whichever comes first
not_stalled = ~stalled(20)  # while not stalled
```

OR evaluates the right operand when the left is false, and AND evaluates it when the left is true, so an operand shared by two positions (for example `condition | condition`) is evaluated in the left position first and in the right position only when OR finds the left false or AND finds it true.
The 0.2 component runtime refuses such a tree when it builds it, because one component cannot occupy two positions; a registry spec of it is refused as well. Neither rule applies to the plain `condition(state)` call on an unbound condition, where the short-circuit is all that happens.

## Copies, registry specs, and checkpoints

The conditions follow the ordinary component rules.

- A deep copy duplicates the children and the `stalled` history; a shallow copy of `Termination` shares its children.
- `max_fe`, `max_gen`, `max_steps`, `f_target` and `stalled` can be written as a registry spec (`to_spec`/`build`), and the spec of a threshold follows a change.
- A combination of such conditions can be written as a registry spec as well; a combination that shares an operand, and a condition built from a plain function or a lambda, cannot, because the registry refuses a spec it cannot rebuild faithfully.
- Built-in conditions, including `f_target` and `stalled`, and their combinations can be pickled; a pickled `stalled` keeps its history and gives the same next decision.
- A `Termination` built from a plain function wraps it inside the constructor, so the component configuration export (`Configuration.to_spec`) cannot express that one form; build the wrapper yourself with `Termination(TerminationCondition(func))` when the configuration must be exported.
- NPZ checkpoints do not store the condition history; a checkpoint that resumes in a new optimizer starts `stalled` without a history.

```{note}
The `spec` argument on `TerminationCondition`'s constructor is an internal field used when the [Registry](../extension_guidelines.md) serializes a wrapped callable to a preset, and normal user code doesn't need to be aware of it.
```

## Related components

- [OptimizationState](../observation_and_state/optimization_state.md): The state each termination condition receives
- [Extension guidelines](../extension_guidelines.md): Config-driven construction via `Registry`

## References

- {py:class}`saealib.Termination`
- {py:class}`saealib.TerminationCondition`
- {py:func}`saealib.max_fe`
- {py:func}`saealib.max_gen`
- {py:func}`saealib.f_target`
- {py:func}`saealib.stalled`
- {py:func}`saealib.max_steps`
