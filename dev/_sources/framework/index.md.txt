---
primary_layer: layer4
related_layers: [layer3]
page_type: entry
---

# Framework

The saealib framework builds a run from an `Optimizer` component tree and advances it through `Runtime`.
Components hold their children as ordinary attributes; the runtime binds a random stream and problem to each component, prepares the configuration, and applies requested changes at {term}`commit points <commit point>` between steps.

## Concept pages

A component subclasses `Component` and implements the {term}`role <role>` methods of its base class.
Its reserved `rng`, `problem`, `pending`, `progress`, `shared`, and `archives` attributes are supplied by the run.
A runtime runs one step at a time, publishes an `OptimizationState` {term}`observation <observation>`, and evaluates the commands, controllers, and transitions registered for the next commit point.

The following pages explain the concepts needed for extensions by responsibility.

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} {fa}`puzzle-piece;sd-mr-1` Component
:link: component
:link-type: doc
The component base class, roles, runtime parameters, and {term}`pending changes <pending>`.
:::

:::{grid-item-card} {fa}`microchip;sd-mr-1` Runtime
:link: runtime
:link-type: doc
Runtime steps, observations, callbacks, controllers, and commit commands.
:::

:::{grid-item-card} {fa}`gear;sd-mr-1` Extensions
:link: extensions
:link-type: doc
How to implement custom components, commands, and transitions.
:::

:::{grid-item-card} {fa}`square-root-variable;sd-mr-1` SearchSpace
:link: ../concepts/problem_and_ranking/search_space
:link-type: doc
Candidate {term}`representation <representation>`, services, and the FeatureEncoder boundary.
:::

:::{grid-item-card} {fa}`comment-dots;sd-mr-1` Feedback
:link: ../concepts/observation_and_state/feedback
:link-type: doc
Candidate IDs and the correspondence between observations, true values, and predictions.
:::

:::{grid-item-card} {fa}`database;sd-mr-1` OptimizationState
:link: ../concepts/observation_and_state/optimization_state
:link-type: doc
The observation published at each step and the values needed for inspection.
:::

::::

## Execution flow

`Optimizer.create_runtime()` copies and prepares the optimizer, fills omitted components, and returns a `Runtime`.
Each `step()` advances one proposal and evaluation cycle; `iterate()` yields every advancing observation, `run()` advances to termination, and `result()` returns a `Result`.
Between steps the commit point applies parameter writes, component replacements, controllers, and replacement transitions, then publishes any changed {term}`binding <binding>` version.

See [OptimizationState](../concepts/observation_and_state/optimization_state.md) and [Runtime](runtime.md) for state boundaries, and [SearchSpace](../concepts/problem_and_ranking/search_space.md) and [Feedback](../concepts/observation_and_state/feedback.md) for candidate-representation and observation boundaries.

## Extension paths

When you only need to swap the behavior of a built-in component, choose the corresponding extension page.
When you need a new contract behavior, component, search space, controller, or transition, see [Framework extensions](extensions.md).
See the [API reference](../api/index.md) for import paths for public types.

```{toctree}
:hidden:

component
runtime
extensions
```
