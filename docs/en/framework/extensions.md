---
primary_layer: layer4
related_layers: [layer3]
page_type: guide
---

# Extend the framework

Extend a run by implementing a component {term}`role <role>`, a controller, or a transition rather than by changing the runtime.
This page lists the extension targets and the checks each needs.

## Extension targets

| Target | Role | Public API |
|---|---|---|
| Search algorithm | Generate candidates and update the working population | `sl.algorithm.Algorithm.ask()` / `sl.algorithm.Algorithm.tell()` |
| Optimization strategy | {term}`Propose <propose>` candidates, evaluation plans, and {term}`feedback <feedback>` handling | `sl.strategy.OptimizationStrategy.propose()` / `apply_results()` |
| Initializer | Produce step-0 candidate rows | `sl.initializer.Initializer.initial_candidates()` |
| Surrogate / manager / acquisition | Predict and score candidates | `sl.surrogate.Surrogate`, `sl.surrogate.manager.SurrogateManager`, `sl.acquisition.AcquisitionFunction` |
| Operator | Crossover, mutation, selection, repair, or duplicate elimination | `sl.crossover.Crossover`, `sl.mutation.Mutation`, `sl.parent_selection.ParentSelection`, `sl.survivor_selection.SurvivorSelection` |
| Evaluator | Evaluate a batch of candidates | `sl.evaluator.Evaluator.evaluate_batch()` |
| Comparator | Rank a population or compare two points | `sl.comparator.Comparator` |
| Controller | Decide committed-step parameter or component changes | `sl.controller.Controller.decide()` |
| Transition | Run work and stage columns at a replacement {term}`commit point <commit point>` | `Transition.apply()` |
| SearchSpace | Provide {term}`genome <genome>` {term}`representation <representation>` and services | `SearchSpace` |

For each target, start with its concept page and the corresponding API reference under [API reference](../api/index.md).
For concrete component examples, see [Add a custom component to an existing contract](../tutorials/custom_components.md).

## Component rules

A component subclasses `Component` and keeps configuration in ordinary attributes.
`rng` and `problem` are supplied by the bound run and cannot be assigned or declared.
A setting that may change during a run must be declared with `@runtime_parameters(...)`; a multi-value update uses `@updates(...)`.
Return a new `Proposal` from `sl.strategy.OptimizationStrategy.propose()` and return the next `Population` from `sl.strategy.OptimizationStrategy.apply_results()` or `sl.algorithm.Algorithm.tell()`, leaving the given populations and arrays unchanged.
Do not keep a reference to a published {term}`collection <collection>` across steps: use the working collection passed to the role method.

## Controllers and transitions

A `sl.controller.Controller.decide(state)` runs once per committed step and returns commands such as `SetParameter(position, name, value)` or `ReplaceComponent(position, component, transition)`.
Use {term}`positions <position>` shown by `Optimizer.describe()`, such as `"strategy.algorithm.crossover"`.

A `Transition.apply(tctx)` can stage column additions or drops on `tctx.population`, `tctx.archive`, and `tctx.pareto_archive` with `add_columns()` / `drop_columns()`, and can yield `EvaluateRows(candidate_ids)` to evaluate population rows at the commit point.
The runtime returns an `EvaluatedRows` into the generator.
Use `Transition.from_function(fn)` for a plain function and `Chain(*parts)` or `chain(*parts)` to combine transitions.

## Verification checklist

For every extension, verify at least the following:

- The component inherits the right base class and preserves the role method signature, including required keyword arguments.
- Runtime changes use `pending`, `runtime.request`, or a controller; direct external writes are refused while bound.
- The component returns the documented shapes and does not mutate published collections.
- A replacement transition stages required columns and leaves a rejected change published as it was.
- Iteration, asynchronous evaluation, and `Runtime` context closing leave no open resources.
- Public imports come from the root package or a public namespace, not a private `_` module.
