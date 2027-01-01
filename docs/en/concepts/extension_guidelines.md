---
primary_layer: cross
related_layers: [layer3, layer4]
page_type: guide
---

# Extension guidelines

This page covers lightweight swaps of existing components, custom components, runtime controllers, and callbacks.
Extensions fall into swapping existing components, implementing a component {term}`role <role>`, and extending the framework.

- To add a component within an existing role, see [Implement a custom Component](../tutorials/custom_components.md).
- To add a controller or replacement transition, see [Extend the framework](../framework/extensions.md).

Import-path rules are collected in [Canonical Imports](../api/imports.md).

## Choose an extension point

Choose the shallowest boundary that owns the behavior you want to change.
Move into the framework only when a new role or runtime behavior is required; implement swaps expressible by an existing role through the tutorial procedure.

| What you want to change | Main boundary | Concept | API reference |
|---|---|---|---|
| Change candidate generation or individual updates | `sl.algorithm.Algorithm` | [sl.algorithm.Algorithm](search_algorithms/algorithm.md) | [Algorithms](../api/algorithms.md) |
| Change crossover, mutation, or selection | Operator | [sl.crossover.Crossover](search_algorithms/crossover.md), [sl.mutation.Mutation](search_algorithms/mutation.md) | [Operators](../api/operators.md) |
| Change a prediction model or training data | `sl.surrogate.Surrogate`, `sl.surrogate.manager.SurrogateManager` | [sl.surrogate.Surrogate](surrogate_modeling/surrogate.md) | [Surrogate models](../api/surrogate.md) |
| Change candidate selection or evaluation order | `sl.strategy.OptimizationStrategy`, `sl.evaluation_planner.EvaluationPlanner` | [Strategy](execution_and_evaluation/strategies.md) | [Strategies](../api/strategies.md) |
| Connect an external library | Explicit Adapter or Evaluator | [Evaluation](execution_and_evaluation/evaluation.md) | [Evaluation](../api/evaluation.md) |
| Add candidate {term}`representations <representation>` or variable constraints | `SearchSpace` | [SearchSpace](problem_and_ranking/search_space.md) | [Space](../api/space.md) |
| Add a runtime decision rule | `sl.controller.Controller` | [Runtime](../framework/runtime.md) | [Execution reference](../api/execution.md) |
| Column writes or evaluations on replacement | `Transition` | [Runtime](../framework/runtime.md) | [Execution reference](../api/execution.md) |

Component base classes and role definitions are in `saealib.component`; runtime commands and handles are in `saealib.execution`; do not use private implementation modules as extension APIs.

`sl.algorithm.Algorithm`, `sl.strategy.OptimizationStrategy`, `sl.surrogate.Surrogate`, `sl.acquisition.AcquisitionFunction`, and `sl.surrogate.manager.SurrogateManager` each have a swappable role.
To implement custom search or prediction, subclass the relevant domain component and pass it to the `Optimizer` constructor, or replace it at runtime with `ReplaceComponent`.
To change only part of an existing component, use the following lightweight extension mechanisms.

## Selection hooks

Both selections take a trailing, keyword-only, required `comparator` they borrow for comparison, and an `rng` that defaults to the generator the run bound to the selection.
`sl.parent_selection.ParentSelection.select` and `sl.survivor_selection.SurvivorSelection.select` follow that rule; custom overrides declare it the same way.

```python
import saealib as sl


class MySelection(sl.parent_selection.ParentSelection):
    def select(
        self,
        population,
        n_pair,
        n_parents,
        rng=None,
        *,
        comparator: sl.comparator.Comparator,
    ):
        ...
```

A standalone call passes its own `rng`. `sl.parent_selection.Sequential` performs no comparison and draws nothing; it accepts both arguments and ignores them.

## Context-dependent hooks

Some hooks take context keyword arguments.
`sl.surrogate.training_set.TrainingSet.build` takes `(archive, population, candidate_x=None, *, comparator=None, feature_encoder=None)`, `sl.evaluation_planner.EvaluationPlanner.plan` takes `(candidates, acquisition)`, and `sl.acquisition.AcquisitionFunction.prepare` / `evaluate` take `rng` and their documented keyword-only arguments.
`sl.surrogate.manager.SurrogateManager.fit` and `predict` take `population`, `comparator`, and `feature_encoder` as keyword arguments.
Components read the counters of their optimization through `self.progress`.
Custom overrides declare the same names and keyword-only kinds; check the base-class signature before overriding, and a `progress` parameter on a role-method override, defaulted or not, is refused when the class is defined.
A class that defines `sl.surrogate.training_set.TrainingSet.build` also declares `target_kind`; see [sl.surrogate.training_set.TrainingSet](surrogate_modeling/training_set.md).
A class that defines `sl.surrogate.manager.SurrogateManager.predict` also declares `predicts` and `provides_uncertainty`; see [sl.surrogate.manager.SurrogateManager](surrogate_modeling/surrogate_manager.md).
A class that defines `sl.acquisition.AcquisitionFunction.evaluate` or `sl.acquisition.PointwiseAcquisition.score` also declares `accepts` and `requires_uncertainty`, and declares `quantities` when it reads a quantity other than `"objective"`; see [sl.acquisition.AcquisitionFunction](surrogate_modeling/acquisition_functions.md).

Hooks that stay pure computation — `sl.surrogate.Surrogate.fit`/`predict`, crossover/mutation bodies, `sl.comparator.Comparator`, `sl.decomposition.Decomposition`, `Variable` — take no context argument.

## with_post / with_post_fit

[sl.crossover.Crossover](search_algorithms/crossover.md)/[sl.mutation.Mutation](search_algorithms/mutation.md)'s `with_post(fn)` and [sl.surrogate.Surrogate](surrogate_modeling/surrogate.md)'s `with_post_fit(fn)` add post-processing to an existing instance without subclassing.
They don't modify the original instance — they return a copy with the hook added.

Typical uses are adding a repair function to `sl.crossover.Crossover`/`sl.mutation.Mutation`, or post-fit processing on `sl.surrogate.Surrogate`.
Each component page's "Extension hooks" section has concrete examples per component.

## Controllers and runtime commands

Use a `sl.controller.Controller` when a step needs to decide a parameter write or component replacement from the published {term}`observation <observation>`.
`sl.controller.Controller.decide(state)` runs once per committed step and returns `SetParameter(position, name, value)` or `ReplaceComponent(position, component, transition=None)` commands. Register it with `runtime.add_controller(controller)`.
{term}`Positions <position>` are shown by `Optimizer.describe()`, for example `"strategy.algorithm.crossover"`.

Use `runtime.request(SetParameter(...))` or `runtime.request(ReplaceComponent(...))` for a one-off change, or `component.pending.name = value` for a {term}`pending value <pending>`.
A replacement transition can stage population, archive, and Pareto-archive columns and request true evaluations with `EvaluateRows`.
When the replaced algorithm is a `sl.algorithm.PSO`, a particle without a value is handed over as its personal best after the transition; a row the transition evaluated keeps its new value.

```python
import saealib as sl

problem = sl.Problem(
    lambda x: float(sum(v * v for v in x)),
    dim=2,
    n_obj=1,
    direction=[-1.0],
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(12))
with optimizer.create_runtime(seed=0) as runtime:
    runtime.step()
    runtime.request(sl.ReplaceComponent("strategy.algorithm", sl.algorithm.PSO()))
    while runtime.step() is not sl.execution.step_status.StepStatus.FINISHED:
        pass
```

## CallbackManager

[CallbackManager](observation_and_state/callbacks.md) is an observation mechanism that calls handlers when events fire.
Event fields such as `candidates` are for observation; reassigning them does not change the run's inputs.
Choose `with_post()` / `with_post_fit()` for {term}`data-flow <flow>` post-processing, a `sl.controller.Controller` or `runtime.request()` for configuration changes, and a `Transition` for replacement-time column or evaluation work.

Callbacks are observation-only; handlers cannot return runtime commands.
Register callbacks on `runtime.callbacks` before or during a run.
A callback that raises propagates to the caller, and an observer notification such as `ConfigurationCommittedEvent` cannot veto the {term}`publication <publication>` already made.
After a publication, the later handlers of the same event and the remaining events of that publication still run before the first exception is re-raised, with later failures attached as notes; a handler that closes stops the remaining handlers and events.
Events sent before publication and role-method errors keep fail-fast behavior.

## Registry

`saealib.registry` is a mechanism for constructing an actual instance from a name (string) or a spec (`{"type": "Name", "params": {...}}`).
Built-in components use their public module-qualified names, such as `crossover.Uniform` or `surrogate.manager.Local`; the module of a built-in name is imported on first lookup. Errors, warnings, diagnostics, and other messages name built-in components by the same path, and keep the class name of a custom component. Custom components registered with `@register()` use their class name, or the name passed to `register(name=...)`.
Where `with_post`/`sl.controller.Controller`/`CallbackManager` are mechanisms for changing behavior during a run, Registry serves a different purpose: assembling components from strings or a config file.
Use it in situations that don't directly import classes, such as configuration-based construction via preset YAML or a preset passed to `minimize`.

**`register(name=None)`** (decorator): Registers a class or function with the registry.
Adding `@register()` to a custom `sl.algorithm.Algorithm`/`sl.surrogate.Surrogate` subclass lets it be referenced by its class name.
A name that another class holds raises `ValidationError`. Defining the same class again, for example by running a notebook cell twice, replaces the entry.

```python
import saealib as sl


@sl.register()
class MyCustomSurrogate(sl.surrogate.Surrogate):
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, train_x, train_y):
        raise NotImplementedError

    def predict(self, test_x):
        raise NotImplementedError
```

`get`, `build`, and `to_spec` are not exposed at the top level; use `sl.registry.get`, `sl.registry.build`, and `sl.registry.to_spec`.

**`get(name)`**: Resolves a registered name, a built-in public module-qualified name, or, if unregistered, a dotted path in `"module.submodule.ClassName"` form.

**`build(spec)`**: Recursively builds a spec into an actual instance.
If a value inside the spec is itself a nested spec, it is built recursively.
The form `{"callable": "dotted.path"}` resolves a function or built-in function itself (without calling it).

**`to_spec(obj)`**: The inverse of `build()`.
It reflects the constructor signature, reads same-named attributes, and recursively serializes them into a spec.
Classes with a `_registry_spec` attribute (such as `sl.termination.TerminationCondition`) return that attribute instead of generic reflection.
This is the path `save_preset()` uses.
For an `Optimizer`, `to_spec()` and `save_preset()` write the shared start values (never running values), preserving tuples and array dtypes and shapes through YAML; arrays of `longdouble` or `clongdouble` dtype are refused with `ConfigurationError` (`shared_values_not_serializable`). A subclass with its own constructor and shared values runs it once more on the written arguments and is refused with `shared_values_not_serializable` when it does not give back the same shared values; the check is skipped when `shared` is empty or an argument that could not be written is among the arguments (supply the missing argument with `fill`, keyed by the marker's position), so arguments changed after construction can give other shared values after loading.
Saved preset YAML documents use `schema_version: 4`, and schema version 4 documents are used as written. `load_preset()`, `minimize()`, `maximize()`, and `Optimizer.from_problem_file(..., preset=...)` read saved schema versions 1 to 3 (an omitted version is read as 1) and replace earlier component names from the migration table once at the read boundary before validation; the `feedback_builder` key is renamed to `feedback` only on the strategy constructors that renamed that parameter, and registered custom components keep their own names and parameters. Unqualified names are converted only for the 62 short names registered in the baseline, and those names remain reserved for the built-in components. Only names are repaired: a changed argument or behaviour still raises its normal error. Random streams are derived from component positions, so custom feedback that draws random numbers can produce different values for the same seed after moving from `strategy.feedback_builder` to `strategy.feedback`. Saving a preset always writes schema version 4.

Experiment configuration YAML and HDF5 trial metadata convert the earlier `history_channels` key to `record` when read and refuse documents containing both keys; trial `meta.json` files are written with `record` but are not read or converted by the library. `Configuration.to_spec()` and `registry.to_spec()` produce unversioned standalone exports; `build_from_spec()`, `registry.build()`, and `registry.get()` do not convert earlier names and instead raise `ValidationError` with migration guidance when the earlier name is known.

```python
import saealib as sl

obj = sl.registry.build({"type": "MyCustomSurrogate", "params": {"alpha": 2.0}})
sl.registry.get("MyCustomSurrogate")  # -> the MyCustomSurrogate class
sl.registry.to_spec(obj)  # -> {"type": "MyCustomSurrogate", "params": {"alpha": 2.0}}
```

## Which mechanism to use

| What you want to do | Mechanism to use |
|---|---|
| Just add post-processing to an existing operator or surrogate | `with_post` / `with_post_fit` |
| Change a parameter or component from the published observation | `sl.controller.Controller`, `runtime.request`, or `pending` |
| Add column writes or evaluations to a replacement | `Transition` on `ReplaceComponent` |
| External observation, logging, or conditional decisions | `CallbackManager` |
| Assemble from a config file or preset | `Registry` |

## Related components

- [sl.crossover.Crossover](search_algorithms/crossover.md) / [sl.mutation.Mutation](search_algorithms/mutation.md) / [sl.surrogate.Surrogate](surrogate_modeling/surrogate.md): Components with `with_post`-style hooks
- [CallbackManager](observation_and_state/callbacks.md): The event list and observation mechanism
- [strategies](execution_and_evaluation/strategies.md): Proposal and apply-results roles
- [Runtime](../framework/runtime.md): {term}`Commit point <commit point>`, controllers, and transitions

## References

- {py:func}`saealib.register`
- {py:class}`sl.controller.Controller`
- {py:class}`saealib.transition.Transition`
