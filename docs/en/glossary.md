---
primary_layer: cross
related_layers: []
page_type: reference
---

# Glossary

This glossary is incomplete and grows during the 0.2.0 beta releases.
It lists words that have a meaning specific to saealib; general optimization and Python terms are not included.

## Words for users

```{glossary}
commit point
    The moment at the start of a step when pending changes and runtime commands are applied together. A `SetParameter` request or a pending write takes effect at the next commit point.

pending
    The view on a bound component that holds a change for the next commit point instead of writing it immediately. `component.pending.name = value` requests the change, and `del component.pending.name` cancels it.

position
    The typed dotted path that names a place in the component tree. `sl.core.Position` represents a position, and `Optimizer.describe()` shows positions such as `"strategy.algorithm"`.

role
    The named method contract that a component kind carries, such as crossover, mutation, or strategy, together with the methods and parameters its base class defines. `sl.component.Role` is the public role type, and `sl.crossover.Crossover` carries the crossover role.

observation
    The read-only `OptimizationState` published after a commit point or at the end of a run. `sl.Runtime.iterate()` yields one observation for every advancing publication.

feedback
    The values delivered to a strategy's `apply_results()` or an algorithm's `tell()` from true evaluations and predictions. `feedback=` selects a `sl.feedback.FeedbackBuilder`, such as `sl.feedback.TrueOnly`.

publication
    Making the result of a step visible as an observation after its commit point. `sl.core.OptimizationState` is built once per publication and keeps its own frozen views.

collection
    The population and named archives that make up the state of an optimization and are exposed through read-only views. `state.population`, `state.archive`, and `state.pareto_archive` are the published collections of an observation.

named archive
    One of the archives an optimization exposes through `self.archives` and `sl.core.OptimizationState.archives`: the library archives `main`, `pareto`, and `evaluations`, plus method archives declared by components. Components declare `archives.<name>` in `reads` and `writes`; library archives are read-only to them.

method archive
    A named archive owned by the components that declare it. It starts empty, holds copied rows and `objective_source`, and a component replaces it as a whole with `self.archives[name] = rows`.

propose
    To choose the candidates and evaluation plan for the next step. `sl.strategy.OptimizationStrategy.propose()` returns a `Proposal`, and `apply_results()` receives the resulting `ProposalResults`.

fidelity
    The accuracy level of an evaluation request, such as a low or high fidelity evaluation. Evaluation requests carry `fidelity`, and `sl.evaluation_planner.Fidelity` is refused in this beta.

representation
    The way a candidate solution is encoded in its search space, such as a vector, permutation, sequence, or object. `SearchSpace.representation` describes it, and `sl.space.SearchSpace` exposes the representation of a problem's space.

genome
    The value that represents one candidate solution inside a population or batch. `sl.initializer.Genome` samples genomes with `Problem.space.sample()`, and `GenomeBatch` implementations include `DenseVectorBatch` and `PermutationBatch`.

boundary
    The wrapper around a role-method call where the runtime observes reads, writes, events, and rollback. `sl.core.RoleCallEvent` is delivered at the role boundary.

binding
    Linking a component to the problem, random stream, progress, shared values, and archives of a run. `sl.component.standalone()` binds a component and its children for a block outside a run.

shared value
    A named value that components of one optimization read and write through `self.shared[name]`. Start values are passed with `sl.Optimizer(shared=...)` or `standalone(..., shared=...)`, and components declare dotted `shared.<name>` names in `reads` and `writes`.

provenance
    The record of whether a value or component setting came from the user or from a framework default. `sl.Optimizer.describe()` and `diagnose()` report framework-default provenance.

fingerprint
    A digest of a component's configuration or state used to compare versions across steps and saved settings. `sl.core.Configuration.fingerprint()` changes when a captured value changes.

predicted quantity
    One named prediction produced by a surrogate, such as an objective, constraint, or score. A `sl.SurrogatePrediction` holds `sl.PredictedQuantity` values in its `quantities` mapping, and `select_quantity()` selects one quantity.

history table
    One named table in a history container that stores recorded rows for a kind of execution data, such as `summary`, `front`, or `evaluation`. `record=` selects history tables, and `sl.execution.History.table()` reads one of them.

length scale
    The positive distance scale of one input feature in a kernel covariance model. `sl.surrogate.Kriging(length_scale=...)` learns one scale per feature by default, or accepts one fixed scale for every feature or one fixed scale per feature; its `length_scales` attribute exposes a defensive copy of the active values after a fit. Through a manager the scale counts in the variables scaled to `[0, 1]`, while a direct `fit()` counts in the raw input units.

nugget
    The observation-noise term added to the diagonal of the training covariance of a Gaussian process. `sl.surrogate.Kriging(nugget=...)` uses a finite nonnegative value and refuses a singular training covariance when the nugget is zero.

reference vector
    A nonnegative unit direction vector with a positive norm that partitions objective space in reference-vector-guided selection. `sl.survivor_selection.RVEA(reference_points=...)` keeps the configured directions fixed and associates each translated objective vector with the reference direction of smallest acute angle; multiply the reference points by objective ranges when objective scales differ.

angle-penalized distance
    The scalar that combines convergence distance and angular diversity in reference-vector-guided selection, `(1 + penalty) * ||f'||`, where the penalty grows with the angle to the associated reference vector. `sl.survivor_selection.RVEA` selects one feasible candidate with minimum angle-penalized distance per non-empty niche, or the candidate with minimum constraint violation when the niche has no feasible candidate.

prediction channel
    Renamed to {term}`predicted quantity`.

history channel
    Renamed to {term}`history table`.
```

## Words for development

```{glossary}
trial
    One attempt to advance a step; changes managed by the runtime are rolled back when a trial fails, and the next trial starts from the published state. Handled in `src/saealib/execution/_step_execution.py`.

journal
    The backup of attribute writes used to undo a failed role call or trial. `_TrialJournal` records restores for pending writes in `src/saealib/component/_bindings.py`.

cursor
    The position up to which a trial has applied delivered evaluation results for one plan. `_Cursor` tracks the consumed results and recorded rows in `src/saealib/execution/_step_execution.py`.

preparation
    The checks and diagnostics run before a run starts to validate a component tree and its configuration. `sl.Optimizer.validate()` and `diagnose()` report preparation findings from `src/saealib/execution/preparation/__init__.py`.

delivery
    Passing evaluation results from the evaluation record to components, archives, observations, and callbacks. The delivery path in `src/saealib/execution/_event_delivery.py` sends callback events, and committed results are applied during publication.

flow
    The computed map of which values reach each component of an optimization. Preparation checks compare the flow with each component's declarations in `src/saealib/execution/preparation/_flow.py`.

evaluation record
    The internal store that issues true evaluation requests, tracks their state and charges, and records delivered results. `src/saealib/execution/_true_evaluations.py` owns request IDs, submission state, and delivered results.

step execution
    The runtime loop that advances one root optimization node one step at a time, including trial rollback and publication. `src/saealib/execution/_step_execution.py` holds the runtime used by a run.

nested optimization
    A short-lived inner optimization copied from a template by `branch()` or `solve()`. `src/saealib/execution/_nested_optimization.py` creates and closes nested optimization copies.

violation values
    Constraint violation magnitudes computed from raw constraint values and aggregated into the violation amount. `aggregate_violations` and `rederive_collection_cv` compute violation values in `src/saealib/execution/_violation_values.py`.
```
