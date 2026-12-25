# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Constraint rules**: `ConstraintRule` child components decide comparator tiers and comparison values. Built-ins are `FeasibilityFirst(eps_cv=0.0)` (default), `Penalty(weight=10.0)`, and `StochasticRanking(pf=0.45)`; rules can add value columns to the right of the objectives (smaller-better, supported by Pareto, NSGA2, and SPEA2 comparators and refused with a named error elsewhere). A custom comparator opts in to extra columns with the public class attribute `accepts_extra_values = True` (default `False`).
- **Candidate repair**: `Repair` is a component role (`repair(x, *, constraints, lb, ub)`), built-ins are `BoundReflect`, `BoundReinit`, and `GradientRepair(max_iter=1, epsilon=1e-6)`. `Optimizer(repair=)`, `minimize(repair=)`, and `maximize(repair=)` accept one part or a sequence; parts run in order and are followed by shared bounds clipping and rounding. GA, PSO, pymoo, and DEAP share this path, and non-vector genomes refuse `repair=` at preparation. `Problem.repair` now clips to the bounds for a problem made with `space=` only. `BoundReflect` and `BoundReinit` return in-bounds values bit for bit; `BoundReflect` reflects at the finite bound when the other is infinite, and `BoundReinit` refuses out-of-bounds values with an infinite bound.
- **`in_bounds` archive column**: the runtime marks every row of the main archive as inside or outside the bounds of the problem. Surrogates train on all rows; the initial population, the Pareto archive, `Result`, the history's `best_f`, built-in acquisition incumbents, and generation logs use only rows inside. Experiment archive tables include the column. Outside rows raise one `RuntimeWarning` for the initial rows and one for rows that enter during a run.
- **`Result.feasible`**: tells whether the solutions in `Result.x`/`Result.f` satisfy every constraint within its own tolerance. When it is `False`, they are the evaluated solutions with the minimum `cv`.
- **`runtime_parameters` at the top level**: `from saealib import runtime_parameters` declares the parameters of a custom component that may change during a run.
- **Violation aggregation**: `ViolationAggregator` is a component role with `aggregate(violations, x, g)`; plain functions with the same three arguments are accepted. `Optimizer(violation_aggregator=)`, `minimize(violation_aggregator=)`, and `maximize(violation_aggregator=)` configure it, defaulting to the sum. The runtime derives `cv` from raw `g` in one place for every evaluation path; aggregator inputs are read-only, positive infinity is a valid aggregate, and NaN, negative values, and wrong shapes are refused. Replacing an aggregator or retuning it or its children at a commit point waits for in-flight evaluations, then re-derives stored `cv` (population and archive true-evaluation rows, PSO personal bests recorded as coming from true evaluations, and a Pareto archive rebuilt by its insertion rule; predicted rows and predicted personal bests keep theirs) without evaluations; its child components are bound before the call. A commit point cannot both change the aggregator and run a transition that requests evaluations, and a rejected aggregator change restores every parameter write of that commit point.
- **Constructor-based `Optimizer` and `Runtime` API**: `Optimizer(problem, *, strategy=..., algorithm=..., surrogate=..., acquisition=..., initializer=..., termination=..., comparator=None)` accepts components directly, and `Optimizer.create_runtime(seed=..., evaluator=..., history_channels=..., on_rejection=...)` prepares a `Runtime` exposing `step()`, `iterate()`, `run()`, `result()`, `request()`, `add_controller()`, `callbacks`, and `histories`. `minimize()` and `maximize()` build this configuration and return a `Result`.
- **Component and role model**: components subclass `saealib.component.Component` with run-bound `rng`, `problem`, and `pending` attributes; declared `runtime_parameters`/`updates`; role methods for algorithms, strategies, initializers, surrogates, acquisition functions, evaluators, comparators, and planners; and inspectors `Optimizer.validate()`, `Optimizer.diagnose()`, and `Optimizer.describe()`.
- **Strategy and algorithm roles**: `Algorithm.ask(population, archive, *, n_offspring, comparator)` and `tell(population, offspring, feedback, *, comparator)`, `OptimizationStrategy.propose()`/`apply_results()`, `Initializer.initial_candidates(population, archive, *, progress, limit)`, `EvaluationPlanner`, and feedback builders (`TrueOnlyFeedback`, `PredictedFeedback`, `MixedFeedback`, `NoFeedback`, `ComparatorWorstFallback`). Built-in strategies are `DirectStrategy`, `SteadyStateStrategy`, `IndividualBasedStrategy`, `PreSelectionStrategy`, and `GenerationBasedStrategy`.
- **Runtime changes at commit points**: `SetParameter`, `ReplaceComponent`, `ReplaceInPopulation`, `Transition`, `TransitionContext`, `Chain`, `chain`, `EvaluateRequest`, `EvaluationOutcome`, `StagedColumns`, and controllers `FixedSchedule`, `ThresholdController`, `SmoothedController`, `StagnationController`, and `EpsilonSchedule`. `pending` views hold changes for the next commit point, and `ConfigurationCommittedEvent` reports published binding versions.
- **Evaluators and asynchronous evaluation**: `saealib.evaluators` provides `SerialEvaluator`, `JoblibEvaluator`, `AsyncEvaluator`, `EvaluationAdapter`, `EvaluationRequest`, `EvaluationResult`, `EvaluationLimits`, `EvaluationErrorInfo`, `EvaluationStatus`, `EvaluationUpdate`, `EvaluationHandle`, and `PendingEvaluation`, with lifecycle methods for custom backends and asynchronous refill strategies.
- **Planning, history, and results**: `saealib.planning` provides `EvaluateAll`, `TopKEvaluation`, `RatioEvaluation`, `RepeatedEvaluation`, `FidelityEvaluation`, `FidelityPromotion`, `ReplicateSummary`, `aggregate_replicates`, and `EvaluationPlan`. `Result.best()` and `Result.front()` accept a criterion, and History records summary, front, population, decision, and evaluation channels including `g`, `noise`, and `origin_kind`.
- **Callbacks and diagnostics**: `CallbackManager` events include `PostEvaluationRequestEvent`, `ConfigurationCommittedEvent`, `RoleCallEvent`, and `ConfigurationChange`; preparation findings are structured `Diagnostic` values with `Severity`, path, and resolutions.
- **External-library adapters**: pymoo and DEAP adapters cover crossover, mutation, algorithms, and problems. `PymooAlgorithm` and `DeapGenerateUpdateAlgorithm` rebuild reinserted engines from construction-time copies, validate Pymoo population size at commit points, and honor `allow_partial_tell`.
- **Public package layout and presets**: root exports and public subpackages (`saealib.acquisition`, `saealib.algorithms`, `saealib.benchmarks`, `saealib.callback`, `saealib.comparators`, `saealib.component`, `saealib.controllers`, `saealib.crossover`, `saealib.evaluators`, `saealib.execution`, `saealib.feedback`, `saealib.indicators`, `saealib.initializers`, `saealib.mutation`, `saealib.planning`, `saealib.population`, `saealib.problem`, `saealib.repair`, `saealib.selection`, `saealib.space`, `saealib.strategies`, `saealib.surrogate`, `saealib.termination`, `saealib.variables`) provide the public surface; `save_preset`/`load_preset` and registry specs cover nested components.
- **`TrainingSet.target_kind`** declares what a training set hands to the surrogate: `"objective"`, `"score"` for labels or ranks where larger is better, or `"constraint"`. The predictions of a set that declares `"score"` are read as labels with any surrogate. The bundled sets declare theirs; `ArchiveObjectiveSet` and `KNNObjectiveSet` count as `"score"` with a `ComparisonSurrogate`, and a `"objective"` set in a subclass or on the instance is kept.
- **`ReplacementRejectedError.commands`**: the commands of the refused commit point with the objects the caller passed. A write through `pending` appears as the command with the same meaning, so the list can be corrected and requested again.

### Changed

- **Initial candidates and stored rows** (breaking): initial candidates without `f` are repaired once (`repair=`, then bounds and variable types) before evaluation. Stored rows with `f` raise `ValidationError` before any evaluation when a value does not fit its variable type, when `g` is missing on a constrained problem, or when no row lies inside the bounds and none is left to evaluate. Rows an initializer writes into the archive are checked the same way. Evaluated duplicates fill an initial population that rounding would leave short.
- **Replicates of initial candidates** (breaking): with `RepeatedEvaluation(k)` the initial candidates are also evaluated `k` times and charged for each; the initial budget check counts them, and a hard budget smaller than `k` is refused.
- **Replicated requests are split** over their candidates by `max_pending` and `max_reserved_fe` like other requests, in every step. Each part keeps all replicates.
- **Comparator contract**: `Comparator` now applies a `constraint_rule` child once per population in its base `sort_population` and `compare_population`, caches one ranking object holding the tiers, values, and per-tier rows, group, and order, and built-in comparators implement `order(group)` and `compare(group, idx_a, idx_b)` instead of a value-only `compare`. The base cache key includes the comparator's attributes and rule, so changing an attribute or rule parameter invalidates the ranking; `accepts_extra_values` defaults to `False`. SPEA2 computes fitness from tier values and writes `spea2_fitness` in `prepare_population`, and compares non-finite objective rows by dominance; PSO stores `pbest_g` beside `pbest_cv` and `pbest_source` beside the personal best's objective origin, and compares new rows followed by personal bests once. Pairwise training data applies the rule once to the source rows, decides different tiers by tier, and compares two rows of one tier as a two-row group; reference-point data chooses `sort_population(ref_source)[0]` as the reference row and labels archive rows against it the same way. Fast pairwise labels are used only when the comparator keeps the built-in `compare`, `order`, and `compare_population` methods and every compared value is finite; otherwise the pair loop runs. Merging island archives keeps `cv` only for the same aggregator object and otherwise warns that the default sum is used.
- **Constraint relaxation and feasibility**: `eps_cv` now belongs to the comparator's `constraint_rule` (`FeasibilityFirst(eps_cv=0.0)` by default), and `EpsilonSchedule` writes `schedule(gen)` to `comparator.constraint_rule.eps_cv` at commit points; `Result` narrows a supplied criterion to the rows with the smallest rule tier instead of reading `criterion.eps_cv`. `EpsilonSchedule` refuses a rule that does not declare `eps_cv`. Feasibility reported by `Result`'s default criterion, history, training sets, and `ParetoArchive` comes from the constraint definitions after their own tolerances; equality tolerance defaults to `1e-4`, and a NaN or negative violation from a user-defined constraint counts as infeasible. `Penalty(0)` leaves infinite `cv` as no penalty instead of producing NaN.
- **Component hook signatures**: selection methods take a keyword-only `comparator`; `TrainingSet.build`, `SurrogateManager.fit`/`predict`, `AcquisitionFunction.prepare`/`evaluate`, and `FeedbackBuilder.build` take their documented keyword arguments including `progress` or comparator/population where applicable; `SurrogatePrediction` carries named `PredictionChannel` values with `objective()` as the single-objective constructor.
- **Checkpoint status**: the current runtime does not support saving or resuming a run; `CheckpointCallback` raises `ConfigurationError`, and `OptimizationState` has no save/load methods.
- **Result and archive semantics**: multi-objective `Result.x`/`Result.f` and `minimize()`/`maximize()` use the default criterion recomputed from the main archive; `ParetoArchive` uses constraint-based feasibility and can differ from the result front under a different dominance rule.
- **Population columns**: `Population.add_columns()` and `drop_columns()` change schemas between steps, reject reserved columns, and invalidate caches and live `Individual` views.
- **`ProblemView` objective and constraint access**: direct `evaluate`, `evaluate_batch`, and `func` access through a `ProblemView` raises `AttributeError` naming the counted `self.solve(...)` default-evaluator route from an active component role, sharing the count via `problem=self.problem` with a condition such as `max_gen` or using `problem=self.problem.derive()` for the child's own `max_fe`; `constraints` are read-only references that keep values, violations, gradients, custom members, and `isinstance` checks; `copy` and `deepcopy` of a reference return the reference itself, while special methods, equality between two reads, and pickling are not supported. The held `Problem`, `source`/derived problems, and indirect calls inside user methods are not protected.
- **Reproducibility**: the documentation now states when the same seed reproduces a run, including asynchronous runs, and which random generator an explicit component `seed`, the `rng` of `ParEGOAcquisition`/`EHVIAcquisition`, and the `seed` of a wrapped pymoo engine affect.
- **Raw evaluation and derived `cv`** (breaking): evaluators return raw `f` and `g`; `EvaluationResult` no longer has `cv`, and the runtime derives `cv` with the selected violation aggregator. `Problem.evaluate` returns the raw objective and `Problem.evaluate_constraints` returns raw `g`. `minimize` and `maximize` accept `comparator=`, `repair=`, and `violation_aggregator=`; presets, branch/solve copies, islands positions (`islands[0].repair` and so on), `SetParameter`, and `ReplaceComponent` support the new positions.
- **Constraint handler classes and `Problem` constraint arguments removed** (breaking): `ConstraintHandler`, `StaticToleranceHandler`, `EpsilonConstraintHandler`, and `GradientRepairHandler` are deleted, including their roles, exports, and spec support. Passing any removed `Problem` argument raises `ValidationError` naming its replacement and call; there is no compatibility branch. See the Removed section for the before-and-after table.
- **`create_runtime()` refuses configurations with errors** (breaking): a configuration for which `Optimizer.validate()` reports an ERROR raises `ConfigurationError` with every such error before any evaluation. The operators of `GA` and `GenomeGA` and the parts of the surrogate managers are checked against the role of their place. `solve()` and `branch()` run the same checks. The slots of `Optimizer`, the bundled strategies, `GA`, `GenomeGA`, and the surrogate managers that take one component refuse a container of components and an object that is not a component. A strategy of your own can hold several components in one slot; each needs the role of the slot. A class that inherits from `Component` directly has no role: inherit from the base class of the role, for example `Mutation`, to use it at such a place. Warnings do not refuse a run.
- **Replacements are copied for the run** (breaking): `ReplaceComponent` and `pending` place a copy, so the object passed in keeps no state of the run and can be used in several runs. Read the placed component from `runtime.optimizer`. Requesting the same object again keeps its copy; this includes the components inside it. A request with an object that was edited after the run copied it is refused: write the value with `SetParameter`, or pass a new object. A component that cannot be copied is refused.
- **Changes during a run get the checks of `create_runtime()`**: this includes what the strategy, planner, and feedback builder need from the surrogate. An attribute without a declared role refuses `None`, an empty container, and a component of another role. Checks that depend on parameter values see the values written in the same commit point.
- **Refused changes leave the queue** (breaking): with `on_rejection="stop"` the next `step()` continues with the published configuration. `ReplacementRejectedError` and the warning of `"continue"` list all reasons that can be determined together. A `ConfigurationError` raised while parameter values are applied is a refusal that leaves the run usable and restores the random generators of the components. A change that waits for a running evaluation stays queued.
- **Requests without effect are refused**: `request()` and `pending` raise `ConfigurationError` after the run has finished, and for the initializer and its parameters after step 0.
- **Unknown metric names in `SmoothedController`** raise `ValidationError`.
- **Custom training sets declare `target_kind`** (breaking): a class that defines `build()` without it raises `ConfigurationError` when it is defined, also when its base class declares one. Add `target_kind = "objective"` to the class when `train_y` holds objective values, `target_kind = "score"` for labels or ranks where larger is better, or `target_kind = "constraint"` for constraint values. A subclass that leaves `build()` alone inherits the value. A class that takes `build()` and `target_kind` from two different sets declares its own. An abstract class may leave the declaration to its first concrete subclass. Properties, values set on an instance, dataclass fields, and a `build()` assigned later are checked by `create_runtime()` and at a change during a run instead.
- **Labels, ranks, and constraint values where objective values are needed** (breaking): `create_runtime()` and changes during a run refuse them for `GenerationBasedStrategy` with `gen_ctrl > 0`, `PredictedFeedback`, and the acquisitions that compare predictions with the archive (`ExpectedImprovement`, `BatchExpectedImprovement`, `EHVIAcquisition`, `SMSEGOAcquisition`, `ParEGOAcquisition`). Constraint values are also refused for `MeanPrediction` (including as the default), `CORSDistance`, and `LowerConfidenceBound`, which follow the direction of the objectives. Nested `CompositeAcquisition`s are checked against the channel each part reads, and subclasses that still use the built-in comparison are refused too. The message names a combination that works.
- **Acquisition functions inside nested `CompositeAcquisition`s are checked for uncertainty and channel names** (breaking): `create_runtime()` and changes during a run refuse an acquisition function that needs uncertainty estimates its channel does not have, and an inner composite that asks for a channel other than `"objective"`, the only one it gets.
- **Custom acquisition functions declare `reads` and `requires_uncertainty`** (breaking): a class that defines `evaluate()` or `score()` without them raises `ConfigurationError` when it is defined, also when its base class declares them. Add `reads = ("objective",)`, `("score",)` for labels or ranks, `("constraint",)`, several of them, or `()` when the prediction is not read, and `requires_uncertainty = True` or `False`. A subclass that leaves both methods alone inherits the values. `create_runtime()` and changes during a run refuse predictions of a kind that is not read, now also for custom acquisition functions.
- **`channel` of an acquisition function** names the prediction channel it reads (default `"objective"`; `WinRateAcquisition` has `"win_rate"`). An acquisition function whose channel the surrogate manager is known not to provide is refused at the start instead of failing after the initial evaluations, for example `MeanPrediction` with `PairwiseSurrogateManager`. Set `channel = "win_rate"` in your own that reads the win rate.
- **Surrogate managers with their own `predict()` declare `predicts` and `provides_uncertainty`** (breaking): a class that defines `predict()` without them raises `ConfigurationError` when it is defined, also when it inherits from a built-in manager. Set `predicts` to `"objective"`, `"score"`, `"constraint"`, `"training_set"` for the kind of the training set, or a mapping from channel names to these, and `provides_uncertainty` to `True`, `False`, or such a mapping. Both accept `"unknown"`; with `predicts = "unknown"` every returned channel states its kind, as in `PredictionChannel(value, kind="score")`, and one without it is refused before it is scored. A manager that leaves `predict()` alone needs nothing. The predictions of a declared manager are checked against the acquisition function, strategy, and feedback builder like those of the built-in managers, and the built-in strategies no longer store its labels and constraint values as objective values.
- **`IndividualBasedStrategy` with labels, ranks, or constraint values and an algorithm that needs every candidate** (`PymooAlgorithm`, `DeapGenerateUpdateAlgorithm`) is refused when some candidates would not be evaluated: at the start when the configuration already shows it, otherwise before the candidates of that generation are evaluated. An explicit `evaluation_planner` takes precedence over `evaluation_ratio`. Evaluate all, pass `allow_partial_tell=True`, or use `ComparatorWorstFallback()`.
- **`weights` of `MeanPrediction`, `CORSDistance`, and `MaxUncertainty` is the importance of each objective** (breaking): the score is direction x weight x prediction (`MaxUncertainty` has no direction), also inside an `Optimizer`, where `weights` had no effect on the first two. Negative, non-finite, and all-zero weights raise `ValidationError`, and a number of weights that differs from the number of objectives (for `MaxUncertainty` on a channel of `ConstraintObjectiveSet` or `KNNConstraintObjectiveSet`, of constraints) is refused. An objective with weight 0 is left out, even where its prediction is `nan`. Weights do not apply to predicted labels or ranks. Drop `weights=[-1.0]`, and replace `weights=[-2.0, 1.0]` by `weights=[2.0, 1.0]`; the signs belong to the direction of the `Problem`, or to `direction` in a direct call.
- **`Problem.direction` is the only direction** (breaking): the built-in comparators and acquisition functions and `default_comparator` take no `direction` in the constructor; those that took one raise `ValidationError` when it is passed. Delete the argument when the component is used in a run, by `minimize()`/`maximize()`, or as the criterion of `result.best()`/`result.front()`, which now work in the direction of the result's problem. Also delete it where it was passed by position, as in `ParetoComparator(direction)`. `self.direction` is read-only. Objects pickled with an earlier version have to be built again.
- **`direction` in calls outside a run**: `sort_population`, `rank_population`, and `compare_population` of a comparator and `prepare` and `evaluate` of an acquisition function accept the keyword `direction` (`+1` or `-1` per objective). It counts for that call only. Without it a component you created minimizes every objective, also `MeanPrediction` and `CORSDistance`, which maximized the first objective, or the weighted sum of all when `weights` was given. The copy a run used keeps the direction of its problem after the run. Replace `NSGA2Comparator(direction=d).sort_population(population)` by `NSGA2Comparator().sort_population(population, direction=d)`, and call `evaluate(..., direction=d)` in place of `score()` on an acquisition function built with a direction.
- **`WeightedSumComparator(weights=None)`** (breaking): the score is the sum of direction x weight x value, and `weights` defaults to ones. Replace `WeightedSumComparator(direction=[-2.0, 1.0])` by `WeightedSumComparator(weights=[2.0, 1.0])` with the direction `[-1, 1]` on the `Problem`. A positional `[2.0, 1.0]` is still accepted and now means importance: outside a run and on minimization problems the order is reversed. `WeightedSumComparator` and `DecompositionComparator` refuse negative, non-finite, and all-zero weights like the acquisition functions.
- **Own comparators, acquisition functions, and constraint rules** (breaking): delete the `direction` parameter, `direction=` in `super().__init__(...)`, assignments to `self.direction`, and a class attribute `direction`; the last three raise an error. The methods do not have to accept `direction`. Reading `self.direction` works in all three; it is `None` in a component you created and call outside a run. Other registered components with a constructor parameter `direction` no longer receive the direction of the problem from presets and specs: read `self.problem.direction`, or write the value in the preset.
- **Presets with a `direction` on a comparator or an acquisition function** (breaking) are refused with an explanation, except for `direction: null`. Delete the entry; the direction comes from the `Problem`.
- **Cross-validated surrogate accuracy** (breaking): `KFoldAccuracyEvaluator` shuffles the rows, splits them into folds whose sizes differ by at most one, and averages each metric over the folds where it is defined; `n_samples` counts the rows of folds where every metric is defined. `LOOAccuracyEvaluator` and `LocalSurrogateManager` compute each metric once over all held-out predictions. A metric that cannot be computed is `nan` instead of `0` (`SpearmanCorrelation`) or `1` (`R2Score`), an objective with equal true values is left out of `R2Score`, and exceptions from fitting or predicting a held-out row propagate.
- **`Optimizer(problem, surrogate=PairwiseSurrogateManager(...))`** without a strategy or an acquisition uses `WinRateAcquisition`.
- **`register()` refuses a name that another class holds**; defining the same class again replaces the entry.

### Removed

- **`Problem` constraint-handling arguments and handler classes** (breaking). The table lists the replacement for each removed `Problem` argument:

| Before | After |
|---|---|
| `Problem(..., handler=StaticToleranceHandler())` | Leave the argument out, since the defaults do the same; configure extras with `Optimizer(problem, repair=..., violation_aggregator=..., comparator=...)` |
| `Problem(..., handler=EpsilonConstraintHandler(schedule))` | `Optimizer(problem, violation_aggregator=..., comparator=SingleObjectiveComparator(..., constraint_rule=FeasibilityFirst(eps_cv=...)))` and `EpsilonSchedule` registered with `Runtime.add_controller()`; for the old `\|h\|` / squared-`g` aggregation, use a `ViolationAggregator` reading raw `g` while keeping the equality tolerance |
| `Problem(..., handler=GradientRepairHandler())` | `Optimizer(problem, repair=GradientRepair(...), violation_aggregator=...)` |
| `Problem(..., cv_aggregator=fn)` | `Optimizer(problem, violation_aggregator=fn)`, where `fn` is called as `fn(violations, x, g)` and returns one non-negative value per row (positive infinity allowed) |
| `Problem(..., comparator=comparator)` | `Optimizer(problem, comparator=comparator)`, or `minimize(..., comparator=comparator)` / `maximize(..., comparator=comparator)` |
| `Problem(..., eps_cv=value)` | `FeasibilityFirst(eps_cv=value)` on the comparator rule passed to `Optimizer(problem, comparator=...)`, or register `EpsilonSchedule` with `Runtime.add_controller()` |
| `Problem(..., eps_obj=value)` | `eps_obj=value` on the comparator passed to `Optimizer(problem, comparator=...)` |

- **Diagnostic codes `direction_length_mismatch` and `cannot_verify_direction_length`**: components have no direction of their own to check.
- **`ConstraintHandler`, `StaticToleranceHandler`, `EpsilonConstraintHandler`, `GradientRepairHandler`**: deleted from roles, root and subpackage exports, and specs. `linear_epsilon_schedule` and `exponential_epsilon_schedule` remain.

### Deprecated

- **`ManagerSwitcher`, `StrategySwitcher`, and `GenCtrlSwitcher`** emit a `DeprecationWarning`; use `ThresholdController`, `SmoothedController`, or a custom `Controller` with `Runtime.add_controller()`.
- **`Population.dense_view`, `Archive.dense_view`, and `ParetoArchive.dense_view`** emit a `DeprecationWarning`; use `dense_numeric_view`.

### Fixed

- **Failed replicates with `on_failure="skip"`**: a candidate keeps the mean of its successful replicates. A failure or timeout in the replicate that arrived last no longer replaces the means of the other candidates with that replicate's own values, or drops a candidate that other replicates evaluated.
- **`PymooAlgorithm` constraint channels**: the wrapped engine receives the constraint rule's comparison values as `F` (in pymoo's minimization sign) and the rule's tiers as the single inequality `G`; `H` stays empty. Only the exact built-in `FeasibilityFirst` (including `eps_cv`) and `Penalty` types are supported; subclasses and other rules are refused at preparation with an error naming the rule. Changing the rule, its parameters, or the violation aggregator of the optimization that owns an external engine during a run is refused at the commit point (an unchanged rule or value is not a change). Mirrored survivors keep the receiver's raw `f`, `g`, and runtime-derived `cv` values.
- **Equal-violation ordering**: two rows at the same positive violation tier are now compared by their objective values in pairwise comparison and in sorting. Before, only single-objective and weighted-sum sorts did so, and the other comparators kept input row order for equal violations; equal objective values still tie.
- **Feasibility checks on built-in constraints**: the built-in inequality and equality violations are evaluated on arrays, while constraint classes that override `violation_from_value` keep the row loop, with identical results including NaN.
- **`f_target` and `stalled` consider feasible rows only**: both pick the best feasible objective by the same rule as the history summary's `best_f`; `f_target` does not trigger without a feasible row, and `stalled` returns false without recording history until a feasible row appears, so unconstrained runs are unchanged. With constraints neither stops before the first feasible row, so combine it with a limit such as `max_fe(...) | stalled(...)`; feasibility comes from the constraint definitions.
- **`DecompositionComparator` score cache**: cached scores are keyed by the full criterion (direction, weights, decomposition, ideal point, tolerance, and constraint rule), so a rule or parameter change no longer reuses a stale order; comparator criteria keys also include `weights`. Comparators whose criterion key includes an unhashable part, including user subclasses with non-numeric weights or unhashable custom decomposition, dominator, or sorter, key that part by object identity and reuse the cache (in-place changes inside it are not detected).
- **`ProbabilityOfFeasibility` and `ProductOfFeasibility` thresholds and constraint selection**: when bound to a constrained problem, each predicted constraint uses its `threshold` (inequality) or `tolerance` interval (equality) instead of a fixed boundary of 0, with symmetric equality probabilities; unbound calls and problems without constraints keep 0. Columns follow the constraint order only when the prediction has one column per constraint; otherwise zero-threshold inequality problems compare with 0, and other mismatches require `ProbabilityOfFeasibility(constraint_idx=...)` or `ProductOfFeasibility(constraint_indices=...)` at preparation where the constraint count is known and at evaluation, while a zero equality tolerance is refused.
- **Components constructed through `__new__` record their arguments**.
- **History array accessors cannot be rewritten**: arrays from `History.channel()`, `blocks()`, `get()`, and `records()` cannot be made writable and cannot change the record; datetime and timedelta blocks are independent read-only copies.
- **Post-publication callback failures** deliver the remaining handlers and events of that publication (including child publications, transition request and configuration events, queued role-call notifications, and pending run end) before re-raising the first exception or `KeyboardInterrupt` unchanged; later failures are collected during delivery and attached as notes to the first afterwards, or reported with a `RuntimeWarning` when the first exception cannot carry notes, without replacing it or stopping delivery. Close still stops delivery and wins, while direct `CallbackManager.dispatch`, pre-publication events, and role-method errors keep fail-fast behavior.
- **Post-publication handler registration** follows direct `CallbackManager.dispatch(event)` behavior: a handler unregistered during delivery is not called, and registered handlers are seen as the live list changes.
- **Publication interrupts** defer the first SIGINT from publication through event delivery, including configuration publications and standalone run finishes; it joins failures in arrival order, a second SIGINT stops immediately, custom handlers are left intact, and the signal handler is restored before failures are raised.
- **Evaluation failures cover single rows**: rows a request already computed are kept, and only failed rows are retried and charged again. `raise` without retries still stops at the first failure with `SerialEvaluator`. A custom evaluator keeps its successful rows by returning them in a `PARTIAL` or `FAILED` update.
- **`JoblibEvaluator` keeps the other rows when one row raises**, with the `loky`, `threading` and `multiprocessing` backends, and assigns values to the right rows when `return_as` delivers them in another order. With `raise` and no retries it differs from `SerialEvaluator`: it evaluates every row of the request, keeps the computed rows, and then raises the first failure in row order. An exception that a worker process cannot send back becomes an `EvaluationError` with its type name and message, and a `loky` worker process that dies fails every row of its request; `multiprocessing` does not detect a dead worker.
- **`JoblibEvaluator(backend="multiprocessing")` works with several workers** when `pickle` can serialize the problem, and refuses any other problem with an explanation.
- **An overridden `evaluate_batch` of `SerialEvaluator`**, on a subclass or on the instance, is used during a run; the bundled row-by-row evaluation was used instead. As with `JoblibEvaluator`, an exception from the override fails every row of the request, also when an overridden `evaluate_request` calls `super().evaluate_request()`; override only `evaluate_request` to keep the other rows.
- **A row with a wrong number of objective or constraint values fails alone** with a message that names both numbers. `SerialEvaluator` no longer copies a single value to several objectives.
- **Retried `solve()` and `branch()` copies keep computed rows with `AsyncEvaluator`**: the retry divides its requests as the failed attempt did, so finished rows and replicates are not evaluated and charged again.
- **`RoleCallEvent` for the stop decision of a retried step** is delivered once, as in a run without a failure.
- **NaN objective and constraint values are evaluation failures** and follow `on_failure` and `retry_limit`; a NaN constraint value no longer counts as satisfied. Infinite values stay valid.
- **`branch()` and `solve()` share every `Problem` reachable from the template**, so evaluation counts and `hard_max_fe` hold for problems kept in component attributes.
- **`solve()` refuses a template that cannot finish** instead of running forever, and a run in which every evaluation fails reports the first cause.
- **Requests larger than `max_reserved_fe` are split** instead of raising.
- **Asynchronous evaluation with genome-keyed problems** records candidate genomes in the archive and respects `max_pending`; every evaluation counts once in `fe`.
- **`Runtime.run()` returns the final observation**, including for asynchronous flows, while `iterate()` yields advancing observations.
- **History summary statistics** `feasible_ratio` and `min_cv` count only truly evaluated population rows; both are NaN when no row was truly evaluated.
- **Replacement validation** restores published configuration on rejection, aligns population/archive/Pareto-archive columns, and runs attached transitions at the commit point while keeping confirmed evaluations.
- **Validation errors during commit-point value application** reject the change before publication: values, derived attributes, slots, a replaced instance dictionary, and the construction record written on target components in that commit point are restored, then `on_rejection` decides whether to warn and continue or raise a recoverable `ReplacementRejectedError`. Other exceptions and interrupts still stop the run and keep their written values.
- **DEAP generate and update seeding**: `DeapGenerateUpdateAlgorithm` now seeds both Python's `random` and NumPy's legacy global RNG from the component's stream around `generate()` (including iteration) and `update()`, restoring both states even when the strategy raises. Results for an existing seed change because `update()` and Python `random` draws now consume the component stream and follow the run seed.
- **`GenerationBasedStrategy` with `RatioEvaluation`, `TopKEvaluation`, or `PredictedFeedback`**: the candidates of the last generation get predictions, and scores when the planner needs them. The surrogate manager and the acquisition function are checked on the strategy itself.
- **`SmoothedController` recovers from 0**: while it writes `gen_ctrl=0`, `GenerationBasedStrategy` keeps fitting the surrogate and measuring its accuracy when the manager has an accuracy evaluator.
- **Surrogates on an empty archive**: `solve()` and `branch()` with `population=` and a surrogate-based template raise a `ValidationError` that names `receive()` instead of an `IndexError`.
- **`AsyncEvaluator.detach` of a completed evaluation** keeps its state, and `collect` returns its result.
- **`ParetoArchive`** does not store a row with NaN in `f`.
- **Surrogates trained on labels or ranks** (`FeasibilityClassificationSet`, `TopKBipartitionSet`, `LevelBasedSet`, `PairwiseComparisonSet`, `ReferencePointComparisonSet`) are read as "larger is better" on every problem, also as the `"win_rate"` channel of a `CompositeAcquisition`. On minimization problems the candidates predicted to be worst were evaluated.
- **Predicted labels and constraint values are not stored as objective values**: the population receives only rows with a true value, except for `PSO`, which keeps a row without a value for each particle that was not evaluated. The history channels `surrogate_accuracy` and `decision_candidates` record only predictions of objective values.
- **`PairwiseComparisonSet` orders each pair at random**, so its labels no longer depend on the order of the archive.
- **`SklearnClassificationSurrogate`** accepts training labels that are all equal and returns that label, and returns the expected label when there are more than two levels.
- **`LocalSurrogateManager`** passes rows of shape `(1, n_features)` to `Surrogate.predict()`, and a held-out row whose prediction cannot be read is left out together with its true value.
- **Controllers that yield commands** have their generator closed when a command is refused with `on_rejection="stop"`.

## [0.1.0] - 2026-09-03

Framework redesign, experiment execution, and result analysis.

### Added

- **Modular framework**: component contracts, graph/plan compilation, and an explicit runtime boundary, replacing the implicit wiring between algorithm, strategy, and surrogate ([#226](https://github.com/saealib/saealib/issues/226)) ([#234](https://github.com/saealib/saealib/issues/234))
- **Execution history**: per-generation recording of summary, front, population, surrogate accuracy, decision, and evaluation channels ([#228](https://github.com/saealib/saealib/issues/228))
- **Performance indicators**: IGD, IGD+, GD, GD+, spacing, and generalized spread ([#229](https://github.com/saealib/saealib/issues/229))
- **Result analysis and visualization**: `Result.history_series()` with a built-in value registry, and `saealib.viz` (`plot_result` / `plot_history`) behind the `viz` extra ([#231](https://github.com/saealib/saealib/issues/231))
- **Experiment execution**: `saealib.experiment` for multi-trial sweeps over problems, algorithms, and seeds, with YAML configuration, parallel execution, per-trial checkpointing and resume, progress reporting, summary and aggregate output, and a `saealib` command-line entry point ([#230](https://github.com/saealib/saealib/issues/230))
- **pymoo adapters**: `PymooCrossover`, `PymooMutation`, `PymooAlgorithm`, and `PymooProblem` ([#222](https://github.com/saealib/saealib/issues/222))
- **DEAP adapters**: `DeapCrossover`, `DeapMutation`, and `DeapGenerateUpdateAlgorithm`, bridging saealib's generator to DEAP's global random state ([#262](https://github.com/saealib/saealib/issues/262))
- **Asynchronous evaluation**: a resumable scheduler for out-of-order and partial evaluation results ([#226](https://github.com/saealib/saealib/issues/226))
- **`spacing(squared=...)`**: Schott's variance form alongside the standard-deviation form the surrounding ecosystem reports ([#263](https://github.com/saealib/saealib/issues/263))
- **`HypervolumeComparator(last_front_only=...)`**: restricts hypervolume contributions to the last front, as in the original SMS-EMOA ([#263](https://github.com/saealib/saealib/issues/263))
- **Optional extras**: `viz`, `tqdm`, `rich`, `hdf5`, `deap`

### Changed

- **`AcquisitionFunction` separated from `SurrogateManager`** (breaking): scoring and fit/predict coordination are now distinct responsibilities ([#226](https://github.com/saealib/saealib/issues/226))
- **Top-level `Registry` surface reduced to `register`** (breaking) ([#203](https://github.com/saealib/saealib/issues/203))
- **APIs deprecated for removal in 0.1.0 were removed** (breaking) ([#205](https://github.com/saealib/saealib/issues/205))
- **Checkpoint state is versioned with per-entry migration**, so an older checkpoint stays readable as the schema moves ([#226](https://github.com/saealib/saealib/issues/226))
- **Portable checkpointing is refused for components holding non-exportable state**, naming the component, instead of silently resuming from an incomplete state ([#264](https://github.com/saealib/saealib/issues/264))

### Fixed

- **`RBFSurrogate` polynomial term**, without which the CORS-RBF paper configuration could not be reproduced ([#235](https://github.com/saealib/saealib/issues/235))
- **`LowerConfidenceBound` beta_t schedule**, restoring the GP-UCB theoretical guarantee ([#236](https://github.com/saealib/saealib/issues/236))
- **SPEA2 fitness persistence** across environmental and mating selection ([#237](https://github.com/saealib/saealib/issues/237))
- **CORS beta cadence**, which advanced per generation rather than per evaluation ([#238](https://github.com/saealib/saealib/issues/238))
- **NSGA-III default population size**, which did not scale with the reference-point count ([#239](https://github.com/saealib/saealib/issues/239))
- **Comparator fidelity to their source papers** across SPEA2, R-NSGA-II, NSGA-III, MaxUncertainty, CORS, and the hypervolume comparator ([#209](https://github.com/saealib/saealib/issues/209)) ([#210](https://github.com/saealib/saealib/issues/210)) ([#211](https://github.com/saealib/saealib/issues/211)) ([#212](https://github.com/saealib/saealib/issues/212)) ([#213](https://github.com/saealib/saealib/issues/213)) ([#214](https://github.com/saealib/saealib/issues/214))
- **npz checkpointing**, which aborted the run when the surrogate predicted a non-finite value ([#265](https://github.com/saealib/saealib/issues/265))
- **Eight example scripts** that had failed on import since the `weight` to `direction` unification, and CI now runs every example ([#253](https://github.com/saealib/saealib/issues/253))

## [0.1.0b4] - 2026-06-15

Multi-objective optimization and constraint surrogate — full MOO algorithm stack, decomposition strategies, and surrogate-assisted constraint handling.

### Added

- **Pareto Archive**: non-dominated solution archive maintaining the current Pareto front across generations ([#76](https://github.com/saealib/saealib/issues/76))
- **Multi-objective comparators**: SPEA2 fitness, hypervolume contribution, and ε-dominance comparators for population selection ([#74](https://github.com/saealib/saealib/issues/74))
- **MOO acquisition functions**: ParEGO (scalarized EI), SMS-EGO (hypervolume-based), and HV-based acquisition for multi-objective surrogate-assisted search ([#75](https://github.com/saealib/saealib/issues/75))
- **MOEA/D decomposition strategies**: Tchebycheff, PBI, and WeightedSum decomposition for the MOEA/D framework ([#88](https://github.com/saealib/saealib/issues/88))
- **Reference-point-based MOO**: NSGA-III and R-NSGA-II algorithms for many-objective optimization ([#77](https://github.com/saealib/saealib/issues/77))
- **`EpsilonConstraintHandler`**: dynamic ε-constraint method that progressively tightens the feasibility threshold over generations ([#109](https://github.com/saealib/saealib/issues/109))
- **`GradientRepairHandler`**: gradient-based constraint repair that projects infeasible candidates onto the feasible boundary ([#110](https://github.com/saealib/saealib/issues/110))
- **Constraint surrogate path**: `ConstraintObjectiveSet` and `KNNConstraintObjectiveSet` training sets for `g`-value surrogate training; `ProductOfFeasibility` acquisition function combining per-constraint PoF scores into a joint feasibility score ([#86](https://github.com/saealib/saealib/issues/86))

### Changed

- **`CompositeSurrogateManager` replaces `EnsembleSurrogateManager`** (breaking): composable manager that combines independent surrogate managers (e.g., f-surrogate × PoF-manager) with explicit score aggregation
- **`direction` replaces `weights` in Pareto-based comparators** (breaking): comparators now accept `direction` (±1 per objective) to declare minimization/maximization per dimension, decoupling sign convention from scalarization magnitude ([#118](https://github.com/saealib/saealib/issues/118))

### Performance

- Efficient Non-Dominated Sort: eliminated O(N²) Python loop, replacing with a vectorized dominance check ([#89](https://github.com/saealib/saealib/issues/89))

## [0.1.0b3] - 2026-06-08

Evaluation and constraint refactors — modular evaluation, constraint handling, and composable termination.

### Added

- **`Evaluator` abstraction**: pluggable evaluation interface with a batch evaluation API, decoupling true evaluation from the optimization loop ([#85](https://github.com/saealib/saealib/issues/85))
- **`EqualityConstraint`**: equality constraint support alongside inequality constraints ([#87](https://github.com/saealib/saealib/issues/87))
- **Composable `Termination`**: logical composition of termination conditions via `&` / `|` / `~` operators (and `all_of` / `any_of` / `not_` helpers); `max_fe` / `max_gen` now return a `TerminationCondition`, plus `f_target` and `stalled` built-in conditions ([#94](https://github.com/saealib/saealib/issues/94))

### Changed

- **`ConstraintHandler` abstraction** (breaking): constraint processing extracted into a modular handler, replacing inline constraint logic ([#108](https://github.com/saealib/saealib/issues/108))
- **Pareto comparator sign convention unified** (breaking): consistent sign handling so the Pareto comparator supports maximization ([#93](https://github.com/saealib/saealib/issues/93))
- **`Problem.eps` split into `eps_cv` and `eps_obj`** (breaking): separate tolerances for constraint violation and objective value ([#92](https://github.com/saealib/saealib/issues/92))

### Performance

- Eliminated the `np.vstack` loop in `GA.ask`, removing O(N²) reallocation ([#91](https://github.com/saealib/saealib/issues/91))

## [0.1.0b2] - 2026-05-21

Surrogate API flexibility — concentrated breaking changes to decouple surrogate output from objective semantics.

### Added

- **`GPSurrogate`**: Gaussian Process surrogate providing mean and uncertainty estimates; `SurrogatePrediction.std` is populated and usable with EI, LCB, PoF, and MaxUncertainty acquisition functions ([#78](https://github.com/saealib/saealib/issues/78))
- **Sklearn / torch adapter**: `SklearnSurrogate` wraps any scikit-learn estimator; `SVMSurrogate`, `NNSurrogate` (MLP), and `DTSurrogate` (Random Forest) added ([#72](https://github.com/saealib/saealib/issues/72))
- **`ArchiveBasedManager`**: abstract base for archive-direct scoring without a surrogate model; concrete implementations: `NoveltyManager` (nearest-neighbor distance), `DensityManager` (inverse ε-NN density), `NichingManager` (inter-candidate distance) ([#84](https://github.com/saealib/saealib/issues/84))
- **`Optimizer.validate()`**: pre-run configuration consistency check — validates operator presence, strategy/surrogate/algorithm compatibility, and reports misconfigurations with actionable error messages ([#73](https://github.com/saealib/saealib/issues/73))
- **Training data abstraction**: `TrainingData` / `TrainingSet` builder with `PairwiseComparisonSet`, `TopKBipartitionSet`, `LevelBasedSet`, and `FeasibilityClassificationSet` labelling strategies for flexible surrogate training data construction ([#67](https://github.com/saealib/saealib/issues/67))

### Fixed

- Intercept `NaN` surrogate predictions at `SurrogateManager` boundary and `OptimizationStrategy` to prevent silent downstream propagation

### Changed

- **`SurrogatePrediction.mean` renamed to `SurrogatePrediction.value`** (breaking): decouples raw surrogate output from the objective value written to offspring, preventing pbest corruption when non-regression surrogates (e.g., novelty scores, classification probabilities) are used ([#69](https://github.com/saealib/saealib/issues/69))
- **`SurrogatePrediction.tell_f` added** (breaking): strategies now assign objective function values via `tell_f` rather than `mean`, separating surrogate output semantics from tell semantics ([#69](https://github.com/saealib/saealib/issues/69))

## [0.1.0b1] - 2026-05-03

Initial beta release of saealib.

### Added

- **High-level API**: `minimize()` and `maximize()` functions for quick setup with sensible defaults
- **Low-level API**: `Optimizer` builder with swappable components via `set_algorithm()`, `set_surrogate_manager()`, and `set_strategy()`
- **Algorithms**: Genetic Algorithm (`GA`) with crossover, mutation, and selection operators
- **Surrogate models**: RBF (Radial Basis Function) surrogate with configurable kernels
- **Acquisition functions**: pluggable acquisition function interface with built-in implementations
- **Optimization strategies**: `IndividualBasedStrategy`, `GenerationBasedStrategy`, `PreSelectionStrategy`
- **Multi-objective support**: Pareto-based archive and multi-objective problem interface
- **Constraint handling**: feasibility-aware selection and result reporting
- **Callbacks**: extensible callback interface for monitoring and early stopping
- **Archive**: solution archive with sorting and feasibility tracking
- **Problem definition**: `Problem` class supporting minimization (`weight=-1`) and maximization (`weight=+1`)
- **Termination criteria**: configurable stopping conditions
- **Type hints**: fully typed public API, PEP 561 compliant (`py.typed` marker included)

[Unreleased]: https://github.com/saealib/saealib/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/saealib/saealib/compare/v0.1.0b4...v0.1.0
[0.1.0b4]: https://github.com/saealib/saealib/compare/v0.1.0b3...v0.1.0b4
[0.1.0b3]: https://github.com/saealib/saealib/compare/v0.1.0b2...v0.1.0b3
[0.1.0b2]: https://github.com/saealib/saealib/compare/v0.1.0b1...v0.1.0b2
[0.1.0b1]: https://github.com/saealib/saealib/releases/tag/v0.1.0b1
