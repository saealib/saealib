---
primary_layer: layer3
page_type: concept
---

# Constraints and violation aggregation

The basic way to define constraints (`InequalityConstraint`/`EqualityConstraint`) and configure aggregation or repair is covered in [Constrained Optimization](../../tutorials/constraints.md).
This page explains the feasibility decision, the `sl.problem.ViolationAggregator` and `sl.repair.Repair` roles, and constraint rules.

## Constraint violation and feasibility

Feasibility is decided from the constraint definitions, not from the aggregate `cv`: a solution is feasible when `violation_from_value` returns exactly zero for every constraint after its own tolerance, that is `g(x) <= threshold` for an inequality and `|h(x)| <= tolerance` for an equality; a NaN or negative violation from a user-defined constraint counts as infeasible.
`Result`, the history's `best_f` and `feasible_ratio`, the `sl.surrogate.training_set.FeasibilityClassification` training set, the Pareto archive, and the built-in acquisition references for `sl.acquisition.ExpectedImprovement`, `sl.acquisition.EHVI`, `sl.acquisition.ParEGO`, `sl.acquisition.SMSEGO`, and `sl.acquisition.BatchExpectedImprovement` all use this decision, so relaxing a comparator during search or changing an aggregator never changes what is reported as feasible or which feasible rows provide an acquisition reference.
Predicted rows can carry predicted constraint values when the surrogate predicts them (see below). Without a usable constraint prediction, rows that were not truly evaluated keep placeholder `g=0` and `cv=0`, and with `sl.strategy.GenerationBased` and `gen_ctrl > 0` the final population may contain such rows depending on the algorithm's `tell()` implementation; for example, GA can retain them.
The `feasible_ratio` and `min_cv` in History's `summary` are computed only over the rows of `state.population` that were truly evaluated, so these rows are not counted; both are NaN when no row has been truly evaluated.
True evaluation values remain in the archive.
To classify rows yourself, apply `violation_from_value` to each row's `g` column: a row is feasible when every result is zero.

`Problem` keeps only raw values: `evaluate_constraints(x)` returns raw `g(x)` and `evaluate(x)` returns the raw objective.
An evaluator returns raw `f` and `g`, and the runtime computes `cv` in one place for every evaluation path (initial evaluation, step execution, asynchronous, islands, transitions, retries, and warm starts).

## Learning constraints

On a constrained problem, the default surrogate manager learns the objective and all constraints on the main archive rows across `minimize`, `maximize`, `Optimizer`, and runtime assembly. Its default status is recorded when the framework creates it and kept through copies and presets until a setting changes. The target list chosen by the library for the default manager keeps that origin through setting edits, model replacements, copies, and presets, so objective-only fallback remains available; only a user-written `targets` list ends it. An explicit `sl.surrogate.manager.SurrogateManager` is honored as configured; preparation warns with `constraints_not_learned` when it does not learn the constraints. For the default manager (a surrogate omitted or given as a bare model), if a model's `check_fit` refuses the constraint columns while accepting the objective columns, if it returns only the number of objective columns although objectives and constraints were requested, or if the rows the model would receive cannot fit a constraint column (no finite value; a single finite row for RBF; too few or affinely dependent rows for the polynomial basis of `sl.surrogate.rbf_kernel.Cubic`, `sl.surrogate.rbf_kernel.ThinPlateSpline`, or `polynomial_degree=1`; fewer than two rows for `sl.surrogate.SklearnLGBM`; or no row finite in every column for a joint-output model), it learns objective values from all their rows and warns once for that model with `constraint_learning_fallback` naming `surrogate.manager.Local(model)` to keep objective-only learning without the warning and `surrogate.PerObjective([...])` to learn the constraints too; replacing the model asks the new model again and warns again if it also falls back. `sl.surrogate.Torch.check_fit` reads the target width before any fit only from an exact `nn.Linear` or an exact `nn.Sequential` whose last module is an exact `nn.Linear`, gives no width for other modules or for a subclass that overrides `predict`, and an objective-only prediction is refitted on the objective with the rows objective-only learning would use. When `fit` raises under the default manager while constraint targets are requested, the original exception propagates unchanged after a runtime warning naming those two alternatives, even when warnings are configured as errors. An explicit manager that names constraint targets which its model refuses is rejected before the run with `check_fit_refused` instead of falling back, and a model that returns only the objective columns raises the prediction-shape error; both carry the same advice.

A constraint that has its own function can be computed directly instead of learned by passing `computed=True`, as in `InequalityConstraint(func, computed=True)` or `EqualityConstraint(func, computed=True)`. Computed constraints are excluded from the surrogate's fitted columns, including `sl.surrogate.training_set.ConstraintObjective`, `sl.surrogate.training_set.KNNConstraintObjective`, and the leave-one-out fits of a local accuracy evaluator; when every constraint is computed those training sets refuse because no constraint column remains to learn. Computed constraint functions are evaluated for candidates when predictions are built, using the evaluator payload (the candidate genomes and `Problem.evaluation_adapter`, with the candidate IDs available at prediction time; an adapter that depends on the request id, request metadata, or information unavailable before planning can give different values during scoring than during evaluation); their predicted column keeps the exact value with zero reported standard deviation (also when every constraint is computed and the manager learns only the objective), and those calls do not count toward evaluation requests (`fe`). When every constraint is computed, the complete exact constraint quantity is supplied even when the manager learns only the objective, with zero standard deviation so uncertainty-based acquisitions such as `sl.acquisition.ProbabilityOfFeasibility` and `sl.acquisition.ProductOfFeasibility` can use it. Passing `computed=True` for a constraint without its own function raises `ValidationError` at construction. All other constraints, including equality constraints, are learned. Equality constraints are worth watching: a learned equality constraint can make predicted candidates gather far from the optimum, so mark a cheap equality constraint `computed=True` when its exact value is needed during candidate scoring. `sl.surrogate.training_set.FeasibilityClassification` labels feasibility across all constraints, including computed ones. When objective-only fallback drops learned constraints on a problem that also has computed constraints, no partial constraint quantity is exposed; preparation reports a missing constraint quantity when an acquisition or strategy needs complete constraint values.

Per-constraint classification models are not bundled; write a `sl.surrogate.training_set.TrainingSet` for one constraint and pair it with a classification surrogate. The built-in `sl.surrogate.training_set.FeasibilityClassification` labels all constraints together. A custom `target_kind = "score"` training set that uses constraints sets `learns_constraints = True`; otherwise preparation reports that the manager does not learn the constraints.

```python
import numpy as np
import saealib as sl
from saealib.surrogate.training_set import TrainingData


class ConstraintFeasibilitySet(sl.surrogate.training_set.TrainingSet):
    """Label one constraint's feasible rows as 1 and the rest as 0."""

    target_kind = "score"
    learns_constraints = True

    def __init__(self, index=0):
        self.index = index

    def build(
        self,
        archive,
        population,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ):
        del population, candidate_x, comparator, feature_encoder
        values = archive.get_array("g")[:, self.index]
        constraint = self.problem.constraints[self.index]
        labels = np.array(
            [float(constraint.violation_from_value(value) == 0.0) for value in values]
        )
        return TrainingData(
            train_x=archive.get_array("x"),
            train_y=labels[:, None],
        )


classifier = sl.surrogate.manager.Global(
    sl.surrogate.SklearnRFCClassification(n_estimators=20, random_state=0),
    ConstraintFeasibilitySet(0),
)
```

Create one classifier per constraint and combine their quantities with `sl.surrogate.manager.Composite` or read them in a custom manager or acquisition.

## Constraint predictions on surrogate rows

When a strategy keeps rows that were not truly evaluated—for example, predicted rows of `sl.strategy.IndividualBased`, `sl.strategy.PreSelection` with `sl.feedback.Mixed`, or the inner generations of `sl.strategy.GenerationBased`—the runtime can attach predicted constraint values to those rows. It applies them only when the problem has constraints, the prediction carries exactly one quantity whose stored kind is `"constraint"` and whose column count equals the number of constraints (the quantity name is not used), and the feedback builder leaves both `g` and `cv` as `None`.
For each feedback row that is not truly evaluated and has surrogate objective source, the runtime reads the predicted constraint values of the candidate identified by that row's candidate ID and computes `cv` with the active optimization's `violation_aggregator` and constraint definitions, so custom `violation_from_value` implementations and aggregators that read `x` and `g` apply. Rows are matched by candidate ID, so a custom feedback builder can reorder rows or return a subset. Candidates that were actually evaluated keep their evaluated `g`, `cv`, and source even when a builder such as `sl.feedback.Predicted` marks every row as predicted for objective values; that builder's objective policy is not changed. Feedback that carries its own `g` or `cv` is left unchanged.
If there is no constraint prediction quantity, more than one constraint quantity, or a different column count, rows are left unchanged; a row without constraint prediction keeps its current `g` and `cv` (the default placeholder is `g=0` and `cv=0`).
The runtime records where each row's constraint values came from in an internal column: a true evaluation, a predicted constraint value, or no recorded constraint value. The codes are defined for this column only, and a true evaluation overwrites the record. That record distinguishes a placeholder `g=0` from a real evaluated or predicted `g=0`. The codes of a feedback are written from scratch—evaluated rows true, rows given predicted `g` predicted, all others unrecorded—and a value a candidate already carries in that column is never read. Filled rows are unrecorded, with or without a predicted `g`.
`sl.feedback.ComparatorWorstFallback` records the rows it actually fills in a private boolean mask in the feedback artifacts. The strategy reads that mask once and raises those rows' `cv` to at least the largest finite population `cv`; this floor also applies when the surrogate predicts no constraints, and when a predicted `g` is available, `cv` is at least the aggregated predicted value as well. The mask is not carried further. Only rows recorded in that mask receive this floor, so a wrapper builder that drops the artifacts receives no floor, a subclass inherits the record, and a builder that returns its own `g` or `cv` records nothing. When a `sl.problem.ViolationAggregator` is replaced or retuned, `cv` is re-derived from `g` for true-evaluation rows and predicted rows with finite predicted constraint values; rows with no recorded origin, including filled rows, keep their current `cv`. Thus, until it is replaced, a filled row holds a `cv` from the former aggregation. Predicted constraint values that are NaN or infinite make the row valueless: the objective becomes NaN and `cv` becomes positive infinity, so the row ranks after rows with a value and stays valueless through an aggregator change.
### Ordering candidates with predicted constraints

When a problem has constraints, the prediction carries a usable constraint prediction, and the acquisition function—or every part of a composite acquisition—does not read a quantity holding constraint predictions, the strategy also uses the predicted constraints to order candidates. The check uses the quantity each acquisition or composite part actually reads, not its `quantities` declaration: an acquisition that can read constraint quantities but reads the objective quantity is still ordered, while `EI × PoF` with a part reading the constraint regression quantity is left as it is so constraints are not counted twice.
The objective quantity is also chosen from the quantities the acquisition or each part of a composite actually reads and that hold objectives. With one distinct such quantity, its values are used for comparison and the comparison values replace that quantity under its own name. If none is read (only labels or win rates are read), the strategy uses the quantity named `"objective"` when it holds objectives, otherwise the only quantity in the prediction that holds objectives. If several objective quantities are read, several objective quantities are available without an unambiguous choice, or the chosen quantity does not have one column per objective, the strategy does not guess and does not order candidates; it emits one `RuntimeWarning` per run, through a once-per-run flag separate from the constraint-prediction warning, saying that the predicted constraints are not used to order the candidates and why. When there is no objective quantity, the strategy skips ordering and emits no warning.
The strategy builds a predicted population with the chosen predicted objectives, constraints, and aggregated `cv`, and obtains the comparator rule's tiers and comparison values (`sl.comparator.Comparator._rule_result`). It passes the rule's comparison values in place of the predicted objective values to the acquisition, then places candidates by smaller tier first and by acquisition score within one tier. `sl.comparator.constraint_rule.FeasibilityFirst` keeps feasible rows (`cv <= eps_cv`) in score order and orders infeasible rows by predicted violation; `sl.comparator.constraint_rule.Penalty` and custom penalty rules score penalized values, which equal the objective on feasible rows and keep the reference unit; `sl.comparator.constraint_rule.StochasticRanking` uses the order its rule decides. This applies to individual-based and pre-selection strategies, and to generation-based strategies when the evaluation planner uses acquisition scores.
If predicted rows all fall in one tier, the acquisition scores are unchanged. When the rule produces more than one tier, `Proposal.scores` holds ranks (higher is better), the original score magnitudes are lost, and tied tier and score receive the same rank. Extra value columns returned by a rule are not passed to the acquisition; a rule that also changes the values of feasible rows, such as an augmented Lagrangian, shifts the scale of the acquisition reference (limitation).
If a classifier and a constraint regression are both present in a composite surrogate manager, ordering still applies when the acquisition reads the classifier quantity rather than a constraint regression quantity (for example, an acquisition combining the objective and feasibility-classifier quantities). It uses the constraint regression prediction for the comparator tiers while leaving the classifier scores as they are. The predicted constraint values do not replace a constraint-aware acquisition: an acquisition reading the constraint regression quantity itself, such as PoF, keeps its own scores and is not reordered.

Limits: only these predicted constraint values are applied; the default manager learns the objective and all constraints when the surrogate is omitted, an explicit manager is honored as configured, and the runtime does not change `sl.acquisition.ProbabilityOfFeasibility` or `sl.acquisition.ProductOfFeasibility`. Constraints marked `computed=True` are filled with their directly evaluated values in the constraint prediction quantity before these checks. Partial or ambiguous predictions (a subset of constraints in one quantity, multiple constraint quantities, or mismatched columns) are ignored rather than interpreted. When at least one constraint prediction quantity is present but cannot be used because more than one constraint quantity is present or its columns do not match the constraints, the runtime leaves the rows unchanged and emits one `RuntimeWarning` per run; this check does not depend on whether any row needs a predicted constraint, so it also runs when every candidate was truly evaluated or no feedback row is present. A prediction without a constraint quantity, or a problem without constraints, is treated as having no constraint prediction without that warning. A builder that returns its own `g` or `cv` is left as it is, and no warning about unusable constraint predictions is given then. `sl.algorithm.PSO` personal bests keep their existing objective-origin rule rather than tracking constraint origins. The constraint-source column is internal and not part of the public schema contract.

## Violation aggregation

The aggregate `cv` has one job: ordering infeasible solutions against each other.
The default sum satisfies `cv == 0` if and only if every per-constraint violation is zero, plus monotonicity.
A custom aggregator can depart from that equivalence: the epsilon aggregation below returns `|h|` even inside an equality constraint's tolerance, so a reported-feasible row can have `cv > 0`; search uses that `cv`, while reported feasibility still comes from the constraint definitions.

Pass an aggregation function or a `sl.problem.ViolationAggregator` to `Optimizer(problem, violation_aggregator=...)`, `minimize(..., violation_aggregator=...)`, `maximize(..., violation_aggregator=...)`, or a preset.
The default is `sl.problem.ViolationAggregator()`, which sums the per-constraint violations.

An aggregator is always called with all three arguments:

```text
f(violations, x, g) -> cv
```

- **`violations`**: shape `(n_rows, n_constraints)`, the per-constraint violation amounts with each constraint's threshold or tolerance already applied. Every entry is non-negative.
- **`x`**: the solutions of those rows. For vector genomes this is the population's `x` column; for other representations it is what the population stores for them (its genome batch).
- **`g`**: raw constraint values, shape `(n_rows, n_constraints)`.

The three arrays are read-only views; writing into them raises an error naming the aggregator and never changes stored values.
It returns one non-negative value per row, shape `(n_rows,)`. Positive infinity is a valid value, and a raw constraint value of `+inf` may therefore produce a `cv` of `+inf`; only NaN, negative values, and a wrong shape are refused.
The runtime always passes the same three arguments without inspecting the function's signature.
An invalid return or a raised exception is reported as an error naming the aggregator.

A plain function works:

```python
import numpy as np
import saealib as sl
from saealib import (
    InequalityConstraint,
    Optimizer,
    Problem,
    max_fe,
)

problem = Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
)


def squared_sum(violations, x, g):
    del x, g
    return np.sum(violations**2, axis=1)


optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    initializer=sl.initializer.LHS(12, 8),
    termination=max_fe(20),
    violation_aggregator=squared_sum,
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
print(state.archive.get_array("cv"))
```

To write a component, subclass `sl.problem.ViolationAggregator` and override `aggregate(self, violations, x, g)`.
`self.problem` gives access to the read-only constraints when a function needs a threshold or constraint type.

`EvaluationResult` no longer carries `cv`; custom evaluators return only raw `f` and `g`.
Replacing an aggregator or changing its parameters or its children's parameters waits for in-flight evaluations to finish, then recomputes `cv` from stored `g` without running evaluations: true-evaluation rows of the population and archive, predicted rows whose constraint values came from a finite constraint prediction, the initialized personal bests of PSO whose recorded origin is a true evaluation, and the Pareto archive, which is rebuilt from the archive by its own insertion rule. Rows without a recorded constraint origin keep their present `cv`, non-finite predicted constraint rows stay valueless, and personal bests from predicted rows keep their present `cv`.
The new aggregator and its child components are bound to the problem and random stream before they are called.
A commit point cannot both change the aggregator and run a transition that requests evaluations; make the two changes in different steps.
If the new aggregator fails or returns invalid values, the commit is rejected and every parameter write it applied is restored.
Rows without `g` keep their present treatment.
Changing the aggregator while pymoo or DEAP is active is refused at the commit point for the same reason a constraint-rule change is.
When results of several islands are merged, their `cv` values are kept only if the islands use the same aggregator object, or the same type with equal parameters; otherwise a warning names the default sum and the merged rows are re-derived with it.

### The former epsilon aggregation

The former `EpsilonConstraintHandler` aggregation (`|h(x)|` for equalities and `max(0, g(x) - threshold) ** 2` for inequalities, following {cite}`mezuramontes2011epsilon`) is a function of raw `g`. This example reads `constraint.threshold` directly, so it assumes constraints of the form `g <= threshold`.
Because `violations` already applies the equality tolerance, an equality inside its feasible band has violation zero there, while this example returns `abs(h)` (for example `0.05` for an equality value `0.05` with tolerance `0.1`); read raw `g` instead of changing the constraint's tolerance, or you would change which solutions are reported as feasible.

```python
import numpy as np
import saealib as sl
from saealib import (
    EqualityConstraint,
    InequalityConstraint,
    Optimizer,
    Problem,
    max_fe,
)


class EpsilonAggregation(sl.problem.ViolationAggregator):
    def aggregate(self, violations, x, g):
        del x, violations
        total = np.zeros(len(g))
        for column, constraint in enumerate(self.problem.constraints):
            raw = g[:, column]
            if isinstance(constraint, EqualityConstraint):
                total += np.abs(raw)
            else:
                total += np.maximum(0.0, raw - constraint.threshold) ** 2
        return total


problem = Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[
        InequalityConstraint(lambda x: 1.0 - float(np.sum(x))),
        EqualityConstraint(lambda x: float(x[0] - x[1]), tolerance=1e-4),
    ],
)
optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    initializer=sl.initializer.LHS(12, 8),
    termination=max_fe(20),
    violation_aggregator=EpsilonAggregation(),
)
```

The equality keeps its normal tolerance, so reported feasibility does not change.
The search-side relaxation continues to live on the comparator's constraint rule: `sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=...)` holds the current value and `sl.controller.EpsilonSchedule` writes it at commit points.

At a commit point, `SetParameter` tunes an aggregator's declared parameters and `ReplaceComponent` replaces it; `SetParameter` and `ReplaceComponent` also address `"repair"` or numbered parts such as `"repair[0]"`.
A branch or solve copy keeps the configured aggregator and repair parts, and a nested optimizer's position follows the component tree (`"islands[0].repair"`, `"islands[0].violation_aggregator"`).

## Repair

`sl.repair.Repair` is a component role with one method:

```python
import saealib as sl
class Repair(Component):
    def repair(self, x, *, constraints, lb, ub) -> np.ndarray: ...
```

`Optimizer(repair=...)`, `minimize(repair=...)`, and `maximize(repair=...)` take one `sl.repair.Repair` or a sequence of them.
Parts run in order for each candidate, and afterwards one shared function always clips the result to the bounds and rounds integer and categorical variables, whatever the parts return.
A part that returns NaN or the wrong shape raises an error naming that part.
Built-in parts are `sl.repair.BoundReflect`, `sl.repair.BoundReinit` (draws from the part's `self.rng`), and `sl.repair.Gradient(max_iter=1, epsilon=1e-6)` {cite}`chootinan2006gradientrepair`.
Constraints whose `gradient()` returns `None` fall back to a forward-difference numerical approximation rather than being skipped.

`sl.repair.Gradient` runs up to `max_iter` outer iterations and stops early when no constraint is violated or the largest step `dx` is smaller than `epsilon`. `max_iter` is a non-negative integer or integral float, checked at construction and through `SetParameter`; zero is accepted and leaves the solution unchanged. In each iteration it evaluates every constraint once to read its value. For each violated constraint whose `gradient()` returns `None`, it reuses that value and adds one forward-difference evaluation per variable: with `h_j = sqrt(eps) * max(1, |x_j|)`, the gradient component is `(g(x + h_j e_j) - g(x)) / h_j`, where `eps` is the epsilon of `float64`. One iteration therefore calls a violated constraint with a numerical gradient `1 + dim` times, calls a satisfied constraint once, and adds no finite-difference calls for a constraint whose `gradient()` returns a vector. These constraint calls are not counted in `fe`.

Repair runs in three stages:

| Stage | Owner | Values available | What it does |
|---|---|---|---|
| 1. Computation-local handling | The operator or method doing the calculation, such as a `sl.algorithm.GA` crossover or mutation operator, or a method's own repair part | Only the values that computation receives and its problem bounds and constraints | Protects the calculation from out-of-range inputs; may keep its children inside the bounds or leave them outside |
| 2. Optimizer repair | The parts configured with `Optimizer(repair=...)` | The candidate `x`, the problem `constraints`, `lb`, and `ub` | Runs once per candidate in order at the exit of the outermost `ask()` call |
| 3. Final projection | The run | The result of the second stage, the problem bounds, and the variable types | Always clips to the bounds and rounds integer and categorical variables |

A candidate that the first stage already kept inside the bounds is unchanged by a bounds-only part such as `sl.repair.BoundReflect` or `sl.repair.BoundReinit`; constraint repair such as `sl.repair.Gradient` still runs on it because it reads the candidate and the constraints. Initial candidates have no first stage: rows without objective values take the second and third stages once before evaluation, as described in [sl.initializer.Initializer](../execution_and_evaluation/initialization.md). Custom algorithm candidates take the same second and third stages once. Already evaluated points are not repaired again. When `sl.algorithm.GA` uses `duplicate_elimination`, it runs the second and third stages on a copy inside `ask()` to compare offspring with the population; returned rows still take the second and third stages once at the ask exit, and the comparison adds repair calls and constraint evaluations.

A runtime replacement of the algorithm or one of its operators removes only the first-stage handling that component carried; the optimizer's `repair` parts and the final projection stay in place. Non-vector genomes (permutations and sequences) refuse `repair=` at preparation with a clear diagnostic, and keep their default behavior. Built-in crossover and mutation operators protect themselves from out-of-bounds inputs, including fractional distribution indices; their individual pages describe whether a child is kept inside the bounds or left for the optimizer repair.
`sl.repair.Gradient` refuses an integer-only problem at preparation and on a direct repair call, because finite-difference gradients need fractional perturbations while constraint functions on integer-only problems receive integer arrays; use continuous variables or drop `sl.repair.Gradient`. Continuous and mixed continuous-plus-integer problems keep working unchanged: their constraint functions receive floating-point arrays, so the finite differences can perturb every variable. Mixed problems still round integer variables after repair through the shared bounds and rounding step.

## Constraint gradients

`InequalityConstraint.gradient(x)` returns `None` by default.
Override it to return an analytical gradient vector; otherwise `sl.repair.Gradient` falls back to a numerical approximation.

**`violation_from_value(g)`**: Defines the conversion from the raw constraint value `g(x)` to a violation amount.
The default is `max(0, g - threshold)`.
`EqualityConstraint` overrides only this method, defining its own conversion, `max(0, |h(x)| - tolerance)`.

## Feasible intervals

`InequalityConstraint.feasible_intervals()` and `EqualityConstraint.feasible_intervals()` return the feasible values of the raw constraint value `g(x)` as a tuple of disjoint closed intervals `(lower, upper)`.
The defaults are `((-inf, threshold),)` and `((-tolerance, tolerance),)`.

`violation_from_value(g) == 0` remains the definition of feasibility for results, archives, classification data, and comparators; a constraint used without the components below needs no new method and is never checked.
Only `sl.acquisition.ProbabilityOfFeasibility`, `sl.acquisition.ProductOfFeasibility`, and `sl.repair.Gradient` read the intervals, and they check them before the first evaluation or at the start of a direct `score()` or `repair()` call, once per call.

A subclass that overrides `violation_from_value()` in a class more derived than the one that defines `feasible_intervals()` must also override `feasible_intervals()`.
When the violation only scales the base violation, return `super().feasible_intervals()`; otherwise return the intervals that agree with it.
An empty result, NaN, a lower end above the upper end, and overlapping or touching intervals are refused; the order written does not matter.

For a class other than the two bundled definitions, the components also compare `violation_from_value(g) == 0` with the intervals at points far from every finite end and inside every gap, and refuse a mismatch with the value at which they differ; points closer than `1e-6 * max(1, |end|)` to an end are not compared, so a difference or gap narrower than that step is not noticed.
This comparison catches slips and is not a proof that an arbitrary constraint's violation and intervals agree everywhere; if a correct declaration is refused because the violation was computed through a much larger centre value, write the violation as the distance from the interval ends.

To compute the probability of feasibility, each interval contributes its Gaussian probability and the contributions are summed. An interval with `lower == -upper` uses the equality formula with `abs(mean)` and the upper end, bit for bit; other bounded intervals subtract the two end probabilities and use mirrored survival values when `mean <= lower` so the upper tail does not cancel.
If every interval of a constraint is a single point, `sl.acquisition.ProbabilityOfFeasibility` and `sl.acquisition.ProductOfFeasibility` refuse it, because the probability is always 0 (as for an equality tolerance of 0).
`sl.repair.Gradient` moves an infeasible value to the nearest end of its nearest interval; an `EqualityConstraint` that keeps the base `violation_from_value()` keeps target 0.
The results for the bundled constraints are unchanged.

## Constraint rules

A comparator delegates the treatment of constraints to its `constraint_rule`
child component. A rule returns `(tier, values)` from `apply(population)`:
smaller tiers always win, and rows of one tier are compared by `values`. The
first `n_obj` columns of `values` follow `self.direction`, the read-only
direction the comparator ranks in; extra columns are smaller-better. A
one-objective problem with an extra violation column runs as a two-objective Pareto ranking when paired with `sl.comparator.NSGA2`.

```python
import numpy as np
import saealib as sl
from saealib import (
    InequalityConstraint,
    Optimizer,
    Problem,
    max_fe,
)

problem = Problem(
    func=lambda x: np.asarray([float(np.sum(np.asarray(x) ** 2))]),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
)


class ViolationAsObjective(sl.comparator.constraint_rule.ConstraintRule):
    """Add the constraint violation as a smaller-better value column."""

    def apply(self, population):
        f = np.asarray(population.get_array("f"), dtype=float)
        cv = np.asarray(population.get_array("cv"), dtype=float)
        return np.zeros(len(cv)), np.column_stack([f, cv])


optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    comparator=sl.comparator.NSGA2(
        constraint_rule=ViolationAsObjective(),
    ),
    initializer=sl.initializer.LHS(12, 8),
    termination=max_fe(20),
)
with optimizer.create_runtime(seed=0) as runtime:
    state = runtime.run()
print(len(state.archive))
```

Built-in rules are `sl.comparator.constraint_rule.FeasibilityFirst(eps_cv=0.0)` (the default), `sl.comparator.constraint_rule.Penalty(weight=10.0)` (one tier, penalized objective values), and
`sl.comparator.constraint_rule.StochasticRanking(pf=0.45)` (Runarsson and Yao's stochastic ranking, which borrows the comparator's objective ranking through `rank_objectives`).

## Augmented Lagrangian with a controller

A rule can read raw `g` and use the problem constraints' thresholds. This
example, including its controller, assumes constraints of the form
`g <= threshold`. Its multipliers are parameters of the rule; a controller
updates them at commit points with `SetParameter` on
`"comparator.constraint_rule"`.

```python
import numpy as np
import saealib as sl
from saealib import (
    InequalityConstraint,
    Optimizer,
    Problem,
    SetParameter,
    max_fe,
)
from saealib.core import Position
from saealib.component import runtime_parameters

problem = Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0, -2.0],
    ub=[2.0, 2.0],
    constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
)


@runtime_parameters("lam", "mu")
class AugmentedLagrangian(sl.comparator.constraint_rule.ConstraintRule):
    def __init__(self, lam, mu=1.0):
        self.lam = np.asarray(lam, dtype=float)
        self.mu = float(mu)

    def apply(self, population):
        f = np.asarray(population.get_array("f"), dtype=float)
        g = np.asarray(population.get_array("g"), dtype=float)
        thresholds = np.array([c.threshold for c in self.problem.constraints])
        c = g - thresholds
        term = (np.maximum(0.0, self.lam + self.mu * c) ** 2 - self.lam**2)
        penalty = term.sum(axis=1) / (2.0 * self.mu)
        return np.zeros(len(c)), f - penalty[:, None] * self.direction


class UpdateMultipliers(sl.controller.Controller):
    def __init__(self, every=1):
        self.every = every

    def decide(self, state):
        if state.gen == 0 or state.gen % self.every:
            return ()
        rule = state.tree[Position.parse("comparator.constraint_rule")]
        archive = state.archive.extract(np.arange(len(state.archive)))
        best = int(state.comparator.sort_population(archive)[0])
        g = np.asarray(archive.get_array("g")[best], dtype=float)
        thresholds = np.array([c.threshold for c in state.problem.constraints])
        lam = np.maximum(0.0, rule.lam + rule.mu * (g - thresholds))
        return (SetParameter("comparator.constraint_rule", "lam", lam),)


optimizer = Optimizer(
    problem,
    strategy=sl.strategy.Direct(),
    comparator=sl.comparator.SingleObjective(
        constraint_rule=AugmentedLagrangian([0.0]),
    ),
    initializer=sl.initializer.LHS(20, 20),
    termination=max_fe(400),
)
runtime = optimizer.create_runtime(seed=0)
runtime.add_controller(UpdateMultipliers(every=1))
try:
    state = runtime.run()
    print(len(state.archive), runtime.optimizer.comparator.constraint_rule.lam)
finally:
    runtime.close()
```

## Related components

- [Constrained Optimization](../../tutorials/constraints.md): Defining constraints and configuring repair or violation aggregation
- [Problem](problem.md): Raw evaluation, feasibility, and the optimizer-owned settings
- [sl.comparator.Comparator](comparators.md): The `constraint_rule` whose `eps_cv` carries the search-time relaxation

## References

- {py:class}`sl.problem.ViolationAggregator`
- {py:class}`sl.repair.Repair`
- {py:class}`sl.repair.BoundReflect`
- {py:class}`sl.repair.BoundReinit`
- {py:class}`saealib.repair.Gradient`
- {py:class}`saealib.InequalityConstraint`
- {py:class}`saealib.EqualityConstraint`
- {py:func}`saealib.linear_epsilon_schedule`
- {py:func}`saealib.exponential_epsilon_schedule`
