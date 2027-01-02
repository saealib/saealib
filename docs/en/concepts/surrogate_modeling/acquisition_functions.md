---
primary_layer: layer3
page_type: concept
---

# AcquisitionFunction

A surrogate-assisted strategy passes a [sl.surrogate.Surrogate](surrogate.md)'s predictions and scores candidates with `sl.acquisition.AcquisitionFunction`.
`sl.acquisition.AcquisitionFunction` receives candidates, predictions, the archive, and prepared data, reads the decision's counters through `self.progress`, and does not know the Surrogate's internal implementation or the algorithm that produced the predictions.

## AcquisitionFunction's role

`sl.acquisition.AcquisitionFunction` requires `prepare(archive, rng=None)` and `evaluate(candidates_x, prediction, archive, rng=None, *, prepared=...) -> AcquisitionResult`.
The decision's counters (step, evaluation count, decision count, generation) are read through `self.progress`.
An `rng` passed to the call is always used. Without one, `prepare` and `evaluate` use the generator the run bound to the component; `sl.acquisition.PointwiseAcquisition` raises `ConfigurationError` when no run bound it.
`sl.acquisition.ParEGO` and `sl.acquisition.EHVI` also accept a constructor `rng`. Only a direct call of the method that draws, without an `rng` argument, uses it: `compute_reference` for `sl.acquisition.ParEGO` and `score` for `sl.acquisition.EHVI`. This also holds inside a run, so pass `rng` when you call these methods from your own component.
For pointwise criteria, the `sl.acquisition.PointwiseAcquisition` convenience base class splits this into two methods.

**`compute_reference(archive, rng=None) -> Any`**: On `sl.acquisition.PointwiseAcquisition`, computes a reference value used for scoring (such as the current best value) from the archive.
An acquisition function that doesn't use a reference value may return `None`.
Built-in acquisitions that derive a reference from archive objectives use only rows inside the bounds with finite objective values; when no such row remains, they raise `ValidationError` saying there is no row inside the bounds with finite objective values. Infinite predictions remain unusable for objective scoring.
For `sl.acquisition.ExpectedImprovement`, `sl.acquisition.EHVI`, `sl.acquisition.ParEGO`, `sl.acquisition.SMSEGO`, and `sl.acquisition.BatchExpectedImprovement`, an automatic reference uses only rows that are inside the bounds, have finite objective values, and are strictly feasible according to the problem's constraint definitions. Feasibility is decided from those definitions and the archive's `g` only; the comparator's search-time `eps_cv` and the aggregate `cv` never decide it. When it cannot be decided—no problem is bound while the archive holds constraint columns `g`, or a constrained problem is bound while the archive has no `g`—the acquisition uses every finite row inside the bounds without refusing the call and emits a `RuntimeWarning` that infeasible rows may have been used, explaining how to hold the acquisition as a component attribute or use `with standalone(acquisition, problem=problem):` to bind the problem, or supply an archive with `g`. An acquisition held as a component attribute is bound with its component and stays quiet; an acquisition created locally inside `evaluate` is unbound, uses all finite in-bounds rows, and emits the same warning. If no feasible row exists, these acquisitions score finite predictions 1 and non-finite predictions 0, so combining with a feasibility probability leaves that probability. `sl.acquisition.EHVI` and `sl.acquisition.SMSEGO` still compute an automatic hypervolume reference point from all finite in-bounds rows while taking only feasible rows for the Pareto front. A fixed `reference=` on `sl.acquisition.ExpectedImprovement` wins in every case, also without a feasible row, and emits no warning; a user-supplied `reference_point` is preserved. For `rank_weighted_combine`, tied scores receive the same rank, so candidate order does not leak into the combined score.

**`score(prediction, reference, rng=None) -> np.ndarray`**: On `sl.acquisition.PointwiseAcquisition`, computes a score from `SurrogatePrediction` and the reference value.
As with saealib's overall convention, a higher score is better.

`compute_reference()` receives no counters as an argument; a component reads them through `self.progress`. `sl.acquisition.LowerConfidenceBound` overrides `prepare(archive, rng=None)` to resolve its optional `beta_schedule` from `self.progress.decision_count`; whatever it returns still flows into `score()` as `reference`.

A class that defines `evaluate()` or `score()` declares two class attributes. Without them it raises `ConfigurationError` when it is defined, and the message contains the lines to choose from. A subclass that leaves both methods alone inherits the values.

- `accepts`: a tuple of the kinds of predictions the scoring can read: `"objective"` for objective values, `"score"` for labels or ranks where larger is better, and `"constraint"` for constraint values. Use `()` when the prediction is not read. With several quantities, map each quantity name to its kinds. The kind comes from `target_kind` of the [sl.surrogate.training_set.TrainingSet](training_set.md).
- `requires_uncertainty`: whether the scoring needs `SurrogatePrediction.std`.

`create_runtime()` and changes during a run refuse an acquisition function that would get a kind it does not read, or no uncertainty when it needs it. `sl.acquisition.Composite` takes both values from its parts; a subclass with its own `evaluate()` declares them and is checked on its own quantity as well as on its parts.

The optional `quantities` tuple names the {term}`prediction quantities <predicted quantity>` an acquisition function reads and defaults to `("objective",)`. An acquisition function whose quantity the surrogate manager is known not to provide is refused. Quantity names and their contents never change. Every other quantity stays readable by name. The bundled `evaluate()` methods read the declared quantity wherever they are called. A user's own `evaluate()` reads the quantity the prediction it is given points at. A direct call of `score()` also reads that quantity. In a `sl.acquisition.Composite`, each part receives its quantity under the name `"objective"`. A part that declares another quantity is refused.

A prediction built inside `score()` with `SurrogatePrediction(...)`, `dataclasses.replace(...)`, or `select_quantity()` is a new prediction. Its `value` reads `"objective"` of that new prediction. Set `kind=` on a built quantity when its values differ in kind from what is being scored.

```python
import numpy as np
import saealib as sl

class ValueMean(sl.acquisition.MeanPrediction):
    quantities = ("value",)
    accepts = ("objective", "score")

prediction = sl.surrogate.SurrogatePrediction({
    "objective": sl.surrogate.PredictedQuantity(np.array([[10.0], [20.0]])),
    "value": sl.surrogate.PredictedQuantity(np.array([[2.0], [1.0]])),
})
scores = ValueMean().evaluate(
    np.zeros((2, 1)), prediction, None, rng=np.random.default_rng(0)
).scores
print(scores)  # [-2. -1.]
```

`direction_sensitive: bool` (default `True`) indicates whether the score follows the direction of the objectives.
Acquisition functions with no notion of objective direction, such as feasibility probability, set `direction_sensitive = False`; the length of a `direction` passed to them is then not checked.

## Built-in AcquisitionFunctions

| Class | Characteristics | `accepts` | `requires_uncertainty` |
|---|---|---|---|
| `sl.acquisition.MeanPrediction` | The simplest acquisition function, using only the predictive mean | objective, score | `False` |
| `sl.acquisition.ExpectedImprovement` | Expected Improvement (EI) {cite}`jones1998ego` | objective | `True` |
| `sl.acquisition.BatchExpectedImprovement` | Joint EI with batch diversity for qEI-style selection | objective | `True` |
| `sl.acquisition.LowerConfidenceBound` | Lower Confidence Bound (LCB) {cite}`srinivas2012gpucb` | objective, score | `True` |
| `sl.acquisition.MaxUncertainty` | The larger the predictive uncertainty, the better (exploration-leaning) | all three | `True` |
| `sl.acquisition.EHVI` | Expected Hypervolume Improvement {cite}`emmerich2006ehvi,hupkens2015ehvi,daulton2020ehvi`. For multi-objective use | objective | `True` |
| `sl.acquisition.SMSEGO` | An SMS-EMOA-style hypervolume indicator (SMS-EGO, proposed by Ponweiser et al., 2008). For multi-objective use | objective | `True` |
| `sl.acquisition.ParEGO` | ParEGO via random scalarization {cite}`knowles2006parego,chugh2020scalarizing`. For multi-objective use | objective | `True` |
| `sl.acquisition.ProbabilityOfFeasibility` | Feasibility probability for a single constraint {cite}`schonlau1997pof,gelbart2014pof` | objective, constraint | `True` |
| `sl.acquisition.ProductOfFeasibility` | Product of feasibility probabilities across multiple constraints {cite}`gelbart2014pof` | objective, constraint | `True` |
| `sl.acquisition.Novelty` | Mean distance to the nearest archive points | — | `False` |
| `sl.acquisition.InverseDensity` | Inverse archive neighborhood density | — | `False` |
| `sl.acquisition.MaximinDistance` | Candidate and archive diversity criterion | — | `False` |

The uncertainty-based acquisitions in the table have `requires_uncertainty=True`.
Archive-based acquisitions (`sl.acquisition.Novelty`, `sl.acquisition.InverseDensity`, and `sl.acquisition.MaximinDistance`) do not require predictive uncertainty.
To use an uncertainty-based acquisition function, the `sl.surrogate.Surrogate` it's paired with must return `std` (`provides_uncertainty=True`). Joint batch acquisitions additionally require a candidate covariance or another explicit joint posterior representation; see the examples for a deterministic implementation of that contract.
Among the built-in surrogates, `sl.surrogate.SklearnGPR` and `sl.surrogate.Kriging` satisfy this.
`sl.acquisition.BatchExpectedImprovement` needs candidate correlations from `sl.surrogate.Kriging(joint_covariance=True)` for a single objective; with the default `joint_covariance=False`, `covariance` is `None` and candidates are treated as independent.
See the uncertainty-support table in [sl.surrogate.Surrogate](surrogate.md) for details.

`sl.acquisition.MaxUncertainty`/`sl.acquisition.ProbabilityOfFeasibility`/`sl.acquisition.ProductOfFeasibility` have `direction_sensitive = False`.
This is because the magnitude of uncertainty or a feasibility probability has no notion of maximizing vs. minimizing direction.

`sl.acquisition.ProbabilityOfFeasibility`/`sl.acquisition.ProductOfFeasibility` are used paired with a regression surrogate that predicts a constraint value `g`, not with a classifier: the label of `sl.surrogate.training_set.FeasibilityClassification` marks feasible rows with 1, the opposite direction from `g`, where smaller is better. Both refuse predictions of labels or ranks (`"score"`); to rank rows by a learned feasibility label, use a classification model with `sl.acquisition.MeanPrediction`.
When bound to a problem with constraints, each predicted column uses that constraint's `feasible_intervals()`: an inequality `g(x) <= threshold` uses `Phi((threshold - mu) / sigma)`, an equality constraint `|h(x)| <= tolerance` uses the probability of the interval `[-tolerance, tolerance]`, and several intervals are summed, with the column order following the constraint order. Without a bound problem or without constraints on it, the boundary remains 0.
Objective predictions are accepted without constraints; with constraints they are refused unless `constraint_idx` or `constraint_indices` names the constraint that the predicted objective itself is constrained by.
A constraint class that overrides `violation_from_value()` must also state `feasible_intervals()` when it is used with `sl.acquisition.ProbabilityOfFeasibility`, `sl.acquisition.ProductOfFeasibility`, or `sl.repair.Gradient`; see [Constraints and violation aggregation](../problem_and_ranking/constraints.md).
Use `sl.acquisition.ProbabilityOfFeasibility(obj_idx=..., constraint_idx=...)` or `sl.acquisition.ProductOfFeasibility(constraint_indices=...)` when the predicted columns do not name the bound constraints one-to-one. Without `constraint_idx`, `sl.acquisition.ProbabilityOfFeasibility` accepts one column per constraint, or exactly one column when all constraints have the same feasible intervals; any other column count is refused, including when every threshold is 0; pass both `constraint_idx` and `obj_idx` to read a chosen column. It cannot notice that one of several constraints combined into one column was not learned. `sl.acquisition.ProductOfFeasibility` refuses one column for several constraints and names `sl.acquisition.ProbabilityOfFeasibility`. When `constraint_idx` is given and the prediction has two or more columns, `sl.acquisition.ProbabilityOfFeasibility` requires `obj_idx` to be given too: an explicit `0` counts as given, while an omitted `obj_idx` means column 0 elsewhere. Saved presets keep an omitted `obj_idx` distinct from an explicit `0`.
The typical usage is to extract training data with [sl.surrogate.training_set.TrainingSet](training_set.md)'s `sl.surrogate.training_set.ConstraintObjective`, and combine it with the objective-side acquisition function (e.g. EI) via `sl.acquisition.Composite`'s `product_combine`.

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    lambda x: np.sum(x**2),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0, -5.0],
    ub=[5.0, 5.0],
    constraints=[
        sl.InequalityConstraint(lambda x: x[0] - 1.0),
        sl.InequalityConstraint(lambda x: x[1] - 1.0),
    ],
)
gp_surrogate = sl.surrogate.SklearnGPR()
gp_g1 = sl.surrogate.SklearnGPR()
gp_g2 = sl.surrogate.SklearnGPR()
ei_manager = sl.surrogate.manager.Global(gp_surrogate, sl.surrogate.training_set.ArchiveObjective())
pof_manager = sl.surrogate.manager.Global(
    sl.surrogate.PerObjective([gp_g1, gp_g2]),
    sl.surrogate.training_set.ConstraintObjective(),
)
optimizer = sl.Optimizer(
    problem,
    surrogate=sl.surrogate.manager.Composite(
        {"objective": ei_manager, "feasibility": pof_manager}
    ),
    acquisition=sl.acquisition.Composite(
        {"objective": sl.acquisition.ExpectedImprovement(), "feasibility": sl.acquisition.ProductOfFeasibility()},
        sl.surrogate.manager.product_combine,
    ),
    termination=sl.max_fe(10),
)
```

## The meaning of weights and direction

`weights` is the importance of each objective, and `direction` says whether an objective is maximized (`+1`) or minimized (`-1`).
`sl.acquisition.MeanPrediction` and `sl.acquisition.CORSDistance` add up direction × weight × predicted mean over the objectives.
On a problem that minimizes both objectives, `sl.acquisition.MeanPrediction(weights=[2.0, 1.0])` gives a candidate predicted at `(1, 4)` the score `-6` and one at `(3, 1)` the score `-7`, so the first is preferred; without weights the second is.
`sl.acquisition.MaxUncertainty` adds up weight × standard deviation, without a direction.

Pass one finite, non-negative weight per objective. `sl.acquisition.MaxUncertainty` on a quantity of constraint values takes one per constraint.
An objective with weight `0` is left out of the sum, even where its prediction is `nan` or infinite, and at least one weight must be positive.
Other values raise `ValidationError`, and a wrong number of weights is refused by `create_runtime()` or when a change is applied. With a custom surrogate manager, or a custom training set of constraint values, the number is compared with the columns of the prediction at the first scoring, which raises `ValidationError`.
Weights do not apply to predicted labels or ranks, whose columns are not objectives.

`Problem.direction` is the only place where a run learns the direction. An acquisition function takes no `direction` in its constructor. `self.direction` is readable and cannot be assigned.
An acquisition function you create and call yourself has no problem: `self.direction` is `None` and every objective is minimized. The copy a run used keeps the direction of its problem after the run has ended. To maximize in a direct call, or to score in another direction, pass `direction` to `prepare()` and `evaluate()` with one `+1` or `-1` per objective; it counts for that call only, also for labels. An own `evaluate`, `score`, or `compute_reference` does not have to declare it; declare `direction=None` in `prepare` and `evaluate` if a static type checker asks for it. `sl.acquisition.Composite` hands it to its parts, and an own acquisition function that holds others passes `direction=self.direction` on.

When the prediction holds labels or ranks (see [sl.surrogate.training_set.TrainingSet](training_set.md)), `self.direction` is `+1` for every column while the strategy scores the candidates, because larger labels are better on every problem. An acquisition function that follows `self.direction`, built-in or custom, therefore needs no change for labels.

This holds in the thread that called the acquisition function, for as long as `score()` or `evaluate()` runs. Code that hands work to other threads reads `self.direction` first and passes the value on; read inside the other thread, it is the direction of the problem, and a passed `direction` is not visible.

```python
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import saealib as sl


class ThreadedMean(sl.acquisition.PointwiseAcquisition):
    """Scores blocks of candidates in several threads."""

    accepts = ("objective", "score")
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        direction = self.direction
        blocks = np.array_split(prediction.value, 4)
        with ThreadPoolExecutor() as pool:
            return np.concatenate(list(pool.map(lambda block: block @ direction, blocks)))
```

## Implementing a custom AcquisitionFunction

If you need a custom pointwise scoring scheme, subclass `sl.acquisition.PointwiseAcquisition` and implement `compute_reference()`/`score()`.
The archive may hold rows outside the bounds; take a best value only from rows whose `in_bounds` column is `True`.
The following example is a simple acquisition function that gives a higher score to candidates whose predictive mean falls further below a threshold.

```python
import saealib as sl


class ThresholdAcquisition(sl.acquisition.PointwiseAcquisition):
    """Gives a higher score to candidates whose predictive mean falls further below a threshold (assumes minimization)."""

    accepts = ("objective",)
    requires_uncertainty = False

    def __init__(self, threshold: float = 0.0):
        self.threshold = threshold

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        m = prediction.value[:, 0]
        return self.threshold - m
```

Combine it by passing it to `Optimizer(problem, acquisition=ThresholdAcquisition())` or by replacing the acquisition child with `ReplaceComponent`.

```{note}
`Optimizer.validate()` checks uncertainty support per prediction quantity. If an acquisition requires uncertainty and its matching surrogate does not provide it, validation reports an ERROR diagnostic.
```

## Related components

- [sl.surrogate.Surrogate](surrogate.md): The source of `SurrogatePrediction`. See here also for the uncertainty-support table
- [sl.surrogate.manager.SurrogateManager](surrogate_manager.md): Provides predictions to `sl.acquisition.AcquisitionFunction`
- [sl.surrogate.training_set.TrainingSet](training_set.md): Constraint data extraction paired with `sl.acquisition.ProbabilityOfFeasibility`/`sl.acquisition.ProductOfFeasibility`
- [sl.strategy.OptimizationStrategy](../execution_and_evaluation/strategies.md): Places the acquisition in a strategy's scored {term}`flow <flow>`

## References

- {py:class}`sl.acquisition.AcquisitionFunction`
- {py:class}`sl.acquisition.PointwiseAcquisition`
- {py:class}`sl.acquisition.MeanPrediction`
- {py:class}`sl.acquisition.ExpectedImprovement`
- {py:class}`sl.acquisition.BatchExpectedImprovement`
- {py:class}`sl.acquisition.LowerConfidenceBound`
- {py:class}`sl.acquisition.MaxUncertainty`
- {py:class}`saealib.acquisition.EHVI`
- {py:class}`saealib.acquisition.SMSEGO`
- {py:class}`saealib.acquisition.ParEGO`
- {py:class}`sl.acquisition.ProbabilityOfFeasibility`
- {py:class}`sl.acquisition.ProductOfFeasibility`
- {py:func}`saealib.gp_ucb_beta_schedule`
