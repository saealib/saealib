---
primary_layer: layer3
page_type: concept
---

# AcquisitionFunction

A surrogate-assisted strategy passes a [Surrogate](surrogate.md)'s predictions and scores candidates with `AcquisitionFunction`.
`AcquisitionFunction` receives candidates, predictions, the archive, and prepared data, reads the decision's counters through `self.progress`, and does not know the Surrogate's internal implementation or the algorithm that produced the predictions.

## AcquisitionFunction's role

`AcquisitionFunction` requires `prepare(archive, rng=None)` and `evaluate(candidates_x, prediction, archive, rng=None, *, prepared=...) -> AcquisitionResult`.
The decision's counters (step, evaluation count, decision count, generation) are read through `self.progress`.
An `rng` passed to the call is always used. Without one, `prepare` and `evaluate` use the generator the run bound to the component; `PointwiseAcquisition` raises `ConfigurationError` when no run bound it.
`ParEGOAcquisition` and `EHVIAcquisition` also accept a constructor `rng`. Only a direct call of the method that draws, without an `rng` argument, uses it: `compute_reference` for `ParEGOAcquisition` and `score` for `EHVIAcquisition`. This also holds inside a run, so pass `rng` when you call these methods from your own component.
For pointwise criteria, the `PointwiseAcquisition` convenience base class splits this into two methods.

**`compute_reference(archive, rng=None) -> Any`**: On `PointwiseAcquisition`, computes a reference value used for scoring (such as the current best value) from the archive.
An acquisition function that doesn't use a reference value may return `None`.
Built-in acquisitions that derive a reference from archive objectives use only rows inside the bounds with finite objective values; when no such row remains, they raise `ValidationError` saying there is no row inside the bounds with finite objective values. Infinite predictions remain unusable for objective scoring.
For `ExpectedImprovement`, `EHVIAcquisition`, `ParEGOAcquisition`, `SMSEGOAcquisition`, and `BatchExpectedImprovement`, an automatic reference uses only rows that are inside the bounds, have finite objective values, and are strictly feasible according to the problem's constraint definitions. Feasibility is decided from those definitions and the archive's `g` only; the comparator's search-time `eps_cv` and the aggregate `cv` never decide it. When it cannot be decided—no problem is bound while the archive holds constraint columns `g`, or a constrained problem is bound while the archive has no `g`—the acquisition uses every finite row inside the bounds without refusing the call and emits a `RuntimeWarning` that infeasible rows may have been used, explaining how to hold the acquisition as a component attribute or use `with standalone(acquisition, problem=problem):` to bind the problem, or supply an archive with `g`. An acquisition held as a component attribute is bound with its component and stays quiet; an acquisition created locally inside `evaluate` is unbound, uses all finite in-bounds rows, and emits the same warning. If no feasible row exists, these acquisitions score finite predictions 1 and non-finite predictions 0, so combining with a feasibility probability leaves that probability. `EHVIAcquisition` and `SMSEGOAcquisition` still compute an automatic hypervolume reference point from all finite in-bounds rows while taking only feasible rows for the Pareto front. A fixed `reference=` on `ExpectedImprovement` wins in every case, also without a feasible row, and emits no warning; a user-supplied `reference_point` is preserved. For `rank_weighted_combine`, tied scores receive the same rank, so candidate order does not leak into the combined score.

**`score(prediction, reference, rng=None) -> np.ndarray`**: On `PointwiseAcquisition`, computes a score from `SurrogatePrediction` and the reference value.
As with saealib's overall convention, a higher score is better.

`compute_reference()` receives no counters as an argument; a component reads them through `self.progress`. `LowerConfidenceBound` overrides `prepare(archive, rng=None)` to resolve its optional `beta_schedule` from `self.progress.decision_count`; whatever it returns still flows into `score()` as `reference`.

A class that defines `evaluate()` or `score()` declares two class attributes. Without them it raises `ConfigurationError` when it is defined, and the message contains the lines to choose from. A subclass that leaves both methods alone inherits the values.

- `accepts`: a tuple of the kinds of predictions the scoring can read: `"objective"` for objective values, `"score"` for labels or ranks where larger is better, and `"constraint"` for constraint values. Use `()` when the prediction is not read. With several channels, map each channel name to its kinds. The kind comes from `target_kind` of the [TrainingSet](training_set.md).
- `requires_uncertainty`: whether the scoring needs `SurrogatePrediction.std`.

`create_runtime()` and changes during a run refuse an acquisition function that would get a kind it does not read, or no uncertainty when it needs it. `CompositeAcquisition` takes both values from its parts; a subclass with its own `evaluate()` declares them and is checked on its own channel as well as on its parts.

The optional `channels` tuple names the prediction channels an acquisition function reads and defaults to `("objective",)`. An acquisition function whose channel the surrogate manager is known not to provide is refused. Channel names and their contents never change. Every other channel stays readable by name. The bundled `evaluate()` methods read the declared channel wherever they are called. A user's own `evaluate()` reads the channel the prediction it is given points at. A direct call of `score()` also reads that channel. In a `CompositeAcquisition`, each part receives its channel under the name `"objective"`. A part that declares another channel is refused.

A prediction built inside `score()` with `SurrogatePrediction(...)`, `dataclasses.replace(...)`, or `select_channel()` is a new prediction. Its `value` reads `"objective"` of that new prediction. Set `kind=` on a built channel when its values differ in kind from what is being scored.

```python
import numpy as np
from saealib import MeanPrediction
from saealib.surrogate import PredictionChannel, SurrogatePrediction

class ValueMean(MeanPrediction):
    channels = ("value",)
    accepts = ("objective", "score")

prediction = SurrogatePrediction({
    "objective": PredictionChannel(np.array([[10.0], [20.0]])),
    "value": PredictionChannel(np.array([[2.0], [1.0]])),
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
| `MeanPrediction` | The simplest acquisition function, using only the predictive mean | objective, score | `False` |
| `ExpectedImprovement` | Expected Improvement (EI) {cite}`jones1998ego` | objective | `True` |
| `BatchExpectedImprovement` | Joint EI with batch diversity for qEI-style selection | objective | `True` |
| `LowerConfidenceBound` | Lower Confidence Bound (LCB) {cite}`srinivas2012gpucb` | objective, score | `True` |
| `MaxUncertainty` | The larger the predictive uncertainty, the better (exploration-leaning) | all three | `True` |
| `EHVIAcquisition` | Expected Hypervolume Improvement {cite}`emmerich2006ehvi,hupkens2015ehvi,daulton2020ehvi`. For multi-objective use | objective | `True` |
| `SMSEGOAcquisition` | An SMS-EMOA-style hypervolume indicator (SMS-EGO, proposed by Ponweiser et al., 2008). For multi-objective use | objective | `True` |
| `ParEGOAcquisition` | ParEGO via random scalarization {cite}`knowles2006parego,chugh2020scalarizing`. For multi-objective use | objective | `True` |
| `ProbabilityOfFeasibility` | Feasibility probability for a single constraint {cite}`schonlau1997pof,gelbart2014pof` | objective, constraint | `True` |
| `ProductOfFeasibility` | Product of feasibility probabilities across multiple constraints {cite}`gelbart2014pof` | objective, constraint | `True` |
| `NoveltyAcquisition` | Mean distance to the nearest archive points | — | `False` |
| `InverseDensityAcquisition` | Inverse archive neighborhood density | — | `False` |
| `MaximinDistanceAcquisition` | Candidate and archive diversity criterion | — | `False` |

The uncertainty-based acquisitions in the table have `requires_uncertainty=True`.
Archive-based acquisitions (`NoveltyAcquisition`, `InverseDensityAcquisition`, and `MaximinDistanceAcquisition`) do not require predictive uncertainty.
To use an uncertainty-based acquisition function, the `Surrogate` it's paired with must return `std` (`provides_uncertainty=True`). Joint batch acquisitions additionally require a candidate covariance or another explicit joint posterior representation; see the examples for a deterministic implementation of that contract.
Among the built-in surrogates, only `SklearnGPRSurrogate` satisfies this.
See the uncertainty-support table in [Surrogate](surrogate.md) for details.

`MaxUncertainty`/`ProbabilityOfFeasibility`/`ProductOfFeasibility` have `direction_sensitive = False`.
This is because the magnitude of uncertainty or a feasibility probability has no notion of maximizing vs. minimizing direction.

`ProbabilityOfFeasibility`/`ProductOfFeasibility` are used paired with a regression surrogate that predicts a constraint value `g`, not with a classifier: the label of `FeasibilityClassificationSet` marks feasible rows with 1, the opposite direction from `g`, where smaller is better. Both refuse predictions of labels or ranks (`"score"`); to rank rows by a learned feasibility label, use a classification model with `MeanPrediction`.
When bound to a problem with constraints, each predicted column uses that constraint's `feasible_intervals()`: an inequality `g(x) <= threshold` uses `Phi((threshold - mu) / sigma)`, an equality constraint `|h(x)| <= tolerance` uses the probability of the interval `[-tolerance, tolerance]`, and several intervals are summed, with the column order following the constraint order. Without a bound problem or without constraints on it, the boundary remains 0.
Objective predictions are accepted without constraints; with constraints they are refused unless `constraint_idx` or `constraint_indices` names the constraint that the predicted objective itself is constrained by.
A constraint class that overrides `violation_from_value()` must also state `feasible_intervals()` when it is used with `ProbabilityOfFeasibility`, `ProductOfFeasibility`, or `GradientRepair`; see [Constraints and violation aggregation](../problem_and_ranking/constraints.md).
Use `ProbabilityOfFeasibility(obj_idx=..., constraint_idx=...)` or `ProductOfFeasibility(constraint_indices=...)` when the predicted columns do not name the bound constraints one-to-one. Without `constraint_idx`, `ProbabilityOfFeasibility` accepts one column per constraint, or exactly one column when all constraints have the same feasible intervals; any other column count is refused, including when every threshold is 0; pass both `constraint_idx` and `obj_idx` to read a chosen column. It cannot notice that one of several constraints combined into one column was not learned. `ProductOfFeasibility` refuses one column for several constraints and names `ProbabilityOfFeasibility`. When `constraint_idx` is given and the prediction has two or more columns, `ProbabilityOfFeasibility` requires `obj_idx` to be given too: an explicit `0` counts as given, while an omitted `obj_idx` means column 0 elsewhere. Saved presets keep an omitted `obj_idx` distinct from an explicit `0`.
The typical usage is to extract training data with [TrainingSet](training_set.md)'s `ConstraintObjectiveSet`, and combine it with the objective-side acquisition function (e.g. EI) via `CompositeAcquisition`'s `product_combine`.

```python
import numpy as np
from saealib import (
    InequalityConstraint,
    MeanPrediction,
    Optimizer,
    Problem,
    max_fe,
)
from saealib.acquisition import (
    CompositeAcquisition,
    ExpectedImprovement,
    ProductOfFeasibility,
)
from saealib.surrogate.training_set import (
    ArchiveObjectiveSet,
    ConstraintObjectiveSet,
)
from saealib.surrogate.manager import (
    CompositeSurrogateManager,
    GlobalSurrogateManager,
    product_combine,
)
from saealib.surrogate import (
    PerObjectiveSurrogate,
    SklearnGPRSurrogate,
)

problem = Problem(
    lambda x: np.sum(x**2),
    dim=2,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0, -5.0],
    ub=[5.0, 5.0],
    constraints=[
        InequalityConstraint(lambda x: x[0] - 1.0),
        InequalityConstraint(lambda x: x[1] - 1.0),
    ],
)
gp_surrogate = SklearnGPRSurrogate()
gp_g1 = SklearnGPRSurrogate()
gp_g2 = SklearnGPRSurrogate()
ei_manager = GlobalSurrogateManager(gp_surrogate, ArchiveObjectiveSet())
pof_manager = GlobalSurrogateManager(
    PerObjectiveSurrogate([gp_g1, gp_g2]),
    ConstraintObjectiveSet(),
)
optimizer = Optimizer(
    problem,
    surrogate=CompositeSurrogateManager(
        {"objective": ei_manager, "feasibility": pof_manager}
    ),
    acquisition=CompositeAcquisition(
        {"objective": ExpectedImprovement(), "feasibility": ProductOfFeasibility()},
        product_combine,
    ),
    termination=max_fe(10),
)
```

## The meaning of weights and direction

`weights` is the importance of each objective, and `direction` says whether an objective is maximized (`+1`) or minimized (`-1`).
`MeanPrediction` and `CORSDistance` add up direction × weight × predicted mean over the objectives.
On a problem that minimizes both objectives, `MeanPrediction(weights=[2.0, 1.0])` gives a candidate predicted at `(1, 4)` the score `-6` and one at `(3, 1)` the score `-7`, so the first is preferred; without weights the second is.
`MaxUncertainty` adds up weight × standard deviation, without a direction.

Pass one finite, non-negative weight per objective. `MaxUncertainty` on a channel of constraint values takes one per constraint.
An objective with weight `0` is left out of the sum, even where its prediction is `nan` or infinite, and at least one weight must be positive.
Other values raise `ValidationError`, and a wrong number of weights is refused by `create_runtime()` or when a change is applied. With a custom surrogate manager, or a custom training set of constraint values, the number is compared with the columns of the prediction at the first scoring, which raises `ValidationError`.
Weights do not apply to predicted labels or ranks, whose columns are not objectives.

`Problem.direction` is the only place where a run learns the direction. An acquisition function takes no `direction` in its constructor. `self.direction` is readable and cannot be assigned.
An acquisition function you create and call yourself has no problem: `self.direction` is `None` and every objective is minimized. The copy a run used keeps the direction of its problem after the run has ended. To maximize in a direct call, or to score in another direction, pass `direction` to `prepare()` and `evaluate()` with one `+1` or `-1` per objective; it counts for that call only, also for labels. An own `evaluate`, `score`, or `compute_reference` does not have to declare it; declare `direction=None` in `prepare` and `evaluate` if a static type checker asks for it. `CompositeAcquisition` hands it to its parts, and an own acquisition function that holds others passes `direction=self.direction` on.

When the prediction holds labels or ranks (see [TrainingSet](training_set.md)), `self.direction` is `+1` for every column while the strategy scores the candidates, because larger labels are better on every problem. An acquisition function that follows `self.direction`, built-in or custom, therefore needs no change for labels.

This holds in the thread that called the acquisition function, for as long as `score()` or `evaluate()` runs. Code that hands work to other threads reads `self.direction` first and passes the value on; read inside the other thread, it is the direction of the problem, and a passed `direction` is not visible.

```python
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from saealib import PointwiseAcquisition


class ThreadedMean(PointwiseAcquisition):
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

If you need a custom pointwise scoring scheme, subclass `PointwiseAcquisition` and implement `compute_reference()`/`score()`.
The archive may hold rows outside the bounds; take a best value only from rows whose `in_bounds` column is `True`.
The following example is a simple acquisition function that gives a higher score to candidates whose predictive mean falls further below a threshold.

```python
from saealib import PointwiseAcquisition


class ThresholdAcquisition(PointwiseAcquisition):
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
`Optimizer.validate()` checks uncertainty support per prediction channel. If an acquisition requires uncertainty and its matching surrogate does not provide it, validation reports an ERROR diagnostic.
```

## Related components

- [Surrogate](surrogate.md): The source of `SurrogatePrediction`. See here also for the uncertainty-support table
- [SurrogateManager](surrogate_manager.md): Provides predictions to `AcquisitionFunction`
- [TrainingSet](training_set.md): Constraint data extraction paired with `ProbabilityOfFeasibility`/`ProductOfFeasibility`
- [OptimizationStrategy](../execution_and_evaluation/strategies.md): Places the acquisition in a strategy's scored flow

## References

- {py:class}`saealib.AcquisitionFunction`
- {py:class}`saealib.PointwiseAcquisition`
- {py:class}`saealib.MeanPrediction`
- {py:class}`saealib.ExpectedImprovement`
- {py:class}`saealib.BatchExpectedImprovement`
- {py:class}`saealib.LowerConfidenceBound`
- {py:class}`saealib.MaxUncertainty`
- {py:class}`saealib.EHVIAcquisition`
- {py:class}`saealib.SMSEGOAcquisition`
- {py:class}`saealib.ParEGOAcquisition`
- {py:class}`saealib.ProbabilityOfFeasibility`
- {py:class}`saealib.ProductOfFeasibility`
- {py:func}`saealib.gp_ucb_beta_schedule`
