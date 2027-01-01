---
primary_layer: layer3
page_type: concept
---

# TrainingSet

`sl.surrogate.manager.Global`/`sl.surrogate.manager.Local`/`sl.surrogate.manager.Pairwise` delegate building the training data to `sl.surrogate.training_set.TrainingSet`, a swappable component.
Pass it via the `training_set` argument.

## TrainingSet's role

The implementation boundary for `sl.surrogate.training_set.TrainingSet` is:

```python
build(
    archive,
    population,
    candidate_x=None,
    *,
    comparator=None,
    feature_encoder=None,
) -> TrainingData
```

`candidate_x` is the k-NN query center per candidate that `sl.surrogate.manager.Local` passes; `sl.surrogate.manager.Global` calls it with `None`.
`comparator` is needed by ranking-based sets and `feature_encoder` is supplied by the prepared manager when it encodes features.
`sl.surrogate.training_set.TrainingSet` is a component bound to the problem, so it reads the problem's constraints and space when building labels and features.

`TrainingData` is a dataclass holding `train_x` (normally shape `(n_train, dim)`; only `sl.surrogate.training_set.PairwiseComparison` uses `(n_train, 2*dim)`) and `train_y` (`(n_train, n_obj)` for regression, `(n_train,)` for classification or ranking).

The 9 built-in classes are organized along two orthogonal axes.

- **Data-source axis**: Where training data is drawn from — archive / population / k nearest neighbors / pairs / reference point
- **Labeling axis**: How values are assigned — raw objective value (regression) / binary classification / multi-level ranking / pairwise comparison

## What the predictions mean

A surrogate returns values in the unit of the `train_y` it was fitted on, so the training set decides how its predictions are read.

| Training set | Predictions are | Read as |
|---|---|---|
| `sl.surrogate.training_set.ArchiveObjective`, `sl.surrogate.training_set.KNNObjective` | Objective values | In the problem's direction |
| `sl.surrogate.training_set.FeasibilityClassification`, `sl.surrogate.training_set.TopKBipartition`, `sl.surrogate.training_set.LevelBased`, `sl.surrogate.training_set.PairwiseComparison`, `sl.surrogate.training_set.ReferencePointComparison` | Labels or ranks | Larger is better, on minimization and maximization problems alike |
| `sl.surrogate.training_set.ConstraintObjective`, `sl.surrogate.training_set.KNNConstraintObjective` | Constraint values | By `sl.acquisition.ProbabilityOfFeasibility` or `sl.acquisition.ProductOfFeasibility` |

A training set declares this with the class attribute `target_kind`: `"objective"` for objective values, `"score"` for labels or ranks, and `"constraint"` for constraint values.
There is no default. A class that defines `build()` without declaring `target_kind` raises `ConfigurationError` when it is defined, and the message contains the lines to choose from. This also applies when the base class declares it, because the value of the base describes the `build()` of the base.
A subclass that leaves `build()` alone inherits the value. A class that takes `build()` from one training set and `target_kind` from another is refused until it declares its own.
An abstract class, one with methods marked `@abstractmethod`, may leave the declaration to its first concrete subclass.
Any other value is refused when the class is defined. `create_runtime()` and a change during a run check what is not known at that point: a value computed by a property, set on an instance, or given as a dataclass `field()`, and a `build()` assigned to the class later. A `target_kind` that cannot be read, such as a property that raises `AttributeError`, is refused there too.
`sl.surrogate.training_set.ArchiveObjective` and `sl.surrogate.training_set.KNNObjective` count as labels when they are used with a `sl.surrogate.ComparisonSurrogate`. Set `target_kind = "objective"` in a subclass or on the instance when such a surrogate predicts the objective itself, for example an objective that is 0 or 1.
A `"score"` training set also declares `learns_constraints = True` when its labels or ranks use the problem's constraints. The bundled score sets set it to `True`; a custom score set that reads only objective values leaves it `False`, and preparation then reports `constraints_not_learned` for an explicit manager that uses it.

Labels and constraint values guide which candidates are evaluated, but they are never stored as objective values.
`create_runtime()` and changes during a run raise `ConfigurationError` or refuse the change when such predictions meet a part that needs objective values: `sl.strategy.GenerationBased` with `gen_ctrl > 0`, `sl.feedback.Predicted`, and the acquisitions that compare predictions with the archive (`sl.acquisition.ExpectedImprovement`, `sl.acquisition.BatchExpectedImprovement`, `sl.acquisition.EHVI`, `sl.acquisition.SMSEGO`, `sl.acquisition.ParEGO`).
Use them with `sl.strategy.PreSelection` or `sl.strategy.IndividualBased`: labels with an acquisition such as `sl.acquisition.MeanPrediction`, and constraint values with `sl.acquisition.ProbabilityOfFeasibility` or `sl.acquisition.ProductOfFeasibility`.
`sl.acquisition.MeanPrediction`, `sl.acquisition.CORSDistance`, and `sl.acquisition.LowerConfidenceBound` are refused for constraint values, also when `sl.acquisition.MeanPrediction` is only the default: they follow the direction of the objectives, which on a maximization problem prefers the largest violation.
Inside a `sl.acquisition.Composite` each acquisition is checked against the quantity it reads, so `sl.acquisition.MeanPrediction` on an objective quantity and `sl.acquisition.ProbabilityOfFeasibility` on a constraint quantity work together.
A custom acquisition states the kinds it reads with [`accepts`](acquisition_functions.md) and the quantities it reads with `quantities`, and is refused for the others; one for constraint values gives higher scores to smaller values.
A subclass of an acquisition that compares with the archive is refused as long as it uses the built-in `score()` or the built-in reference from the archive, also through `super()` and whatever `accepts` and `quantities` say; overriding both `score()` and `compute_reference()` without calling them makes it a custom one.
A custom surrogate manager with its own `predict()` declares what it returns with `predicts`, and is checked the same way; see [sl.surrogate.manager.SurrogateManager](surrogate_manager.md). With `predicts = "unknown"` the check runs before the scoring and raises `ConfigurationError` during the run.

## Correspondence with literature patterns

| Pattern | Source | Corresponding class |
|---|---|---|
| P1 CA-LLSO | {cite}`wei2021callso` | `sl.surrogate.training_set.LevelBased` |
| P2 CPS-MOEA | {cite}`zhang2018cpsmoea` | `sl.surrogate.training_set.TopKBipartition` |
| P3 Pairwise SAEA | {cite}`hao2024pairwise` | `sl.surrogate.training_set.PairwiseComparison` |
| P4 SAPSO pbest | (general) | `sl.surrogate.training_set.ReferencePointComparison` |
| P5 CSEA / pre-selection | (general) | `sl.surrogate.training_set.KNNObjective`, `sl.surrogate.training_set.ArchiveObjective` |
| P6 Constraint BO | {cite}`regis2005cors,letham2019constraintbo` | `sl.surrogate.training_set.ConstraintObjective`, `sl.surrogate.training_set.KNNConstraintObjective` |

## Built-in TrainingSets

| Class | Parameters | Description |
|---|---|---|
| `sl.surrogate.training_set.ArchiveObjective` | None | Uses the entire archive with raw objective values. `sl.surrogate.manager.Global`'s default |
| `sl.surrogate.training_set.KNNObjective` | `n_neighbors=50` | The k nearest archive points to `candidate_x`. `sl.surrogate.manager.Local`'s default |
| `sl.surrogate.training_set.ConstraintObjective` | None | Uses the entire archive with raw constraint values `g` |
| `sl.surrogate.training_set.KNNConstraintObjective` | `n_neighbors=50` | The k-NN version of `sl.surrogate.training_set.ConstraintObjective` |
| `sl.surrogate.training_set.FeasibilityClassification` | `source="archive"` | Binary classification labels from the per-constraint feasibility decision |
| `sl.surrogate.training_set.TopKBipartition` | `source="archive", top_ratio=0.5` | After sorting, labels the top `floor(n * top_ratio)` as label=1 and the rest as label=0 |
| `sl.surrogate.training_set.LevelBased` | `source="population", n_levels=5` | After sorting, assigns multi-level labels across `n_levels` equally divided groups |
| `sl.surrogate.training_set.PairwiseComparison` | `source="archive", n_pairs=None` | Pairs up two points and labels the win/loss of their comparison |
| `sl.surrogate.training_set.ReferencePointComparison` | `ref_source="population_best"` | A binary label for whether an archive point dominates a reference point |

`sl.surrogate.training_set.ConstraintObjective`/`sl.surrogate.training_set.KNNConstraintObjective` raise `ValidationError` if the problem has no constraints (`archive.g` has 0 columns). They leave out constraints marked `computed=True`, since those are evaluated directly for candidates; local leave-one-out accuracy fits also use only the remaining constraint columns. When every constraint is computed they raise because no constraint column remains to learn.

`sl.surrogate.training_set.FeasibilityClassification` labels a sample feasible when every per-constraint violation in `g` is zero after its own tolerance, the same decision `Result` and the summary history use; this includes constraints marked `computed=True`. When the bound problem exposes no constraints, it falls back to `cv <= 0`.

Classes with a `source` argument (`sl.surrogate.training_set.FeasibilityClassification`/`sl.surrogate.training_set.TopKBipartition`/`sl.surrogate.training_set.LevelBased`/`sl.surrogate.training_set.PairwiseComparison`) all raise `ValidationError` if `source="population"` is specified while `population=None`.
Ranking-based sets also raise `ValidationError` when no comparator is available.
Population rows without a value, such as `sl.algorithm.PSO` particles that were not evaluated, are left out of `source="population"` and `ref_source="population_best"`; when no row has a value, the archive is used.
An infinite objective or constraint target is an evaluated value, but the numeric training sets (`sl.surrogate.training_set.ArchiveObjective`, `sl.surrogate.training_set.KNNObjective`, `sl.surrogate.training_set.ConstraintObjective`, `sl.surrogate.training_set.KNNConstraintObjective`) leave out rows with an infinite target before selecting neighbors, so a k-nearest set still returns `k` rows with finite targets. Label, rank, and pair sets keep those rows. A manager applies the same finite-target filter to a custom training set based on its declared `target_kind`: `"objective"` and `"constraint"` leave infinite targets out, while `"score"` keeps them. When no finite row remains, it raises `ValidationError` saying that all objective values are infinite. Once per run, leaving rows out emits a `RuntimeWarning` with their count and the advice to raise an exception for a failed evaluation, or to return NaN together with `on_failure="skip"`.
A model that learns the numbers does not learn where the infinite values lie, so it does not steer candidates away from them; state such a region as a constraint, or use a training set of labels.

`sl.surrogate.training_set.PairwiseComparison` builds an array of shape `(n_pairs, 2*dim)` by concatenating `train_x = [x_a, x_b]` for each pair `(a, b)`, applying the constraint rule once to the source rows, deciding pairs in different tiers by tier, and comparing two rows of one tier as a two-row group; it labels `1` if a beats or ties b and `0` otherwise.
The order inside each pair is drawn from the component's random stream, so the labels do not depend on the order of the source rows. With ties or a small `n_pairs`, all labels can still be equal.
This keeps crowding elsewhere in the set from deciding a pair's label.
`sl.surrogate.training_set.ReferencePointComparison` chooses its reference row as `comparator.sort_population(ref_source)[0]` and labels archive rows against that row with the same whole-set rule application and two-row same-tier comparison.
If `n_pairs=None`, every pair, `n*(n-1)/2` of them, is used; when `n_pairs` is smaller, pairs are sampled with the component's bound random stream.

```{warning}
`sl.surrogate.training_set.PairwiseComparison`'s `train_x` has the special shape `(n_pairs, 2*dim)`, incompatible in shape with a standard regression surrogate such as `sl.surrogate.RBF`.
It needs to be paired with a dedicated pairwise-comparison surrogate from the [sl.surrogate.ComparisonSurrogate](surrogate.md) family.
```

Unlike `sl.surrogate.training_set.PairwiseComparison`, `sl.surrogate.training_set.ReferencePointComparison`'s `train_x` is only `(n_archive, dim)`, so it's compatible with `sl.surrogate.manager.Global`/`sl.surrogate.manager.Local`.

## Implementing a custom TrainingSet

If you need a custom training-data extraction scheme, subclass `sl.surrogate.training_set.TrainingSet`, declare `target_kind`, and implement `build()`.
The following example is an implementation that uses only the most recently added `k` entries as training data.

```python
import saealib as sl
from saealib import TrainingData


class RecentKSet(sl.surrogate.training_set.TrainingSet):
    """Uses only the most recently added k entries as training data."""

    target_kind = "objective"

    def __init__(self, k: int = 20):
        self.k = k

    def build(
        self,
        archive,
        population,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ):
        x = archive.get_array("x")[-self.k :]
        y = archive.get_array("f")[-self.k :]
        return TrainingData(train_x=x, train_y=y)
```

`target_kind` follows from what `train_y` holds. Here a regression surrogate learns labels, and larger predictions are preferred on every problem:

```python
import numpy as np
import saealib as sl
from saealib import TrainingData


class BetterHalfSet(sl.surrogate.training_set.ArchiveObjective):
    """Label the better half of the archive on the first objective as 1."""

    target_kind = "score"

    def build(
        self,
        archive,
        population,
        candidate_x=None,
        *,
        comparator=None,
        feature_encoder=None,
    ):
        data = super().build(archive, population, feature_encoder=feature_encoder)
        gain = data.train_y[:, 0] * self.problem.direction[0]
        labels = (gain >= np.median(gain)).astype(float)
        return TrainingData(train_x=data.train_x, train_y=labels[:, None])
```

## Related components

- [sl.surrogate.manager.SurrogateManager](surrogate_manager.md): The managers with a `training_set` argument
- [sl.surrogate.Surrogate](surrogate.md): Where `TrainingData` is passed. `sl.surrogate.training_set.PairwiseComparison` needs to be paired with the `sl.surrogate.ComparisonSurrogate` family
- [sl.comparator.Comparator](../problem_and_ranking/comparators.md): The sorting and comparison used by `sl.surrogate.training_set.TopKBipartition`/`sl.surrogate.training_set.LevelBased`/`sl.surrogate.training_set.PairwiseComparison`/`sl.surrogate.training_set.ReferencePointComparison`

## References

- {py:class}`sl.surrogate.training_set.TrainingSet`
- {py:class}`saealib.TrainingData`
- {py:class}`saealib.surrogate.training_set.ArchiveObjective`
- {py:class}`saealib.surrogate.training_set.KNNObjective`
- {py:class}`saealib.surrogate.training_set.ConstraintObjective`
- {py:class}`saealib.surrogate.training_set.KNNConstraintObjective`
- {py:class}`saealib.surrogate.training_set.FeasibilityClassification`
- {py:class}`saealib.surrogate.training_set.TopKBipartition`
- {py:class}`saealib.surrogate.training_set.LevelBased`
- {py:class}`saealib.surrogate.training_set.PairwiseComparison`
- {py:class}`saealib.surrogate.training_set.ReferencePointComparison`
