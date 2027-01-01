---
primary_layer: layer3
page_type: concept
---

# SurrogateManager

Where [Surrogate](surrogate.md) handles only fit/predict, `SurrogateManager` coordinates model fitting and batched prediction. An acquisition passed to the optimizer scores the returned predictions.

Pass a manager with `Optimizer(problem, surrogate=manager)` or replace it at runtime with `ReplaceComponent("strategy.surrogate_manager", manager)`.
Passing a bare `Surrogate` as `surrogate=` wraps it in the default manager for the problem; pass a manager to choose its training data or accuracy evaluator.

On a constrained problem, the default manager learns the objective and all constraints on the main archive rows, whether the surrogate is omitted or a bare model is given, across `minimize`, `maximize`, `Optimizer`, and runtime assembly. Its default status is recorded when the framework creates it and kept through copies and presets until a setting changes; settings added to that manager (such as `n_neighbors`, `transform`, or `accuracy_evaluator`) are preserved and treated as an explicit manager. The target list chosen by the library for the default manager keeps that origin through setting edits, model replacements, copies, and presets, so objective-only fallback remains available; only a user-written `targets` list ends it. An explicit manager is honored as configured; when it does not learn the constraints, preparation reports a `constraints_not_learned` warning. For the default manager, when a model's `check_fit` refuses the constraint columns but accepts the objective columns, when the model returns only the number of objective columns although objectives and constraints were requested, or when the rows the model would receive cannot fit a constraint column (no finite value; a single finite row for RBF; too few or affinely dependent rows for the polynomial basis of `CubicKernel`, `ThinPlateSplineKernel`, or `polynomial_degree=1`; fewer than two rows for `SklearnLGBMSurrogate`; or no row finite in every column for a joint-output model), the manager learns objective values from all their rows and warns once for that model with `constraint_learning_fallback` naming `LocalSurrogateManager(model)` to keep objective-only learning without the warning and `PerObjectiveSurrogate([...])` to learn the constraints too. Replacing the model asks the new model again and warns again if it also falls back. For the default manager, `TorchSurrogate.check_fit` reads the target width only from an exact `nn.Linear` or an exact `nn.Sequential` whose last module is an exact `nn.Linear`, gives no width for other modules or for a subclass that overrides `predict`, and refuses a readable mismatch before any fit, while a model that returns only objective columns is detected from its prediction and refitted on the objective with the rows objective-only learning would use. An explicit manager that names constraint targets its model refuses is rejected before the run with `check_fit_refused`; when its model returns only the objective columns, the run raises the prediction-shape error instead of falling back; both carry the same advice. When `fit` raises under the default manager while constraint targets are requested, the original exception propagates unchanged after a runtime warning naming those two alternatives; the warning does not replace the original exception when warnings are configured as errors. When objective-only fallback drops learned constraints, no partial constraint channel is exposed, including computed columns, and preparation reports a missing constraint channel when an acquisition reads it. Constraints marked `computed=True` are not learned and are evaluated directly for candidates without counting toward evaluation requests, using the evaluator payload including any `evaluation_adapter`, and their predicted standard deviation is zero even when the manager learns only the objective; when every constraint is computed the complete exact constraint channel is supplied even by a manager that learns only the objective. See [Constraints and violation aggregation](../problem_and_ranking/constraints.md).

## SurrogateManager's role

`SurrogateManager` coordinates training data, fitting, prediction, and accuracy reporting.

**`fit(archive, *, population=None, comparator=None, feature_encoder=None) -> None`**: Fits the surrogate for the current archive and working population.
A strategy calls it before a series of prediction calls.

**`predict(candidates_x, archive, *, refit=True, population=None, comparator=None, feature_encoder=None) -> SurrogatePrediction`**: Predicts candidates.
With `refit=True` (the default), the surrogate is retrained before prediction; `refit=False` reuses the latest fitted model when the archive has not changed.

**`last_accuracy: SurrogateAccuracy | None`**: The accuracy computed by the most recent fit or prediction. Covered in detail in [Surrogate accuracy evaluation and dynamic switching](surrogate_switching.md).
`reports_surrogate_accuracy` is the class attribute that declares whether the manager exposes this value.

**`on_generation_end(gen, archive)`**: An end-of-generation hook. The default implementation is a no-op; a custom manager can override it.

The manager receives feature inputs from the bound `Problem.space` and the strategy's optional `feature_encoder`.
`FeatureEncoder` is a `Protocol` exposed as `saealib.space.FeatureEncoder` and resolved as a service in `SearchSpace.services`.
Execution preparation selects an encoder when the prepared strategy consumes one. `VectorSpace` defaults to identity encoding and reports INFO with the source and reason; `PermutationSpace` and `SequenceSpace` use their built-in encodings and report a non-blocking WARNING recommending an explicit choice because encoding affects what the surrogate learns.
An encoder explicitly provided through `SearchSpace.services` takes priority and produces no default-selection diagnostic. `ObjectSpace` and custom spaces need to provide an encoder when the selected strategy consumes one.
Inspect diagnostics with `optimizer.diagnose()`. `Optimizer.validate()` returns ERROR findings only; INFO and WARNING remain in the diagnostic stream.

## Built-in SurrogateManagers

| Class | Approach |
|---|---|
| `GlobalSurrogateManager` | Fits globally once over the entire archive and predicts every candidate at once |
| `LocalSurrogateManager` | Fits locally per candidate, using its k nearest neighbors |
| `CompositeSurrogateManager` | Combines named prediction channels |
| `PairwiseSurrogateManager` | Predicts win rates with a pairwise-comparison surrogate |

`GlobalSurrogateManager(surrogate, training_set=None, accuracy_evaluator=None, *, targets=None)` uses `ArchiveObjectiveSet()` when `training_set` is omitted. With `targets`, it uses `AllRows()` and shared learning instead, and cannot be given with `training_set`.

`LocalSurrogateManager(surrogate, training_set=None, accuracy_evaluator=None, *, targets=None, n_neighbors=None)` uses `KNNObjectiveSet(n_neighbors=n_neighbors)` when both `training_set` and `targets` are omitted, with `n_neighbors` defaulting to 50. With `targets`, it uses `NearestRows(n_neighbors)` and candidate learning, and cannot be combined with `training_set`. Passing `training_set` and `n_neighbors` together is refused.
Because it reuses and refits the same `surrogate` instance across candidates, it isn't thread-safe.

`CompositeSurrogateManager(managers)` calls each named manager's `predict()` and returns a multi-channel `SurrogatePrediction`.
Use `CompositeAcquisition` to evaluate one acquisition per channel and combine the resulting score arrays with `product_combine` or `rank_weighted_combine(weights=None)`. `rank_weighted_combine` gives tied scores the same rank, so reordering candidates with equal scores does not change the combined score.

`PairwiseSurrogateManager(surrogate, training_set=None, n_ref=10)` uses `PairwiseComparisonSet()` when `training_set` is omitted. `n_ref` is a positive integer.

See [TrainingSet](training_set.md) and [Surrogate accuracy evaluation and dynamic switching](surrogate_switching.md), respectively, for details on each manager's `training_set`/`accuracy_evaluator` arguments.
Before fitting, a manager leaves rows with infinite objective or constraint targets out of data whose training set declares `target_kind` `"objective"` or `"constraint"`, and warns once per run with the count and the advice to raise an exception or return NaN with `on_failure="skip"` for a failed evaluation.

### Archive-based acquisitions

These acquisitions score candidate geometry directly against the archive and do not require a surrogate prediction.

| Class | Parameters | Meaning of the score |
|---|---|---|
| `NoveltyAcquisition` | `k=1` | Higher when the average distance to the k nearest archive points is larger |
| `InverseDensityAcquisition` | `eps=1.0` | The reciprocal of the ε-neighborhood density |
| `MaximinDistanceAcquisition` | None | The minimum distance among candidates plus the minimum distance to the archive |

## Targets, rows, and fit scopes

`SingleSurrogateManager` chooses what to predict with `targets` and which rows to learn from with `rows`. `GlobalSurrogateManager` and `LocalSurrogateManager` are shortcuts for two common pairs. When `targets` is omitted, they use `training_set` to choose the training data; in that path, constraint values, labels, ranks, and win rates are not transformed, and a transform set on a child surrogate numbers columns among that child's own outputs, so its only objective is column 0.
`targets` accepts `"f"` and `"g"` and expands each to all columns of the problem; constraints marked `computed=True` are omitted from the learned constraint columns and filled by direct evaluation. The example below predicts the objective and the constraint in one model.

```python
import numpy as np
from saealib import (
    GaussianKernel,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    InequalityConstraint,
    LHSInitializer,
    Optimizer,
    Problem,
    RBFSurrogate,
    max_fe,
)

problem = Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.asarray([-1.0]),
    lb=[-1.0, -1.0],
    ub=[1.0, 1.0],
    constraints=[InequalityConstraint(lambda x: float(x[0] + x[1] - 1.0))],
)
manager = GlobalSurrogateManager(
    RBFSurrogate(GaussianKernel()), targets=["f", "g"]
)
optimizer = Optimizer(
    problem,
    strategy=IndividualBasedStrategy(0.1, surrogate_manager=manager),
    initializer=LHSInitializer(8, 8),
    termination=max_fe(20),
)
runtime = optimizer.create_runtime(seed=0)
runtime.run()
result = runtime.result()
print(result.archive.get_array("f").shape[1], result.archive.get_array("g").shape[1])
```

`rows` decides the source and the rows used for learning. `AllRows()` takes every archive row, `PopulationRows()` takes the population, `NearestRows(k)` takes the `k` rows nearest to each candidate, and `NearestRows(k, around="population")` takes the rows nearest to the population; this last form can also be shared. A custom `RowSelector` returns row numbers into `data.x` from `select(data)`; `data.f` holds the matching objective columns, transformed by the selector's `f` setting. Distances use the row selector's own `x` transform, and a row selector nested in another row selector uses its own transform for its distances too.
`fit_scope` decides the learning unit: `"shared"` learns once and reuses the model for every candidate, while `"candidate"` learns for each candidate or candidate group. A custom `FitScope` returns one group label per candidate; the labels must place every candidate in exactly one group and NaN is refused for every dtype. `one_fit = True` marks a scope that learns once. `NearestRows(k)` without `around="population"` needs candidate scope and is refused with `"shared"` at preparation; `AllRows()` with candidate scope warns.
`accuracy_evaluator` requires a scope with `one_fit=True` and evaluates objective (`"f"`) targets alone. Preparation checks `check_fit` for that objective subset before a run. With `targets`, accuracy is computed once on the rows the row selector chooses from the common rows where every objective target column is finite. If the last fit covered other columns or rows, the manager first refits on those objective columns and common rows, including `post_fit`. When that selection is empty, `last_accuracy` is an empty `SurrogateAccuracy` instead of the previous value. A target list with no objective column, such as `targets=["g"]`, is refused at construction when `accuracy_evaluator` is given.

```python
from saealib import GaussianKernel, RBFSurrogate
from saealib.surrogate.rows import NearestRows
from saealib.surrogate.manager import SingleSurrogateManager

local = SingleSurrogateManager(
    RBFSurrogate(GaussianKernel()),
    targets=["f", "g"],
    rows=NearestRows(20),
    fit_scope="candidate",
)
shared = SingleSurrogateManager(
    RBFSurrogate(GaussianKernel()),
    targets=["f", "g"],
    rows=NearestRows(20, around="population"),
    fit_scope="shared",
)
```

Column subsets such as `"f[0]"`, `"cv"`, custom `PredictionTarget` classes, and placing a manager that uses `targets` inside `CompositeSurrogateManager` or another surrogate manager are not supported yet; preparation refuses nested targeted managers. `targets` and `training_set` cannot be given together.
For transforms in this path, see [Transforming values](transforms.md): `columns` in `with_transform(f=...)` (also on a child of `PerObjectiveSurrogate`) always names problem objectives when `targets` is used, and a transform without `columns` applies to every learned target column.

When a model returns `covariance` or `samples`, the manager keeps them for a channel when one fit covers all columns of that channel, even when another channel is learned in a separate fit. It refuses them when a fit spans several prediction channels or a channel is split across several fits; the error names the model, what it returned, and the fix: use targets of one kind, or make the model return `std` only. Candidate-by-candidate learning drops covariance and samples between candidates, as `LocalSurrogateManager` does.
When a manager that uses `targets` saves fitted state (`fit_scope.one_fit=True`), the model keeps it as ordinary instance attributes. A model with a fitted value in a `__slots__` attribute, including inherited slots and child models, is refused with its class name and attribute name. Candidate-by-candidate learning reuses the model immediately and does not save state.

## Extending SurrogateManager and archive-based acquisitions

If you need a custom prediction scheme, subclass `SurrogateManager` and implement `predict()` and `fit()` for the archive and feature inputs it uses.
A class that defines `predict()` declares two class attributes. Without them it raises `ConfigurationError` when it is defined, also when its base class is a built-in manager, and the message contains the lines to choose from. A manager that leaves `predict()` alone needs neither.

- `predicts`: what the predictions hold.
  - `"objective"`, `"score"` for labels or ranks where larger is better, or `"constraint"`.
  - `"training_set"`: the `target_kind` of the manager's `training_set`, for a `predict()` that passes on the predictions of a built-in manager.
  - `"unknown"`: not known in advance. Every returned channel then states it, as in `PredictionChannel(value, kind="score")`; a channel without `kind` raises `ConfigurationError` before it is scored.
  - A mapping from the names of all returned channels to these values, such as `{"objective": "objective", "rank": "score"}`.
- `provides_uncertainty`: `True`, `False`, `"unknown"`, or a mapping from channel names.

A single value describes the channel `"objective"` and every other channel that does not state its own `kind`. A channel that states a different `kind` from the declaration is refused before it is scored, except a channel marked `"objective"` under a declaration of `"score"`; return a new `PredictionChannel` if `predict()` converts the values. The mapping also tells `create_runtime()` which channels exist, so that an acquisition function for a missing one is refused before any evaluation.
Every call of `predict()` during a run applies the declaration to what it returns, also when a custom strategy calls it directly, and does not store labels or constraint values as objective values, whatever the name of their channel. A call outside a run gets the channels as they were returned; state `kind` on them for such a call. With `"unknown"` the acquisition functions are checked during the run instead of at the start.

```python
import numpy as np
from saealib import AcquisitionFunction, AcquisitionResult
from saealib.surrogate import (
    PredictionChannel,
    SurrogatePrediction,
)
from saealib.surrogate.manager import SurrogateManager


class NearestRankManager(SurrogateManager):
    """Predict the rank of the nearest archive row; larger is better."""

    predicts = {"rank": "score"}
    provides_uncertainty = False

    def fit(self, archive, **options):
        """Nothing to train."""

    def predict(self, candidates_x, archive, **options):
        x = archive.get_array("x")
        gain = archive.get_array("f")[:, 0] * self.problem.direction[0]
        rank = np.argsort(np.argsort(gain)).astype(float)
        distance = np.linalg.norm(candidates_x[:, None] - x[None], axis=2)
        nearest = distance.argmin(axis=1)
        channel = PredictionChannel(value=rank[nearest, None])
        return SurrogatePrediction(channels={"rank": channel})


class RankAcquisition(AcquisitionFunction):
    """Prefer candidates with a larger rank."""

    accepts = ("score",)
    requires_uncertainty = False
    channels = ("rank",)

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
    ):
        return AcquisitionResult(scores=prediction.channels["rank"].value[:, 0].copy())
```

A manager that wraps another manager and returns its predictions unchanged states `"unknown"` for both declarations; every channel the inner manager returns then carries its own `kind`.

```python
from saealib.surrogate.manager import SurrogateManager


class CachedManager(SurrogateManager):
    """Record fit calls and return the inner manager's predictions."""

    _child_roles = {"inner": "surrogate_manager"}
    predicts = "unknown"
    provides_uncertainty = "unknown"

    def __init__(self, inner):
        self.inner = inner

    def fit(self, archive, **options):
        self.inner.fit(archive, **options)

    def predict(self, candidates_x, archive, **options):
        return self.inner.predict(candidates_x, archive, **options)
```

Pass both to a strategy, for example `PreSelectionStrategy(20, 2, surrogate_manager=NearestRankManager(), acquisition=RankAcquisition())`.

For a custom archive-based criterion, subclass `AcquisitionFunction` and implement `prepare()` and `evaluate()`.

```python
import numpy as np
from saealib import AcquisitionFunction, AcquisitionResult


class ConstantAcquisition(AcquisitionFunction):
    """A minimal acquisition that assigns every candidate the same score."""

    accepts = ()
    requires_uncertainty = False

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
    ):
        return AcquisitionResult(scores=np.ones(len(candidates_x)))
```

With managers that use `targets`, the same extension points cover rows, models, and acquisitions. A custom `RowSelector` returns row numbers into `data.x` from `select(data)`, can read the matching objective columns in `data.f`, and may override `source(data)` to use the population instead of the archive.

```python
import numpy as np
from saealib.surrogate.rows import RowSelector


class CenterRows(RowSelector):
    """Use the k rows nearest to the center of the selected collection."""

    def __init__(self, k=5):
        self.k = k

    def select(self, data):
        center = np.mean(data.x, axis=0, keepdims=True)
        return np.argsort(data.distances(center)[0])[: self.k]
```

A custom `RegressionSurrogate` implements `fit`/`predict`. `check_fit(data)` receives `data.n_features` (the encoded width, or `None` when unknown) and `data.targets` (each has `name` and `levels`), and returns `True`, a reason string, or `None`. `PostFitSurrogate.check_fit` returns the inner model's answer. `PerObjectiveSurrogate.check_fit` checks its column count first, then asks each child about its single column with the same `n_features`; it returns the first refusal, or `None` when no child refuses and any child returns `None`. For a derived class that overrides `fit`, the bundled `check_fit` rule returns `None`; `TorchSurrogate.check_fit` also gives no answer when a derived class overrides `predict`.

```python
import numpy as np
from saealib import RegressionSurrogate, SurrogatePrediction


class MeanSurrogate(RegressionSurrogate):
    """Predict the training mean for every target column."""

    def fit(self, train_x, train_y):
        values = np.asarray(train_y, dtype=float).reshape(len(train_x), -1)
        self.mean = values.mean(axis=0)

    def predict(self, test_x):
        rows = len(np.atleast_2d(test_x))
        return SurrogatePrediction.objective(np.tile(self.mean, (rows, 1)))

    def check_fit(self, data):
        return "expects two target columns" if len(data.targets) != 2 else True
```

A custom `PointwiseAcquisition` can declare `channels = ("objective", "constraint")`, per-channel `accepts`, and `requires_uncertainty`; preparation checks the channels before a run.

```python
import numpy as np
from saealib import PointwiseAcquisition


class PenalizedMean(PointwiseAcquisition):
    """Prefer low objectives with small constraint violations."""

    channels = ("objective", "constraint")
    accepts = {
        "objective": ("objective",),
        "constraint": ("constraint",),
    }
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        gain = prediction.channels["objective"].value[:, 0] * self.problem.direction[0]
        violation = np.maximum(
            prediction.channels["constraint"].value, 0.0
        ).sum(axis=1)
        return gain - 10.0 * violation
```

## Related components

- [Surrogate](surrogate.md): The fit/predict implementation `SurrogateManager` coordinates
- [TrainingSet](training_set.md): Used by each `SurrogateManager` to extract training data
- [AcquisitionFunction](acquisition_functions.md): Scores the predictions in a scored strategy
- [Surrogate accuracy evaluation and dynamic switching](surrogate_switching.md): Details of `accuracy_evaluator`/`last_accuracy`
- [strategies](../execution_and_evaluation/strategies.md): Compose candidate generation, scoring, and evaluation planning

## References

- {py:class}`saealib.SurrogateManager`
- {py:class}`saealib.GlobalSurrogateManager`
- {py:class}`saealib.LocalSurrogateManager`
- {py:class}`saealib.CompositeSurrogateManager`
- {py:class}`saealib.PairwiseSurrogateManager`
- {py:class}`saealib.surrogate.manager.SingleSurrogateManager`
- {py:class}`saealib.surrogate.rows.RowSelector`
- {py:class}`saealib.surrogate.fit_scope.FitScope`
- {py:func}`saealib.product_combine`
- {py:func}`saealib.rank_weighted_combine`
- {py:class}`saealib.NoveltyAcquisition`
- {py:class}`saealib.InverseDensityAcquisition`
- {py:class}`saealib.MaximinDistanceAcquisition`
