---
primary_layer: layer3
page_type: concept
---

# SurrogateManager

Where [sl.surrogate.Surrogate](surrogate.md) handles only fit/predict, `sl.surrogate.manager.SurrogateManager` coordinates model fitting and batched prediction. An acquisition passed to the optimizer scores the returned predictions.

Pass a manager with `Optimizer(problem, surrogate=manager)` or replace it at runtime with `ReplaceComponent("strategy.surrogate_manager", manager)`.
Passing a bare `sl.surrogate.Surrogate` as `surrogate=` wraps it in the default manager for the problem; pass a manager to choose its training data or accuracy evaluator.

On a constrained problem, the default manager learns the objective and all constraints on the main archive rows, whether the surrogate is omitted or a bare model is given, across `minimize`, `maximize`, `Optimizer`, and runtime assembly. Its default status is recorded when the framework creates it and kept through copies and presets until a setting changes; settings added to that manager (such as `n_neighbors`, `transform`, or `accuracy_evaluator`) are preserved and treated as an explicit manager. The target list chosen by the library for the default manager keeps that origin through setting edits, model replacements, copies, and presets, so objective-only fallback remains available; only a user-written `targets` list ends it. An explicit manager is honored as configured; when it does not learn the constraints, {term}`preparation <preparation>` reports a `constraints_not_learned` warning. For the default manager, when a model's `check_fit` refuses the constraint columns but accepts the objective columns, when the model returns only the number of objective columns although objectives and constraints were requested, or when the rows the model would receive cannot fit a constraint column (no finite value; a single finite row for RBF; too few or affinely dependent rows for the polynomial basis of `sl.surrogate.rbf_kernel.Cubic`, `sl.surrogate.rbf_kernel.ThinPlateSpline`, or `polynomial_degree=1`; fewer than two rows for `sl.surrogate.SklearnLGBM`; or no row finite in every column for a joint-output model), the manager learns objective values from all their rows and warns once for that model with `constraint_learning_fallback` naming `surrogate.manager.Local(model)` to keep objective-only learning without the warning and `surrogate.PerObjective([...])` to learn the constraints too. Replacing the model asks the new model again and warns again if it also falls back. For the default manager, `sl.surrogate.Torch.check_fit` reads the target width only from an exact `nn.Linear` or an exact `nn.Sequential` whose last module is an exact `nn.Linear`, gives no width for other modules or for a subclass that overrides `predict`, and refuses a readable mismatch before any fit, while a model that returns only objective columns is detected from its prediction and refitted on the objective with the rows objective-only learning would use. An explicit manager that names constraint targets its model refuses is rejected before the run with `check_fit_refused`; when its model returns only the objective columns, the run raises the prediction-shape error instead of falling back; both carry the same advice. When `fit` raises under the default manager while constraint targets are requested, the original exception propagates unchanged after a runtime warning naming those two alternatives; the warning does not replace the original exception when warnings are configured as errors. When objective-only fallback drops learned constraints, no partial constraint quantity is exposed, including computed columns, and preparation reports a missing constraint quantity when an acquisition reads it. Constraints marked `computed=True` are not learned and are evaluated directly for candidates without counting toward evaluation requests, using the evaluator payload including any `evaluation_adapter`, and their predicted standard deviation is zero even when the manager learns only the objective; when every constraint is computed the complete exact constraint quantity is supplied even by a manager that learns only the objective. See [Constraints and violation aggregation](../problem_and_ranking/constraints.md).

## SurrogateManager's role

`sl.surrogate.manager.SurrogateManager` coordinates training data, fitting, prediction, and accuracy reporting.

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
| `sl.surrogate.manager.Global` | Fits globally once over the entire archive and predicts every candidate at once |
| `sl.surrogate.manager.Local` | Fits locally per candidate, using its k nearest neighbors |
| `sl.surrogate.manager.Composite` | Combines named {term}`prediction quantities <predicted quantity>` |
| `sl.surrogate.manager.Pairwise` | Predicts win rates with a pairwise-comparison surrogate |

`sl.surrogate.manager.Global(surrogate, training_set=None, accuracy_evaluator=None, *, targets=None)` uses `sl.surrogate.training_set.ArchiveObjective()` when `training_set` is omitted. With `targets`, it uses `sl.surrogate.rows.AllRows()` and shared learning instead, and cannot be given with `training_set`.

`sl.surrogate.manager.Local(surrogate, training_set=None, accuracy_evaluator=None, *, targets=None, n_neighbors=None)` uses `sl.surrogate.training_set.KNNObjective(n_neighbors=n_neighbors)` when both `training_set` and `targets` are omitted, with `n_neighbors` defaulting to 50. With `targets`, it uses `sl.surrogate.rows.Nearest(n_neighbors)` and candidate learning, and cannot be combined with `training_set`. Passing `training_set` and `n_neighbors` together is refused.
Because it reuses and refits the same `surrogate` instance across candidates, it isn't thread-safe.

`sl.surrogate.manager.Composite(managers)` calls each named manager's `predict()` and returns a multi-quantity `SurrogatePrediction`.
Use `sl.acquisition.Composite` to evaluate one acquisition per quantity and combine the resulting score arrays with `product_combine` or `rank_weighted_combine(weights=None)`. `rank_weighted_combine` gives tied scores the same rank, so reordering candidates with equal scores does not change the combined score.

`sl.surrogate.manager.Pairwise(surrogate, training_set=None, n_ref=10)` uses `sl.surrogate.training_set.PairwiseComparison()` when `training_set` is omitted. `n_ref` is a positive integer.

See [sl.surrogate.training_set.TrainingSet](training_set.md) and [Surrogate accuracy evaluation and dynamic switching](surrogate_switching.md), respectively, for details on each manager's `training_set`/`accuracy_evaluator` arguments.
Before fitting, a manager leaves rows with infinite objective or constraint targets out of data whose training set declares `target_kind` `"objective"` or `"constraint"`, and warns once per run with the count and the advice to raise an exception or return NaN with `on_failure="skip"` for a failed evaluation.

### Archive-based acquisitions

These acquisitions score candidate geometry directly against the archive and do not require a surrogate prediction.

| Class | Parameters | Meaning of the score |
|---|---|---|
| `sl.acquisition.Novelty` | `k=1` | Higher when the average distance to the k nearest archive points is larger |
| `sl.acquisition.InverseDensity` | `eps=1.0` | The reciprocal of the ε-neighborhood density |
| `sl.acquisition.MaximinDistance` | None | The minimum distance among candidates plus the minimum distance to the archive |

## Targets, rows, and fit scopes

`sl.surrogate.manager.Single` chooses what to predict with `targets` and which rows to learn from with `rows`. `sl.surrogate.manager.Global` and `sl.surrogate.manager.Local` are shortcuts for two common pairs. When `targets` is omitted, they use `training_set` to choose the training data; in that path, constraint values, labels, ranks, and win rates are not transformed, and a transform set on a child surrogate numbers columns among that child's own outputs, so its only objective is column 0.
`targets` accepts `"f"` and `"g"` and expands each to all columns of the problem; constraints marked `computed=True` are omitted from the learned constraint columns and filled by direct evaluation. The example below predicts the objective and the constraint in one model.

```python
import numpy as np
import saealib as sl

problem = sl.Problem(
    func=lambda x: float(np.sum(np.asarray(x) ** 2)),
    dim=2,
    n_obj=1,
    direction=np.asarray([-1.0]),
    lb=[-1.0, -1.0],
    ub=[1.0, 1.0],
    constraints=[sl.InequalityConstraint(lambda x: float(x[0] + x[1] - 1.0))],
)
manager = sl.surrogate.manager.Global(
    sl.surrogate.RBF(sl.surrogate.rbf_kernel.Gaussian()), targets=["f", "g"]
)
optimizer = sl.Optimizer(
    problem,
    strategy=sl.strategy.IndividualBased(0.1, surrogate_manager=manager),
    initializer=sl.initializer.LHS(8, 8),
    termination=sl.max_fe(20),
)
runtime = optimizer.create_runtime(seed=0)
runtime.run()
result = runtime.result()
print(result.archive.get_array("f").shape[1], result.archive.get_array("g").shape[1])
```

`rows` decides the source and the rows used for learning. `sl.surrogate.rows.AllRows()` takes every archive row, `sl.surrogate.rows.PopulationRows()` takes the population, `sl.surrogate.rows.Nearest(k)` takes the `k` rows nearest to each candidate, and `sl.surrogate.rows.Nearest(k, around="population")` takes the rows nearest to the population; this last form can also be shared. A custom `sl.surrogate.rows.RowSelector` returns row numbers into `data.x` from `select(data)`; `data.f` holds the matching objective columns, transformed by the selector's `f` setting. Distances use the row selector's own `x` transform, and a row selector nested in another row selector uses its own transform for its distances too.
`fit_scope` decides the learning unit: `"shared"` learns once and reuses the model for every candidate, while `"candidate"` learns for each candidate or candidate group. A custom `sl.surrogate.fit_scope.FitScope` returns one group label per candidate; the labels must place every candidate in exactly one group and NaN is refused for every dtype. `one_fit = True` marks a scope that learns once. `sl.surrogate.rows.Nearest(k)` without `around="population"` needs candidate scope and is refused with `"shared"` at preparation; `sl.surrogate.rows.AllRows()` with candidate scope warns.
`accuracy_evaluator` requires a scope with `one_fit=True` and evaluates objective (`"f"`) targets alone. Preparation checks `check_fit` for that objective subset before a run. With `targets`, accuracy is computed once on the rows the row selector chooses from the common rows where every objective target column is finite. If the last fit covered other columns or rows, the manager first refits on those objective columns and common rows, including `post_fit`. When that selection is empty, `last_accuracy` is an empty `SurrogateAccuracy` instead of the previous value. A target list with no objective column, such as `targets=["g"]`, is refused at construction when `accuracy_evaluator` is given.

```python
import saealib as sl

local = sl.surrogate.manager.Single(
    sl.surrogate.RBF(sl.surrogate.rbf_kernel.Gaussian()),
    targets=["f", "g"],
    rows=sl.surrogate.rows.Nearest(20),
    fit_scope="candidate",
)
shared = sl.surrogate.manager.Single(
    sl.surrogate.RBF(sl.surrogate.rbf_kernel.Gaussian()),
    targets=["f", "g"],
    rows=sl.surrogate.rows.Nearest(20, around="population"),
    fit_scope="shared",
)
```

Column subsets such as `"f[0]"`, `"cv"`, custom `PredictionTarget` classes, and placing a manager that uses `targets` inside `sl.surrogate.manager.Composite` or another surrogate manager are not supported yet; preparation refuses nested targeted managers. `targets` and `training_set` cannot be given together.
For transforms in this path, see [Transforming values](transforms.md): `columns` in `with_transform(f=...)` (also on a child of `sl.surrogate.PerObjective`) always names problem objectives when `targets` is used, and a transform without `columns` applies to every learned target column.

When a model returns `covariance` or `samples`, the manager keeps them for a quantity when one fit covers all columns of that quantity, even when another quantity is learned in a separate fit. It refuses them when a fit spans several prediction quantities or a quantity is split across several fits; the error names the model, what it returned, and the fix: use targets of one kind, or make the model return `std` only. Candidate-by-candidate learning drops covariance and samples between candidates, as `sl.surrogate.manager.Local` does.
`sl.surrogate.Kriging` returns covariance only when constructed with `joint_covariance=True`; its default returns standard deviation only, so the default constrained manager can learn objectives and constraints in one fit. `joint_covariance=True` is restricted to single-objective regression and is refused before evaluation on a multi-objective problem; on a single-objective problem with constraints, use separate managers for objectives and constraints or limit the manager to one target kind, such as `targets=["f"]`.
When a manager that uses `targets` saves fitted state (`fit_scope.one_fit=True`), the model keeps it as ordinary instance attributes. A model with a fitted value in a `__slots__` attribute, including inherited slots and child models, is refused with its class name and attribute name. Candidate-by-candidate learning reuses the model immediately and does not save state.

## Extending SurrogateManager and archive-based acquisitions

If you need a custom prediction scheme, subclass `sl.surrogate.manager.SurrogateManager` and implement `predict()` and `fit()` for the archive and feature inputs it uses.
A class that defines `predict()` declares two class attributes. Without them it raises `ConfigurationError` when it is defined, also when its base class is a built-in manager, and the message contains the lines to choose from. A manager that leaves `predict()` alone needs neither.

- `predicts`: what the predictions hold.
  - `"objective"`, `"score"` for labels or ranks where larger is better, or `"constraint"`.
  - `"training_set"`: the `target_kind` of the manager's `training_set`, for a `predict()` that passes on the predictions of a built-in manager.
  - `"unknown"`: not known in advance. Every returned quantity then states it, as in `PredictedQuantity(value, kind="score")`; a quantity without `kind` raises `ConfigurationError` before it is scored.
  - A mapping from the names of all returned quantities to these values, such as `{"objective": "objective", "rank": "score"}`.
- `provides_uncertainty`: `True`, `False`, `"unknown"`, or a mapping from quantity names.

A single value describes the quantity `"objective"` and every other quantity that does not state its own `kind`. A quantity that states a different `kind` from the declaration is refused before it is scored, except a quantity marked `"objective"` under a declaration of `"score"`; return a new `PredictedQuantity` if `predict()` converts the values. The mapping also tells `create_runtime()` which quantities exist, so that an acquisition function for a missing one is refused before any evaluation.
Every call of `predict()` during a run applies the declaration to what it returns, also when a custom strategy calls it directly, and does not store labels or constraint values as objective values, whatever the name of their quantity. A call outside a run gets the quantities as they were returned; state `kind` on them for such a call. With `"unknown"` the acquisition functions are checked during the run instead of at the start.

```python
import numpy as np
import saealib as sl


class NearestRankManager(sl.surrogate.manager.SurrogateManager):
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
        quantity = sl.surrogate.PredictedQuantity(value=rank[nearest, None])
        return sl.surrogate.SurrogatePrediction(quantities={"rank": quantity})


class RankAcquisition(sl.acquisition.AcquisitionFunction):
    """Prefer candidates with a larger rank."""

    accepts = ("score",)
    requires_uncertainty = False
    quantities = ("rank",)

    def evaluate(
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
    ):
        return sl.AcquisitionResult(scores=prediction.quantities["rank"].value[:, 0].copy())
```

A manager that wraps another manager and returns its predictions unchanged states `"unknown"` for both declarations; every quantity the inner manager returns then carries its own `kind`.

```python
import saealib as sl


class CachedManager(sl.surrogate.manager.SurrogateManager):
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

Pass both to a strategy, for example `sl.strategy.PreSelection(20, 2, surrogate_manager=NearestRankManager(), acquisition=RankAcquisition())`.

For a custom archive-based criterion, subclass `sl.acquisition.AcquisitionFunction` and implement `prepare()` and `evaluate()`.

```python
import numpy as np
import saealib as sl


class ConstantAcquisition(sl.acquisition.AcquisitionFunction):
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
        return sl.AcquisitionResult(scores=np.ones(len(candidates_x)))
```

With managers that use `targets`, the same extension points cover rows, models, and acquisitions. A custom `sl.surrogate.rows.RowSelector` returns row numbers into `data.x` from `select(data)`, can read the matching objective columns in `data.f`, and may override `source(data)` to use the population instead of the archive.

```python
import numpy as np
import saealib as sl


class CenterRows(sl.surrogate.rows.RowSelector):
    """Use the k rows nearest to the center of the selected collection."""

    def __init__(self, k=5):
        self.k = k

    def select(self, data):
        center = np.mean(data.x, axis=0, keepdims=True)
        return np.argsort(data.distances(center)[0])[: self.k]
```

A custom `sl.surrogate.RegressionSurrogate` implements `fit`/`predict`. `check_fit(data)` receives `data.n_features` (the encoded width, or `None` when unknown) and `data.targets` (each has `name` and `levels`), and returns `True`, a reason string, or `None`. `sl.surrogate.PostFitSurrogate.check_fit` returns the inner model's answer. `sl.surrogate.PerObjective.check_fit` checks its column count first, then asks each child about its single column with the same `n_features`; it returns the first refusal, or `None` when no child refuses and any child returns `None`. For a derived class that overrides `fit`, the bundled `check_fit` rule returns `None`; `sl.surrogate.Torch.check_fit` also gives no answer when a derived class overrides `predict`.

```python
import numpy as np
import saealib as sl


class MeanSurrogate(sl.surrogate.RegressionSurrogate):
    """Predict the training mean for every target column."""

    def fit(self, train_x, train_y):
        values = np.asarray(train_y, dtype=float).reshape(len(train_x), -1)
        self.mean = values.mean(axis=0)

    def predict(self, test_x):
        rows = len(np.atleast_2d(test_x))
        return sl.SurrogatePrediction.objective(np.tile(self.mean, (rows, 1)))

    def check_fit(self, data):
        return "expects two target columns" if len(data.targets) != 2 else True
```

A custom `sl.acquisition.PointwiseAcquisition` can declare `quantities = ("objective", "constraint")`, per-quantity `accepts`, and `requires_uncertainty`; preparation checks the quantities before a run.

```python
import numpy as np
import saealib as sl


class PenalizedMean(sl.acquisition.PointwiseAcquisition):
    """Prefer low objectives with small constraint violations."""

    quantities = ("objective", "constraint")
    accepts = {
        "objective": ("objective",),
        "constraint": ("constraint",),
    }
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        gain = prediction.quantities["objective"].value[:, 0] * self.problem.direction[0]
        violation = np.maximum(
            prediction.quantities["constraint"].value, 0.0
        ).sum(axis=1)
        return gain - 10.0 * violation
```

## Related components

- [sl.surrogate.Surrogate](surrogate.md): The fit/predict implementation `sl.surrogate.manager.SurrogateManager` coordinates
- [sl.surrogate.training_set.TrainingSet](training_set.md): Used by each `sl.surrogate.manager.SurrogateManager` to extract training data
- [sl.acquisition.AcquisitionFunction](acquisition_functions.md): Scores the predictions in a scored strategy
- [Surrogate accuracy evaluation and dynamic switching](surrogate_switching.md): Details of `accuracy_evaluator`/`last_accuracy`
- [strategies](../execution_and_evaluation/strategies.md): Compose candidate generation, scoring, and evaluation planning

## References

- {py:class}`sl.surrogate.manager.SurrogateManager`
- {py:class}`saealib.surrogate.manager.Global`
- {py:class}`saealib.surrogate.manager.Local`
- {py:class}`saealib.surrogate.manager.Composite`
- {py:class}`saealib.surrogate.manager.Pairwise`
- {py:class}`saealib.surrogate.manager.Single`
- {py:class}`sl.surrogate.rows.RowSelector`
- {py:class}`sl.surrogate.fit_scope.FitScope`
- {py:func}`saealib.product_combine`
- {py:func}`saealib.rank_weighted_combine`
- {py:class}`saealib.acquisition.Novelty`
- {py:class}`saealib.acquisition.InverseDensity`
- {py:class}`saealib.acquisition.MaximinDistance`
