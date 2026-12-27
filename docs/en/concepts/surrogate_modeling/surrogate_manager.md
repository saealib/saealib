---
primary_layer: layer3
page_type: concept
---

# SurrogateManager

Where [Surrogate](surrogate.md) handles only fit/predict, `SurrogateManager` coordinates model fitting and batched prediction. An acquisition passed to the optimizer scores the returned predictions.

Pass a manager with `Optimizer(problem, surrogate=manager)` or replace it at runtime with `ReplaceComponent("strategy.surrogate_manager", manager)`.
Passing a bare `Surrogate` as `surrogate=` wraps it in the default manager for the problem; pass a manager to choose its training data or accuracy evaluator.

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

`GlobalSurrogateManager(surrogate, training_set=None, accuracy_evaluator=None)` uses `ArchiveObjectiveSet()` when `training_set` is omitted.

`LocalSurrogateManager(surrogate, training_set=None, accuracy_evaluator=None)` uses `KNNObjectiveSet(n_neighbors=50)` when `training_set` is omitted.
`n_neighbors` isn't a constructor argument of `LocalSurrogateManager` itself — it's a parameter of the default `training_set`.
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
from saealib.surrogate import PredictionChannel, SurrogateManager, SurrogatePrediction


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

    reads = ("score",)
    requires_uncertainty = False
    channel = "rank"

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

    reads = ()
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
- {py:func}`saealib.product_combine`
- {py:func}`saealib.rank_weighted_combine`
- {py:class}`saealib.NoveltyAcquisition`
- {py:class}`saealib.InverseDensityAcquisition`
- {py:class}`saealib.MaximinDistanceAcquisition`
