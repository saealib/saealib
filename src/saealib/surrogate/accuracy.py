"""
Surrogate accuracy metrics and evaluators.

Classes
-------
SurrogateAccuracyMetric
    Abstract base for accuracy metric computation.
SpearmanCorrelation
    Rank correlation between predicted and true values (primary metric).
RMSE
    Root mean squared error of predictions.
R2Score
    Coefficient of determination (R²).
SurrogateAccuracy
    Container for computed accuracy metrics.
AccuracyEvaluator
    Abstract base for surrogate accuracy evaluators.
KFoldAccuracyEvaluator
    Evaluates accuracy via k-fold cross-validation.
LOOAccuracyEvaluator
    Evaluates accuracy via leave-one-out cross-validation.
HeldOutAccuracyEvaluator
    Evaluates accuracy against pre-specified held-out data.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import spearmanr

from saealib._argument_checks import _integer_count
from saealib.component._bindings import _binding_of, _BindingStore

if TYPE_CHECKING:
    from saealib.surrogate.base import Surrogate


class SurrogateAccuracyMetric(ABC):
    """Abstract base for a scalar accuracy metric."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Metric identifier used as key in :attr:`SurrogateAccuracy.metrics`."""
        ...

    @abstractmethod
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute the metric.

        Parameters
        ----------
        y_true : np.ndarray
            True objective values. shape: (n_samples, n_obj)
        y_pred : np.ndarray
            Predicted objective values. Same shape as ``y_true``.

        Returns
        -------
        float
            Scalar metric value. Interpretation (higher/lower = better)
            depends on the concrete metric.
        """
        ...


def _has_ranks(values: np.ndarray) -> bool:
    """Return whether finite ``values`` differ from each other."""
    return bool(np.isfinite(values).all()) and bool(np.any(values != values[:1]))


class SpearmanCorrelation(SurrogateAccuracyMetric):
    """Spearman rank correlation averaged over objectives.

    Measures whether the surrogate preserves the ranking of candidates,
    which is the primary criterion in EA contexts (Yu et al., 2019).
    Range: [-1, 1]. Higher is better. An objective whose true or predicted
    values are all equal, or not finite, has no rank correlation and is left
    out of the average; the metric is ``nan`` when no objective is left.
    """

    @property
    def name(self) -> str:
        """Return ``"spearman"``."""
        return "spearman"

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute Spearman rank correlation, averaged over objectives."""
        y_true = np.atleast_2d(y_true.T).T
        y_pred = np.atleast_2d(y_pred.T).T
        rhos = []
        for j in range(y_true.shape[1]):
            true, predicted = y_true[:, j], y_pred[:, j]
            if not (_has_ranks(true) and _has_ranks(predicted)):
                continue
            rhos.append(float(spearmanr(true, predicted).statistic))
        return float(np.mean(rhos)) if rhos else float("nan")


class RMSE(SurrogateAccuracyMetric):
    """Root mean squared error.

    Range: [0, ∞). Lower is better.
    """

    @property
    def name(self) -> str:
        """Return ``"rmse"``."""
        return "rmse"

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute RMSE between true and predicted values."""
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


class R2Score(SurrogateAccuracyMetric):
    """Coefficient of determination (R²).

    Range: (-∞, 1]. Higher is better. 1.0 = perfect fit. An objective whose
    true values are all equal is left out; the metric is ``nan`` when no
    objective is left.
    """

    @property
    def name(self) -> str:
        """Return ``"r2"``."""
        return "r2"

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute R² between true and predicted values."""
        y_true = np.atleast_2d(y_true.T).T
        y_pred = np.atleast_2d(y_pred.T).T
        varies = np.any(y_true != y_true[:1], axis=0)
        if not varies.all():
            y_true, y_pred = y_true[:, varies], y_pred[:, varies]
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2)
        if ss_tot == 0.0:
            return float("nan")
        return float(1.0 - ss_res / ss_tot)


@dataclass
class SurrogateAccuracy:
    """Container for surrogate accuracy metrics computed after a fit.

    Attributes
    ----------
    metrics : dict[str, float]
        Mapping from metric name (e.g. ``"spearman"``) to scalar value. A
        metric that cannot be computed is ``nan``; the mapping is empty when
        there are too few rows to hold one out.
    n_samples : int
        Number of samples used for evaluation. K-fold cross-validation counts
        the held-out rows of the folds where every metric is defined, so a
        number below the training rows means that some fold was left out.
    """

    metrics: dict[str, float] = field(default_factory=dict)
    n_samples: int = 0

    def get(self, name: str, default: float = float("nan")) -> float:
        """Return metric value by name, or *default* if not present."""
        return self.metrics.get(name, default)


_DEFAULT_METRICS: list[SurrogateAccuracyMetric] = [
    SpearmanCorrelation(),
    RMSE(),
    R2Score(),
]


class AccuracyEvaluator(ABC):
    """Abstract base for surrogate accuracy evaluators.

    Subclasses implement different evaluation strategies (k-fold CV, LOO,
    held-out). All share the same :meth:`evaluate` interface so they can be
    injected into :class:`~saealib.surrogate.manager.GlobalSurrogateManager`
    interchangeably.

    Parameters
    ----------
    metrics : list[SurrogateAccuracyMetric] or None
        Metrics to compute. Defaults to
        :class:`SpearmanCorrelation`, :class:`RMSE`, :class:`R2Score`.

    Notes
    -----
    A copy made for a fold or a held-out row binds ``self.rng``,
    ``self.problem``, ``self.progress``, and ``self.shared`` as in the
    original; its shared values are taken from the current values when a
    component of the copy first uses ``self.shared``, arrays stay read-only and
    are not copied, and a shared write stays in that copy.
    """

    def __init__(
        self,
        metrics: list[SurrogateAccuracyMetric] | None = None,
    ):
        self.metrics: list[SurrogateAccuracyMetric] = (
            metrics if metrics is not None else list(_DEFAULT_METRICS)
        )

    @abstractmethod
    def evaluate(
        self,
        surrogate: Surrogate,
        train_x: np.ndarray,
        train_y: np.ndarray,
    ) -> SurrogateAccuracy:
        """Compute accuracy metrics for *surrogate* on the given training data.

        Parameters
        ----------
        surrogate : Surrogate
            Surrogate instance to evaluate.
        train_x : np.ndarray
            Training inputs. shape: (n_samples, n_features)
        train_y : np.ndarray
            Training targets. shape: (n_samples, n_obj)

        Returns
        -------
        SurrogateAccuracy
        """
        ...

    def _compute_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, float]:
        return {m.name: m.compute(y_true, y_pred) for m in self.metrics}


class KFoldAccuracyEvaluator(AccuracyEvaluator):
    """Evaluates surrogate accuracy via k-fold cross-validation.

    The training data is shuffled and split into *n_splits* folds whose sizes
    differ by at most one row. For each
    fold, the surrogate is deep-copied and fitted on the remaining folds, then
    predicts the held-out fold. A metric is computed per fold and averaged over
    the folds where it is defined; it is ``nan`` when no fold defines it. With
    one row per fold the result is that of :class:`LOOAccuracyEvaluator`. The
    shuffle follows the surrogate's
    random stream without advancing it, and is fixed outside a run. Each fold
    copy takes the current shared values when a component of the copy first
    uses ``self.shared``, arrays stay read-only and are not copied, and its
    shared writes stay in the copy. An exception from fitting or predicting
    propagates.

    Parameters
    ----------
    metrics : list[SurrogateAccuracyMetric] or None
        Metrics to compute.
    n_splits : int
        Number of folds. Clamped to ``n_samples`` if larger.
    """

    def __init__(
        self,
        metrics: list[SurrogateAccuracyMetric] | None = None,
        n_splits: int | float = 5,
    ):
        super().__init__(metrics)
        self.n_splits = _integer_count("n_splits", n_splits, 2)

    def evaluate(
        self,
        surrogate: Surrogate,
        train_x: np.ndarray,
        train_y: np.ndarray,
    ) -> SurrogateAccuracy:
        """Evaluate via k-fold CV."""
        return _cv_loop(surrogate, train_x, train_y, self.metrics, self.n_splits)


class LOOAccuracyEvaluator(AccuracyEvaluator):
    """Evaluates surrogate accuracy via leave-one-out cross-validation.

    Each sample is predicted once by a model fitted on the others, and the
    metrics are computed over all of these predictions together. Each copy
    starts from the current shared values, and its shared writes stay in the
    copy. A model whose predictions stay close to the mean of its training data
    then shows too low a rank correlation, down to -1, because leaving out a
    high value lowers that mean. :class:`KFoldAccuracyEvaluator` with fewer
    folds avoids this.

    Parameters
    ----------
    metrics : list[SurrogateAccuracyMetric] or None
        Metrics to compute.
    """

    def evaluate(
        self,
        surrogate: Surrogate,
        train_x: np.ndarray,
        train_y: np.ndarray,
    ) -> SurrogateAccuracy:
        """Evaluate via leave-one-out CV."""
        n = len(train_x)
        return _cv_loop(surrogate, train_x, train_y, self.metrics, n_splits=n)


class HeldOutAccuracyEvaluator(AccuracyEvaluator):
    """Evaluates accuracy against pre-specified held-out data.

    The surrogate is assumed to be already fitted; it is *not* re-fitted
    inside :meth:`evaluate`. Useful for comparing surrogate predictions
    against the most recent true evaluations.

    Parameters
    ----------
    held_x : np.ndarray
        Held-out inputs. shape: (n_held, n_features)
    held_y : np.ndarray
        Held-out true objective values. shape: (n_held, n_obj)
    metrics : list[SurrogateAccuracyMetric] or None
        Metrics to compute.
    """

    def __init__(
        self,
        held_x: np.ndarray,
        held_y: np.ndarray,
        metrics: list[SurrogateAccuracyMetric] | None = None,
    ):
        super().__init__(metrics)
        self.held_x = np.asarray(held_x)
        self.held_y = np.atleast_2d(np.asarray(held_y).T).T

    def evaluate(
        self,
        surrogate: Surrogate,
        train_x: np.ndarray,
        train_y: np.ndarray,
    ) -> SurrogateAccuracy:
        """Predict on held-out data and compute metrics."""
        pred = surrogate.predict(self.held_x)
        result = self._compute_metrics(self.held_y, pred.value)
        return SurrogateAccuracy(metrics=result, n_samples=len(train_x))


def _stream_words(base: np.random.Generator) -> tuple[int, ...]:
    """Return seed words of a stream without advancing it."""
    snapshot = copy.deepcopy(base)
    return tuple(
        int(value) for value in snapshot.integers(0, 2**32, size=4, dtype=np.uint64)
    )


def _accuracy_streams(base: np.random.Generator | None, number: int) -> Any:
    """Return streams derived from a run stream, if any, and one number."""
    from saealib.execution._random_streams import _RandomStreams

    words = (0,) if base is None else _stream_words(base)
    return _RandomStreams(seed=(*words, int(number)))


def _shuffled_rows(surrogate: Surrogate, n: int, n_splits: int) -> np.ndarray:
    """Return the row order the folds are cut from."""
    from saealib.component.position import Position

    binding = _binding_of(surrogate)
    # The folds use the numbers below n_splits.
    streams = _accuracy_streams(None if binding is None else binding.rng, n_splits)
    return streams.stream(Position.root()).permutation(n)


def _readable_values(prediction: Any, expected: np.ndarray) -> np.ndarray | None:
    """Return the predicted values shaped as ``expected``, or ``None``."""
    channel = prediction.channels.get("objective")
    if channel is None or channel.value.shape != expected.shape:
        return None
    return channel.value


def _pooled_accuracy(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    metrics: list[SurrogateAccuracyMetric],
) -> SurrogateAccuracy:
    """Compute every metric once over all held-out ``(true, predicted)`` rows."""
    if not pairs:
        return SurrogateAccuracy(metrics={m.name: float("nan") for m in metrics})
    y_true = np.concatenate([true for true, _ in pairs])
    y_pred = np.concatenate([predicted for _, predicted in pairs])
    return SurrogateAccuracy(
        metrics={m.name: m.compute(y_true, y_pred) for m in metrics},
        n_samples=len(y_true),
    )


def _fold_mean_accuracy(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    metrics: list[SurrogateAccuracyMetric],
) -> SurrogateAccuracy:
    """Average every metric over the folds where it is defined.

    ``n_samples`` counts the rows of the folds that every metric could use.
    """
    values = np.array(
        [[m.compute(true, predicted) for m in metrics] for true, predicted in pairs],
        dtype=float,
    ).reshape(len(pairs), len(metrics))
    defined = ~np.isnan(values)
    return SurrogateAccuracy(
        metrics={
            m.name: float(values[used, column].mean()) if used.any() else float("nan")
            for column, (m, used) in enumerate(zip(metrics, defined.T, strict=True))
        },
        n_samples=sum(
            len(true)
            for (true, _), used in zip(pairs, defined, strict=True)
            if used.all()
        ),
    )


@contextmanager
def _accuracy_copy(surrogate: Surrogate, fold: int) -> Generator[Surrogate]:
    """Yield a deep copy bound to fold-derived streams when the source is bound."""
    copied = copy.deepcopy(surrogate)
    binding = _binding_of(surrogate)
    if binding is None:
        yield copied
        return
    from saealib.component.boundary import _RoleHooks
    from saealib.component.position import Position
    from saealib.component.tree import build_tree
    from saealib.execution._component_streams import _bind_tree

    position = binding.position if binding.position is not None else Position.root()
    hooks = (
        _RoleHooks()
        if binding.hooks is None
        else binding.hooks.temporary_copy(position, surrogate)
    )
    store = _BindingStore(hooks=hooks, settings=binding.settings, placed=binding.placed)
    streams = _accuracy_streams(binding.rng, fold)
    try:
        tree = build_tree(copied)
        problems = {item: binding.problem for item in tree}
        _bind_tree(store, tree, streams, problems, at=position)
        yield copied
    finally:
        store.close()


def _cv_loop(
    surrogate: Surrogate,
    train_x: np.ndarray,
    train_y: np.ndarray,
    metrics: list[SurrogateAccuracyMetric],
    n_splits: int,
) -> SurrogateAccuracy:
    """Run cross-validation and return the metrics of the held-out rows.

    Shared by :class:`KFoldAccuracyEvaluator` and :class:`LOOAccuracyEvaluator`.
    The surrogate is deep-copied per fold and left unmodified.
    """
    n = len(train_x)
    if n < 2:
        return SurrogateAccuracy()

    train_y = np.atleast_2d(train_y.T).T
    n_splits = min(n_splits, n)
    rows = np.arange(n) if n_splits == n else _shuffled_rows(surrogate, n, n_splits)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []

    for fold, val_idx in enumerate(np.array_split(rows, n_splits)):
        train_idx = np.setdiff1d(rows, val_idx)
        if len(train_idx) < 2:
            continue

        with _accuracy_copy(surrogate, fold) as surrogate_copy:
            surrogate_copy.fit(train_x[train_idx], train_y[train_idx])
            prediction = surrogate_copy.predict(train_x[val_idx])
        predicted = _readable_values(prediction, train_y[val_idx])
        if predicted is not None:
            pairs.append((train_y[val_idx], predicted))
    # One row has no rank, so leave-one-out compares all rows at once.  Larger
    # folds are scored separately: each has its own training mean, and models that
    # predict close to it would look inversely ranked across folds.
    summarise = _pooled_accuracy if n_splits == n else _fold_mean_accuracy
    return summarise(pairs, metrics)
