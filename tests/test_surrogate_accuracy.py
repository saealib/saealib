"""Tests for surrogate/accuracy.py."""

import enum
from typing import Any, ClassVar

import numpy as np
import pytest
from _support.narrowing import random_state_tuple
from scipy.stats import ConstantInputWarning
from sklearn.linear_model import LinearRegression

from saealib.component import Component
from saealib.execution._component_streams import _standalone
from saealib.surrogate.accuracy import (
    RMSE,
    AccuracyEvaluator,
    HeldOutAccuracyEvaluator,
    KFoldAccuracyEvaluator,
    LOOAccuracyEvaluator,
    R2Score,
    SpearmanCorrelation,
    SurrogateAccuracy,
)
from saealib.surrogate.base import Surrogate
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.rbf import RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

DIM = 1
N_OBJ = 1


class _AccuracyProblem:
    direction = (-1.0,)
    n_obj = 1


class _DrawingSurrogate(Surrogate):
    records: ClassVar[list[tuple[str, tuple[int, ...]]]] = []

    def __init__(self, label: str = "root") -> None:
        self.label = label

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y
        draws = tuple(
            int(value)
            for value in self.rng.integers(0, 2**63 - 1, size=2, dtype=np.int64)
        )
        type(self).records.append((self.label, draws))

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        return SurrogatePrediction.objective(value=np.zeros((len(test_x), 1)))


class _DrawingHolder(Component):
    def __init__(self, left: _DrawingSurrogate, right: _DrawingSurrogate) -> None:
        self.left = left
        self.right = right


class _DefaultMode(enum.Enum):
    DEFAULT = 0


class _SharedDefault:
    def __reduce__(self) -> str:
        return "_SHARED_DEFAULT"


_SHARED_DEFAULT = _SharedDefault()


class _MarkerSurrogate(Surrogate):
    marker: Any
    default_marker: ClassVar[Any]
    checks: ClassVar[list[bool]] = []

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y
        type(self).checks.append(self.marker is self.default_marker)

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        return SurrogatePrediction.objective(value=np.zeros((len(test_x), 1)))


class _ModeDefaultSurrogate(_MarkerSurrogate):
    default_marker = _DefaultMode.DEFAULT

    def __init__(self, marker: Any = _DefaultMode.DEFAULT) -> None:
        self.marker = marker


class _ReduceDefaultSurrogate(_MarkerSurrogate):
    default_marker = _SHARED_DEFAULT

    def __init__(self, marker: Any = _SHARED_DEFAULT) -> None:
        self.marker = marker


class _LinearDefaultSurrogate(Surrogate):
    def __init__(self, model: Any = LinearRegression()) -> None:
        self.model = model

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        self.model.fit(train_x, train_y)

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        values = self.model.predict(test_x).reshape(-1, 1)
        return SurrogatePrediction.objective(value=np.asarray(values))


class _CopyFailingSurrogate(Surrogate):
    def __deepcopy__(self, memo: dict[int, Any]) -> Surrogate:
        del memo
        raise RuntimeError("copy failed")

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        return SurrogatePrediction.objective(value=np.zeros((len(test_x), 1)))


class _FitFailingSurrogate(Surrogate):
    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y
        raise RuntimeError("fit failed")

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        return SurrogatePrediction.objective(value=np.zeros((len(test_x), 1)))


def _make_surrogate() -> RBFSurrogate:
    return RBFSurrogate(kernel=GaussianKernel())


def _sphere_data(n: int = 30, rng_seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    x = rng.uniform(-2.0, 2.0, size=(n, DIM))
    y = np.sum(x**2, axis=1, keepdims=True)
    return x, y


# ---------------------------------------------------------------------------
# SurrogateAccuracyMetric
# ---------------------------------------------------------------------------


class TestSpearmanCorrelation:
    def test_perfect_positive(self):
        y = np.array([[1.0], [2.0], [3.0], [4.0]])
        assert SpearmanCorrelation().compute(y, y) == pytest.approx(1.0)

    def test_perfect_negative(self):
        y_true = np.array([[1.0], [2.0], [3.0], [4.0]])
        y_pred = np.array([[4.0], [3.0], [2.0], [1.0]])
        assert SpearmanCorrelation().compute(y_true, y_pred) == pytest.approx(-1.0)

    def test_name(self):
        assert SpearmanCorrelation().name == "spearman"

    def test_constant_pred_returns_zero(self):
        y_true = np.array([[1.0], [2.0], [3.0]])
        y_pred = np.array([[5.0], [5.0], [5.0]])
        with pytest.warns(ConstantInputWarning, match="constant"):
            result = SpearmanCorrelation().compute(y_true, y_pred)
        assert result == pytest.approx(0.0)


class TestRMSE:
    def test_zero_error(self):
        y = np.array([[1.0], [2.0], [3.0]])
        assert RMSE().compute(y, y) == pytest.approx(0.0)

    def test_known_value(self):
        y_true = np.array([[0.0], [0.0]])
        y_pred = np.array([[3.0], [4.0]])
        # sqrt((9+16)/2) = sqrt(12.5)
        assert RMSE().compute(y_true, y_pred) == pytest.approx(np.sqrt(12.5))

    def test_name(self):
        assert RMSE().name == "rmse"


class TestR2Score:
    def test_perfect_fit(self):
        y = np.array([[1.0], [2.0], [3.0]])
        assert R2Score().compute(y, y) == pytest.approx(1.0)

    def test_constant_true(self):
        y_true = np.array([[5.0], [5.0], [5.0]])
        y_pred = np.array([[5.0], [5.0], [5.0]])
        assert R2Score().compute(y_true, y_pred) == pytest.approx(1.0)

    def test_name(self):
        assert R2Score().name == "r2"


# ---------------------------------------------------------------------------
# SurrogateAccuracy
# ---------------------------------------------------------------------------


class TestSurrogateAccuracy:
    def test_get_existing(self):
        acc = SurrogateAccuracy(metrics={"spearman": 0.8}, n_samples=20)
        assert acc.get("spearman") == pytest.approx(0.8)

    def test_get_missing_returns_default(self):
        acc = SurrogateAccuracy()
        assert np.isnan(acc.get("spearman"))

    def test_get_custom_default(self):
        acc = SurrogateAccuracy()
        assert acc.get("rmse", 0.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# AccuracyEvaluator is abstract
# ---------------------------------------------------------------------------


def test_accuracy_evaluator_is_abstract():
    with pytest.raises(TypeError):
        AccuracyEvaluator()  # ty: ignore[abstract-class-instantiation]  # intentional: testing abstract instantiation raises TypeError


# ---------------------------------------------------------------------------
# KFoldAccuracyEvaluator
# ---------------------------------------------------------------------------


class TestKFoldAccuracyEvaluator:
    def test_returns_accuracy_object(self):
        x, y = _sphere_data(30)
        acc = KFoldAccuracyEvaluator(n_splits=5).evaluate(_make_surrogate(), x, y)
        assert isinstance(acc, SurrogateAccuracy)
        assert acc.n_samples == 30

    def test_has_all_default_metrics(self):
        x, y = _sphere_data(30)
        acc = KFoldAccuracyEvaluator(n_splits=5).evaluate(_make_surrogate(), x, y)
        assert "spearman" in acc.metrics
        assert "rmse" in acc.metrics
        assert "r2" in acc.metrics

    def test_spearman_in_valid_range(self):
        x, y = _sphere_data(30)
        acc = KFoldAccuracyEvaluator(
            metrics=[SpearmanCorrelation()], n_splits=5
        ).evaluate(_make_surrogate(), x, y)
        assert -1.0 <= acc.get("spearman") <= 1.0

    def test_surrogate_unmodified_after_evaluate(self):
        x, y = _sphere_data(30)
        surrogate = _make_surrogate()
        surrogate.fit(x, y)
        pred_before = surrogate.predict(x[:3]).value.copy()

        KFoldAccuracyEvaluator(n_splits=5).evaluate(surrogate, x, y)

        np.testing.assert_array_equal(pred_before, surrogate.predict(x[:3]).value)

    def test_custom_metric_only(self):
        x, y = _sphere_data(30)
        acc = KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=5).evaluate(
            _make_surrogate(), x, y
        )
        assert "rmse" in acc.metrics
        assert "spearman" not in acc.metrics

    def test_n_splits_clamped_to_n_samples(self):
        x, y = _sphere_data(4)
        acc = KFoldAccuracyEvaluator(n_splits=10).evaluate(_make_surrogate(), x, y)
        assert acc.n_samples == 4

    def test_too_few_samples_returns_empty(self):
        x, y = _sphere_data(1)
        acc = KFoldAccuracyEvaluator(n_splits=5).evaluate(_make_surrogate(), x, y)
        assert acc.metrics == {}

    def test_fit_failure_is_skipped(self):
        x, y = _sphere_data(6)
        acc = KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(
            _FitFailingSurrogate(), x, y
        )
        assert np.isnan(acc.metrics["rmse"])
        assert acc.n_samples == 6

    def test_copy_failure_propagates(self):
        x, y = _sphere_data(6)
        with pytest.raises(RuntimeError, match="copy failed"):
            KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(
                _CopyFailingSurrogate(), x, y
            )


def test_accuracy_copies_follow_position_and_fold_run_streams() -> None:
    x, y = _sphere_data(6)
    saved = np.random.get_state()  # noqa: NPY002
    try:

        def run(seed: int) -> list[tuple[str, tuple[int, ...]]]:
            _DrawingSurrogate.records.clear()
            holder = _DrawingHolder(
                _DrawingSurrogate("left"), _DrawingSurrogate("right")
            )
            np.random.seed(4)  # noqa: NPY002
            before = random_state_tuple(
                np.random.get_state()  # noqa: NPY002
            )[1].copy()
            with _standalone(holder, _AccuracyProblem(), seed=seed):
                left_before = holder.left.rng.bit_generator.state
                right_before = holder.right.rng.bit_generator.state
                for surrogate in (holder.left, holder.right):
                    KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(
                        surrogate, x, y
                    )
                assert holder.left.rng.bit_generator.state == left_before
                assert holder.right.rng.bit_generator.state == right_before
            assert np.array_equal(
                before,
                random_state_tuple(np.random.get_state())[1],  # noqa: NPY002
            )
            return list(_DrawingSurrogate.records)

        first = run(11)
        assert len(first) == 6
        left = [draws for label, draws in first if label == "left"]
        right = [draws for label, draws in first if label == "right"]
        assert len(set(left)) == 3
        assert len(set(right)) == 3
        assert set(left).isdisjoint(right)
        assert run(11) == first
        assert run(12) != first
    finally:
        np.random.set_state(saved)  # noqa: NPY002


@pytest.mark.parametrize(
    "surrogate_type, default",
    [
        (_ModeDefaultSurrogate, _DefaultMode.DEFAULT),
        (_ReduceDefaultSurrogate, _SHARED_DEFAULT),
    ],
)
def test_cross_validation_keeps_an_enum_or_reduce_default(
    surrogate_type: type[_MarkerSurrogate], default: Any
) -> None:
    x, y = _sphere_data(6)
    surrogate_type.checks.clear()

    KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(
        surrogate_type(), x, y
    )

    assert surrogate_type.checks
    assert all(surrogate_type.checks)


def test_cross_validation_keeps_a_fitted_default_estimator_unshared() -> None:
    x = np.arange(8.0).reshape(-1, 1)
    y = x**2
    surrogate = _LinearDefaultSurrogate()
    surrogate.fit(x, y)
    before = surrogate.predict(x[-1:]).value.copy()

    KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=2).evaluate(surrogate, x, y)

    np.testing.assert_array_equal(surrogate.predict(x[-1:]).value, before)


# ---------------------------------------------------------------------------
# LOOAccuracyEvaluator
# ---------------------------------------------------------------------------


class TestLOOAccuracyEvaluator:
    def test_returns_accuracy(self):
        x, y = _sphere_data(10)
        acc = LOOAccuracyEvaluator().evaluate(_make_surrogate(), x, y)
        assert "spearman" in acc.metrics
        assert acc.n_samples == 10

    def test_surrogate_unmodified(self):
        x, y = _sphere_data(10)
        surrogate = _make_surrogate()
        surrogate.fit(x, y)
        pred_before = surrogate.predict(x[:3]).value.copy()

        LOOAccuracyEvaluator().evaluate(surrogate, x, y)

        np.testing.assert_array_equal(pred_before, surrogate.predict(x[:3]).value)


# ---------------------------------------------------------------------------
# HeldOutAccuracyEvaluator
# ---------------------------------------------------------------------------


class TestHeldOutAccuracyEvaluator:
    def test_returns_accuracy(self):
        x, y = _sphere_data(30)
        held_x, held_y = _sphere_data(5, rng_seed=99)
        surrogate = _make_surrogate()
        surrogate.fit(x, y)

        acc = HeldOutAccuracyEvaluator(
            held_x, held_y, metrics=[SpearmanCorrelation()]
        ).evaluate(surrogate, x, y)

        assert "spearman" in acc.metrics
        assert acc.n_samples == 30

    def test_perfect_surrogate(self):
        x, y = _sphere_data(20)
        surrogate = _make_surrogate()
        surrogate.fit(x, y)

        acc = HeldOutAccuracyEvaluator(x, y).evaluate(surrogate, x, y)

        assert acc.get("spearman") == pytest.approx(1.0, abs=1e-6)
        assert acc.get("rmse") == pytest.approx(0.0, abs=1e-6)
        assert acc.get("r2") == pytest.approx(1.0, abs=1e-6)

    def test_does_not_refit_surrogate(self):
        """HeldOutAccuracyEvaluator must not modify the already-fitted surrogate."""
        x, y = _sphere_data(20)
        held_x, held_y = _sphere_data(5, rng_seed=7)
        surrogate = _make_surrogate()
        surrogate.fit(x, y)
        pred_before = surrogate.predict(held_x).value.copy()

        HeldOutAccuracyEvaluator(held_x, held_y).evaluate(surrogate, x, y)

        np.testing.assert_array_equal(pred_before, surrogate.predict(held_x).value)
