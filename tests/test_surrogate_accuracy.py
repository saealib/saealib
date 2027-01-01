"""Tests for surrogate/accuracy.py."""

from typing import Any, ClassVar

import numpy as np
import pytest
from _support.component_doubles import SHARED_DEFAULT, _DefaultMode
from _support.component_fakes import archive_from_rows
from _support.narrowing import random_state_tuple
from _support.shared_accuracy import (
    shared_accuracy_problem,
    shared_accuracy_surrogate,
)
from _support.surrogate_fixtures import UncopyableSurrogate
from sklearn.linear_model import LinearRegression

import saealib.component
from saealib import (
    GA,
    CrossoverSBX,
    IndividualBasedStrategy,
    Islands,
    MutationPolynomial,
    Optimizer,
    RandomInitializer,
    TournamentSelection,
    TruncationSelection,
    max_gen,
)
from saealib.component import Component, standalone
from saealib.exceptions import ConfigurationError
from saealib.execution._component_streams import _standalone
from saealib.surrogate.accuracy_evaluator import (
    AccuracyEvaluator,
    HeldOutAccuracyEvaluator,
    KFoldAccuracyEvaluator,
    LOOAccuracyEvaluator,
    SurrogateAccuracy,
)
from saealib.surrogate.base import Surrogate
from saealib.surrogate.manager import GlobalSurrogateManager, LocalSurrogateManager
from saealib.surrogate.metric import (
    RMSE,
    R2Score,
    SpearmanCorrelation,
)
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.rbf import RBFSurrogate
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import KNNObjectiveSet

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
    default_marker = SHARED_DEFAULT

    def __init__(self, marker: Any = SHARED_DEFAULT) -> None:
        self.marker = marker


class _LinearDefaultSurrogate(Surrogate):
    def __init__(self, model: Any = LinearRegression()) -> None:
        self.model = model

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        self.model.fit(train_x, train_y)

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        values = self.model.predict(test_x).reshape(-1, 1)
        return SurrogatePrediction.objective(value=np.asarray(values))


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

    def test_constant_pred_has_no_rank_correlation(self):
        y_true = np.array([[1.0], [2.0], [3.0]])
        y_pred = np.array([[5.0], [5.0], [5.0]])
        assert np.isnan(SpearmanCorrelation().compute(y_true, y_pred))
        assert np.isnan(SpearmanCorrelation().compute(y_pred, y_true))

    def test_only_objectives_with_ranks_are_averaged(self):
        y_true = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        y_pred = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
        assert SpearmanCorrelation().compute(y_true, y_pred) == pytest.approx(1.0)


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
        assert np.isnan(R2Score().compute(y_true, y_pred))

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

    def test_fit_failure_propagates(self):
        x, y = _sphere_data(6)
        with pytest.raises(RuntimeError, match="fit failed"):
            KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(
                _FitFailingSurrogate(), x, y
            )

    def test_copy_failure_propagates(self):
        x, y = _sphere_data(6)
        with pytest.raises(RuntimeError, match="copy failed"):
            KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(
                UncopyableSurrogate(), x, y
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
        (_ReduceDefaultSurrogate, SHARED_DEFAULT),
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


@pytest.mark.parametrize("writes", [False, True], ids=["reader", "writer"])
@pytest.mark.parametrize("kind", ["kfold", "loo", "local"])
def test_accuracy_copies_start_from_current_shared_values_in_standalone(
    kind: str, writes: bool
) -> None:
    x, y = _sphere_data(6)
    events: list[tuple[Any, ...]] = []
    surrogate = shared_accuracy_surrogate(events, writes=writes)
    shared = {"v": 5}
    problem = shared_accuracy_problem(1)
    if kind == "local":
        manager = LocalSurrogateManager(
            surrogate,
            KNNObjectiveSet(3),
            accuracy_evaluator=KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3),
        )
        with standalone(
            manager,
            problem=problem,
            rng=np.random.default_rng(0),
            shared=shared,
        ) as bound_manager:
            bound_manager.fit(archive_from_rows(x, f=y))
            assert bound_manager.surrogate.shared["v"] == 5
    else:
        with standalone(
            surrogate,
            problem=problem,
            rng=np.random.default_rng(0),
            shared=shared,
        ) as bound:
            if kind == "kfold":
                KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(
                    bound, x, y
                )
            else:
                LOOAccuracyEvaluator(metrics=[RMSE()]).evaluate(bound, x, y)
            assert bound.shared["v"] == 5

    assert shared == {"v": 5}
    fits = [event[1] for event in events if event[0] == "fit"]
    predicts = [event[1] for event in events if event[0] == "predict"]
    expected = 3 if kind == "kfold" else 6
    assert len(fits) == expected
    assert len(predicts) == expected
    assert set(fits) == {5}
    assert set(predicts) == {5}
    if writes:
        assert {event[2] for event in events if event[0] == "predict"} == {6}


def test_accuracy_copies_bind_every_reserved_component_name() -> None:
    reserved = [
        name
        for name, value in vars(saealib.component.Component).items()
        if isinstance(value, property) and name != "archives"
    ]
    assert {"rng", "problem", "progress", "shared", "archives"} <= {
        name
        for name, value in vars(saealib.component.Component).items()
        if isinstance(value, property)
    }
    failures: dict[str, BaseException] = {}
    calls: list[str] = []

    class ReservedSurrogate(Surrogate):
        def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
            del train_x, train_y
            for name in reserved:
                try:
                    getattr(self, name)
                except BaseException as error:
                    failures[name] = error
            calls.append("fit")

        def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
            for name in reserved:
                try:
                    getattr(self, name)
                except BaseException as error:
                    failures[name] = error
            calls.append("predict")
            return SurrogatePrediction.objective(
                value=np.zeros((len(test_x), 1), dtype=float)
            )

    x, y = _sphere_data(6)
    surrogate = ReservedSurrogate()
    with standalone(
        surrogate,
        problem=shared_accuracy_problem(1),
        rng=np.random.default_rng(0),
        shared={"v": 1},
    ):
        with pytest.raises(ConfigurationError) as unavailable:
            _ = surrogate.archives
        assert unavailable.value.code == "component_unbound"
        KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(surrogate, x, y)
    assert calls
    assert failures == {}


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


class _Scripted(Surrogate):
    """Predict ``answer(train_x, train_y, test_x)``."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        self.data = np.array(train_x), np.array(train_y)

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        value = np.asarray(self.answer(*self.data, test_x), dtype=float)
        return SurrogatePrediction.objective(value=value.reshape(len(test_x), -1))


def _truth(train_x: Any, train_y: Any, test_x: Any) -> np.ndarray:
    return test_x[:, 0]


def _training_mean(train_x: Any, train_y: Any, test_x: Any) -> np.ndarray:
    return np.full(len(test_x), np.mean(train_y))


def _spearman(evaluator: type, answer: Any, n: int = 20, **options: Any) -> Any:
    x = np.arange(float(n))[:, None]
    return evaluator(metrics=[SpearmanCorrelation()], **options).evaluate(
        _Scripted(answer), x, x.copy()
    )


def test_leave_one_out_ranks_all_held_out_rows_together() -> None:
    accuracy = _spearman(LOOAccuracyEvaluator, _truth)
    assert accuracy.metrics["spearman"] == pytest.approx(1.0)
    assert accuracy.n_samples == 20
    assert _spearman(KFoldAccuracyEvaluator, _truth, n_splits=20) == accuracy


def test_leave_one_out_ranks_a_model_of_the_mean_inversely() -> None:
    accuracy = _spearman(LOOAccuracyEvaluator, _training_mean)
    assert accuracy.metrics["spearman"] == pytest.approx(-1.0)


def test_k_fold_does_not_compare_predictions_of_different_folds() -> None:
    def ranked_around_the_mean(train_x, train_y, test_x):
        return np.mean(train_y) + 1e-6 * test_x[:, 0]

    accuracy = _spearman(KFoldAccuracyEvaluator, ranked_around_the_mean)
    assert accuracy.metrics["spearman"] == pytest.approx(1.0)
    assert accuracy.n_samples == 20


def test_k_fold_is_nan_when_no_fold_has_a_rank_correlation() -> None:
    accuracy = _spearman(KFoldAccuracyEvaluator, _training_mean)
    assert np.isnan(accuracy.metrics["spearman"])
    assert accuracy.n_samples == 0


def test_k_fold_leaves_undefined_folds_out_and_counts_the_rows_it_used() -> None:
    def constant_without_the_first_row(train_x, train_y, test_x):
        value = _truth(train_x, train_y, test_x)
        return value if 0.0 in train_x else np.zeros(len(test_x))

    accuracy = _spearman(KFoldAccuracyEvaluator, constant_without_the_first_row)
    assert accuracy.metrics["spearman"] == pytest.approx(1.0)
    assert accuracy.n_samples == 16


def test_folds_of_one_row_are_left_out_of_a_rank_correlation() -> None:
    accuracy = _spearman(KFoldAccuracyEvaluator, _truth, n=7, n_splits=5)
    assert accuracy.metrics["spearman"] == pytest.approx(1.0)
    assert accuracy.n_samples == 4


def test_fold_sizes_differ_by_at_most_one_row() -> None:
    sizes: list[int] = []

    def answer(train_x, train_y, test_x):
        sizes.append(len(test_x))
        return test_x[:, 0]

    _spearman(KFoldAccuracyEvaluator, answer, n=14, n_splits=5)
    assert sorted(sizes) == [2, 3, 3, 3, 3]


@pytest.mark.parametrize("n, value", [(3, 0.1), (7, 1e9 + 0.1)])
def test_r2_of_equal_true_values_is_undefined(n: int, value: float) -> None:
    true = np.full((n, 1), value)
    assert np.isnan(R2Score().compute(true, 2 * true))


def test_r2_leaves_out_an_objective_whose_true_values_are_equal() -> None:
    varying = np.arange(4.0)[:, None]
    predicted = varying + 0.5
    alone = R2Score().compute(varying, predicted)
    constant = np.full((4, 1), 0.1)
    assert alone == pytest.approx(0.8)
    assert R2Score().compute(
        np.hstack([constant, varying]), np.hstack([constant + 9.0, predicted])
    ) == pytest.approx(alone)


def test_leave_one_out_needs_two_rows_to_train_on() -> None:
    accuracy = _spearman(LOOAccuracyEvaluator, _truth, n=2)
    assert np.isnan(accuracy.metrics["spearman"]) and accuracy.n_samples == 0


def test_k_fold_shuffles_sorted_training_rows() -> None:
    held: list[np.ndarray] = []

    def answer(train_x, train_y, test_x):
        held.append(np.sort(test_x[:, 0]))
        return test_x[:, 0]

    _spearman(KFoldAccuracyEvaluator, answer)
    np.testing.assert_array_equal(np.sort(np.concatenate(held)), np.arange(20.0))
    assert any(np.any(np.diff(rows) > 1.0) for rows in held)


@pytest.mark.parametrize(
    "evaluator", (KFoldAccuracyEvaluator, LOOAccuracyEvaluator), ids=("kfold", "loo")
)
def test_an_accuracy_without_a_row_to_hold_out_is_empty(evaluator: type) -> None:
    assert _spearman(evaluator, _truth, n=1) == SurrogateAccuracy()


def test_the_shuffle_follows_the_seed_without_advancing_the_stream() -> None:
    def folds(seed: int) -> list[list[float]]:
        held: list[list[float]] = []

        def answer(train_x, train_y, test_x):
            held.append(test_x[:, 0].tolist())
            return test_x[:, 0]

        x = np.arange(20.0)[:, None]
        surrogate = _Scripted(answer)
        with _standalone(surrogate, _AccuracyProblem(), seed=seed):
            before = surrogate.rng.bit_generator.state
            KFoldAccuracyEvaluator(metrics=[RMSE()]).evaluate(surrogate, x, x)
            assert surrogate.rng.bit_generator.state == before
        return held

    assert folds(1) == folds(1)
    assert folds(1) != folds(2)


def test_the_folds_follow_the_standalone_rng_without_a_problem() -> None:
    def folds(rng_seed: int) -> list[list[float]]:
        held: list[list[float]] = []

        def answer(train_x, train_y, test_x):
            held.append(test_x[:, 0].tolist())
            return test_x[:, 0]

        x = np.arange(20.0)[:, None]
        surrogate = _Scripted(answer)
        with standalone(surrogate, rng=np.random.default_rng(rng_seed)):
            KFoldAccuracyEvaluator(metrics=[RMSE()]).evaluate(surrogate, x, x)
        return held

    assert folds(1) == folds(1)
    assert folds(1) != folds(2)


def test_a_seeded_surrogate_sets_the_folds_whatever_the_standalone_rng_is() -> None:
    def folds(rng_seed: int, problem: Any = None) -> list[list[float]]:
        held: list[list[float]] = []

        def answer(train_x, train_y, test_x):
            held.append(test_x[:, 0].tolist())
            return test_x[:, 0]

        x = np.arange(20.0)[:, None]
        surrogate = _Scripted(answer)
        surrogate.seed = 7
        options: dict[str, Any] = {} if problem is None else {"problem": problem}
        with standalone(surrogate, rng=np.random.default_rng(rng_seed), **options):
            KFoldAccuracyEvaluator(metrics=[RMSE()]).evaluate(surrogate, x, x)
        return held

    first = folds(1)
    assert folds(99) == first
    assert folds(1, _AccuracyProblem()) == first


def test_kfold_accuracy_evaluator_n_splits_is_at_least_two() -> None:
    from saealib.exceptions import ValidationError

    evaluator = KFoldAccuracyEvaluator(n_splits=2.0)
    assert evaluator.n_splits == 2 and type(evaluator.n_splits) is int
    for bad in (1, 0, -1, 1.5, True, float("nan"), None):
        with pytest.raises(ValidationError) as raised:
            KFoldAccuracyEvaluator(n_splits=bad)  # ty: ignore[invalid-argument-type]
        message = str(raised.value)
        assert "n_splits" in message and ">= 2" in message


def _unstarted_island_root(surrogate: Surrogate, *, shared=None):
    problem = shared_accuracy_problem(2)
    algorithm = GA(
        CrossoverSBX(prob=0.9, eta=15),
        MutationPolynomial(eta=20),
        TournamentSelection(2),
        TruncationSelection(),
    )
    strategy = IndividualBasedStrategy(
        0.5,
        algorithm=algorithm,
        surrogate_manager=GlobalSurrogateManager(surrogate),
    )
    island = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
        shared=shared,
    )
    return Islands([island], problem=problem)


def test_accuracy_copy_without_shared_use_works_before_island_starts(
    checked_runtime,
) -> None:
    x = np.arange(6.0).reshape(-1, 1)
    y = x**2
    root = _unstarted_island_root(RBFSurrogate(GaussianKernel()))

    with checked_runtime(root, seed=0) as runtime:
        surrogate = runtime.optimizer.islands[0].strategy.surrogate_manager.surrogate
        accuracy = KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(
            surrogate, x, y
        )

    assert accuracy.n_samples > 0


def test_accuracy_copy_before_start_refuses_surrogate_using_shared(
    checked_runtime,
) -> None:
    events: list[tuple[Any, ...]] = []
    surrogate = shared_accuracy_surrogate(events, writes=False)
    x = np.arange(6.0).reshape(-1, 1)
    y = x**2
    root = _unstarted_island_root(surrogate, shared={"v": 1})

    with checked_runtime(root, seed=0) as runtime:
        placed = runtime.optimizer.islands[0].strategy.surrogate_manager.surrogate
        with pytest.raises(ConfigurationError) as refused:
            KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(placed, x, y)
        assert refused.value.code == "component_unbound"

    assert events == []


def test_accuracy_copies_share_arrays_read_only_without_copying() -> None:
    class ArraySurrogate(Surrogate):
        reads = ("shared.arr",)
        seen: ClassVar[list[tuple[bool, bool]]] = []
        original: ClassVar[Any] = None

        def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
            del train_x, train_y
            arr = self.shared["arr"]
            type(self).seen.append(
                (
                    bool(arr.flags.writeable),
                    bool(np.shares_memory(arr, type(self).original)),
                )
            )

        def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
            return SurrogatePrediction.objective(
                value=np.zeros((len(test_x), 1), dtype=float)
            )

    x, y = _sphere_data(6)
    surrogate = ArraySurrogate()
    problem = shared_accuracy_problem(1)
    with standalone(
        surrogate,
        problem=problem,
        rng=np.random.default_rng(0),
        shared={"arr": np.array([1.0, 2.0], dtype=np.float64)},
    ) as bound:
        ArraySurrogate.original = bound.shared["arr"]
        KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(bound, x, y)

    assert len(ArraySurrogate.seen) == 3
    assert all(
        writeable is False and shared is True
        for writeable, shared in ArraySurrogate.seen
    )


def test_accuracy_copy_takes_current_shared_values_at_first_use_per_copy() -> None:
    class LateSurrogate(Surrogate):
        reads = ("shared.v",)
        writes = ("shared.v",)
        source: ClassVar[Any] = None
        seen: ClassVar[list[tuple[int, int]]] = []

        def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
            del train_x, train_y
            type(self).source.shared["v"] = 6

        def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
            first = self.shared["v"]
            type(self).source.shared["v"] = 9
            second = self.shared["v"]
            type(self).seen.append((first, second))
            return SurrogatePrediction.objective(
                value=np.zeros((len(test_x), 1), dtype=float)
            )

    x, y = _sphere_data(6)
    surrogate = LateSurrogate()
    problem = shared_accuracy_problem(1)
    with standalone(
        surrogate,
        problem=problem,
        rng=np.random.default_rng(0),
        shared={"v": 5},
    ) as bound:
        LateSurrogate.source = bound
        KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(bound, x, y)

    assert LateSurrogate.seen == [(6, 6), (6, 6), (6, 6)]


def test_accuracy_copies_read_and_write_named_archives_without_changing_source(
    checked_runtime,
) -> None:
    class ArchiveSurrogate(Surrogate):
        reads = ("archives.main", "archives.elite")
        writes = ("archives.elite",)
        replace_in_fit: ClassVar[bool] = False
        seen: ClassVar[list[tuple[int, int]]] = []

        def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
            del train_x, train_y
            main = self.archives["main"]
            if type(self).replace_in_fit:
                self.archives["elite"] = main
            elite = self.archives["elite"]
            type(self).seen.append((len(main), len(elite)))

        def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
            return SurrogatePrediction.objective(
                value=np.zeros((len(test_x), 1), dtype=float)
            )

    surrogate = ArchiveSurrogate()
    root = _unstarted_island_root(surrogate)
    x = np.arange(6.0).reshape(-1, 1)
    y = x**2
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
        placed = runtime.optimizer.islands[0].strategy.surrogate_manager.surrogate
        assert len(runtime.optimizer.islands[0].observation.archives["main"]) > 0
        ArchiveSurrogate.seen.clear()
        ArchiveSurrogate.replace_in_fit = True
        KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(placed, x, y)
        source_archive = runtime.optimizer.islands[0].observation.archives["elite"]
        assert len(source_archive) == 0
    assert len(ArchiveSurrogate.seen) == 3
    assert all(main > 0 and elite == main for main, elite in ArchiveSurrogate.seen)
