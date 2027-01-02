"""Learned state data, state restoration, and column predictions."""

from __future__ import annotations

import copy
import gc
import pickle
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pytest
from _support.component_fakes import archive_from_rows
from _support.learning_fixtures import (
    BestChildModel,
    BoundMethodModel,
    ChildPrivateSlotStateModel,
    ChildSlotStateModel,
    CovarianceJointPredictionModel,
    EmptySlotStateModel,
    InPlaceStateModel,
    JointPredictionModel,
    NestedChildModel,
    PartialRuleModel,
    PrivateSlotStateModel,
    SamplesJointPredictionModel,
    SharedListModel,
    ShrinkingChildrenModel,
    SlotStateModel,
    SplitJointModel,
    ToggleFailModel,
    UncopyableStateModel,
    archive_with_columns,
    state_problem,
)
from _support.problems import (
    multi_objective_sphere_problem,
    optional_constraint_sphere_problem,
)
from _support.surrogate_fixtures import FixedAccuracyEvaluator

from saealib import Optimizer, ValidationError, max_fe, standalone
from saealib.initializer import LHS
from saealib.strategy import IndividualBased
from saealib.surrogate import (
    PerObjective,
    PostFitSurrogate,
    RegressionSurrogate,
    SurrogatePrediction,
)
from saealib.surrogate.manager import Single
from saealib.surrogate.rows import (
    AllRows,
    Nearest,
)

X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
Y_A = np.array([[1.0], [2.0], [3.0]])
Y_B = np.array([[5.0], [6.0], [7.0]])


def _prediction_shape_failure(_: int) -> str:
    class WrongShapeModel(RegressionSurrogate):
        def fit(self, train_x: Any, train_y: Any) -> None:
            del train_x, train_y

        def predict(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(value=np.zeros((rows, 2)))

    archive = archive_from_rows(X, f=Y_A, g=np.array([[0.1], [0.2], [0.3]]))
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = Single(WrongShapeModel(), targets=["f"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(0)):
        manager.predict(X[:1], archive, refit=True)
    return "no error"


def _double_value(value: int) -> int:
    return value * 2


def test_prediction_shape_error_survives_process_pool() -> None:
    with ProcessPoolExecutor(max_workers=2) as pool:
        failed = pool.submit(_prediction_shape_failure, 0)
        finished = pool.submit(_double_value, 21)
        assert finished.result(timeout=60) == 42
        with pytest.raises(ValidationError) as caught:
            failed.result(timeout=60)
    error = caught.value
    assert type(error).__name__ == "_PredictionShapeError"
    assert getattr(error, "model_name") == "WrongShapeModel"
    assert getattr(error, "got") == (1, 2)
    assert getattr(error, "expected") == (1, 1)
    assert "WrongShapeModel.predict returned shape (1, 2); expected (1, 1)" in str(
        error
    )


def test_state_survives_in_place_updates_and_restores_previous_model() -> None:
    model = InPlaceStateModel()
    archive_a = archive_with_columns(X, Y_A)
    archive_b = archive_with_columns(X, Y_B)
    manager = Single(model, targets=["f"], rows=AllRows())
    query = X[:1]
    with standalone(manager, problem=state_problem(), rng=np.random.default_rng(0)):
        manager.fit(archive_a)
        first = np.array(manager.predict(query, archive_a, refit=False).value)
        assert model.calls == 1
        np.testing.assert_allclose(first, [[2.0]])
        assert model.calls == 1
        np.testing.assert_allclose(model._state, [3.0, 2.0, 0.0])

        manager.fit(archive_b)
        assert not np.array_equal(first, [[6.0]])
        second = np.array(manager.predict(query, archive_b, refit=False).value)
        np.testing.assert_allclose(second, [[6.0]])
        np.testing.assert_allclose(model._state, [3.0, 6.0, 0.0])
        np.testing.assert_allclose(first, [[2.0]])


def test_state_is_taken_without_copying_an_uncopyable_model() -> None:
    model = UncopyableStateModel()
    archive_a = archive_with_columns(X, Y_A)
    manager = Single(model, targets=["f"], rows=AllRows())
    with standalone(manager, problem=state_problem(), rng=np.random.default_rng(1)):
        manager.fit(archive_a)
        model.fit(X, Y_B)
        value = manager.predict(X[:1], archive_a, refit=False).value
        np.testing.assert_allclose(value, [[2.0]])
        np.testing.assert_allclose(model._state, [3.0, 6.0, 0.0])


def test_per_objective_children_keep_their_own_state_without_copying() -> None:
    first = UncopyableStateModel()
    second = UncopyableStateModel(offset=10.0)
    model = PerObjective([first, second])
    targets_a = np.column_stack([Y_A[:, 0], Y_A[:, 0] + 1.0])
    targets_b = np.column_stack([Y_B[:, 0], Y_B[:, 0] + 1.0])
    archive_a = archive_with_columns(X, targets_a)
    problem = multi_objective_sphere_problem(2)
    manager = Single(model, targets=["f"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(2)):
        manager.fit(archive_a)
        model.fit(X, targets_b)
        value = manager.predict(X[:1], archive_a, refit=False).value
        np.testing.assert_allclose(value, [[2.0, 13.0]])
        np.testing.assert_allclose(first._state, [3.0, 6.0, 0.0])
        np.testing.assert_allclose(second._state, [3.0, 7.0, 10.0])
        assert model.surrogates[0] is first
        assert model.surrogates[1] is second


def test_post_fit_child_state_is_restored_and_previous_prediction_kept() -> None:
    inner = UncopyableStateModel(offset=5.0)
    model = PostFitSurrogate(inner)
    archive_a = archive_with_columns(X, Y_A)
    manager = Single(model, targets=["f"], rows=AllRows())
    with standalone(manager, problem=state_problem(), rng=np.random.default_rng(3)):
        manager.fit(archive_a)
        model.fit(X, Y_B)
        value = manager.predict(X[:1], archive_a, refit=False).value
        np.testing.assert_allclose(value, [[7.0]])
        np.testing.assert_allclose(inner._state, [3.0, 6.0, 5.0])
        assert model.inner is inner


def test_prediction_failure_restores_the_state_it_found() -> None:
    model = ToggleFailModel()
    archive_a = archive_with_columns(X, Y_A)
    manager = Single(model, targets=["f"], rows=AllRows())
    with standalone(manager, problem=state_problem(), rng=np.random.default_rng(4)):
        manager.fit(archive_a)
        model.fit(X, Y_B)
        with pytest.raises(RuntimeError, match="prediction failed"):
            manager.predict(X[:1], archive_a, refit=False)
        assert model.fail is False
        np.testing.assert_allclose(model._state, [3.0, 6.0, 0.0])


def test_fitted_manager_pickle_and_deepcopy_keep_learned_prediction() -> None:
    model = InPlaceStateModel()
    archive = archive_with_columns(X, Y_A)
    problem = state_problem()
    manager = Single(model, targets=["f"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(6)):
        manager.fit(archive)
        expected = np.array(
            manager.predict(X[:1], archive, refit=False).value, copy=True
        )
    loaded = pickle.loads(pickle.dumps(manager))
    with standalone(loaded, problem=problem, rng=np.random.default_rng(7)):
        np.testing.assert_allclose(
            loaded.predict(X[:1], archive, refit=False).value, expected
        )
    shallow = copy.copy(manager)
    with standalone(shallow, problem=problem, rng=np.random.default_rng(9)):
        np.testing.assert_allclose(
            shallow.predict(X[:1], archive, refit=False).value, expected
        )
    copied = copy.deepcopy(manager)
    del manager, model
    gc.collect()
    with standalone(copied, problem=problem, rng=np.random.default_rng(8)):
        np.testing.assert_allclose(
            copied.predict(X[:1], archive, refit=False).value, expected
        )


def test_best_child_per_fit_with_different_usable_rows_predicts_each_column() -> None:
    x = np.random.default_rng(0).uniform(-1.0, 1.0, (8, 2))
    f = np.c_[x.sum(1), (x**2).sum(1)]
    f[0, 1] = np.nan
    archive = archive_with_columns(x, f)
    manager = Single(BestChildModel(), targets=["f"], rows=AllRows())
    with standalone(
        manager,
        problem=multi_objective_sphere_problem(2),
        rng=np.random.default_rng(0),
    ):
        prediction = manager.predict(np.array([[0.5, 0.5]]), archive)
    np.testing.assert_allclose(prediction.value, [[1.0, 0.5]])


def test_model_with_fewer_children_on_last_fit_predicts_all_columns() -> None:
    f = np.array([[1.0, np.nan], [2.0, 4.0], [3.0, 9.0]])
    archive = archive_with_columns(X, f)
    manager = Single(ShrinkingChildrenModel(), targets=["f"], rows=AllRows())
    with standalone(
        manager,
        problem=multi_objective_sphere_problem(2),
        rng=np.random.default_rng(1),
    ):
        prediction = manager.predict(X[:1], archive)
    np.testing.assert_allclose(prediction.value, [[2.0, 6.5]])


def test_refit_false_recovers_after_a_fitted_child_list_shrinks() -> None:
    archive = archive_with_columns(X, Y_A)
    model = ShrinkingChildrenModel()
    manager = Single(model, targets=["f"], rows=AllRows())
    with standalone(manager, problem=state_problem(), rng=np.random.default_rng(18)):
        manager.fit(archive)
        assert len(model.children) == 2
        model.children.pop()
        prediction = manager.predict(X[:1], archive, refit=False)
    assert model.fits == 2
    assert len(model.children) == 1
    np.testing.assert_allclose(prediction.value, [[2.0]])


def test_accuracy_refit_is_included_in_the_recorded_fitted_children() -> None:
    x = np.random.default_rng(0).uniform(-1.0, 1.0, (8, 2))
    f = np.c_[x.sum(1), (x**2).sum(1)]
    f[0, 1] = np.nan
    archive = archive_with_columns(x, f)
    model = BestChildModel()
    manager = Single(
        model,
        targets=["f"],
        rows=AllRows(),
        accuracy_evaluator=FixedAccuracyEvaluator(0.8),
    )
    with standalone(
        manager,
        problem=multi_objective_sphere_problem(2),
        rng=np.random.default_rng(19),
    ):
        manager.fit(archive)
        fit_calls = model.fit_calls
        manager.predict(np.array([[0.5, 0.5]]), archive, refit=False)
    assert fit_calls == 3
    assert model.fit_calls == fit_calls


def test_fitted_learned_state_does_not_add_a_diagnostic() -> None:
    archive = archive_with_columns(X, Y_A)
    manager = Single(InPlaceStateModel(), targets=["f"], rows=AllRows())
    optimizer = Optimizer(
        state_problem(),
        strategy=IndividualBased(0.2, surrogate_manager=manager),
        initializer=LHS(6, 6),
        termination=max_fe(12),
    )
    before = tuple(map(str, optimizer.diagnose()))
    with standalone(manager, problem=state_problem(), rng=np.random.default_rng(20)):
        manager.fit(archive)
    after = tuple(map(str, optimizer.diagnose()))
    assert after == before


@pytest.mark.parametrize(
    "model_class",
    [BoundMethodModel, PartialRuleModel, NestedChildModel, SharedListModel],
    ids=["bound_method", "partial", "child_in_wrapper", "shared_list"],
)
def test_learned_state_keeps_rules_and_shared_containers(model_class: Any) -> None:
    archive = archive_with_columns(X, Y_A)
    manager = Single(model_class(), targets=["f"], rows=AllRows())
    with standalone(manager, problem=state_problem(), rng=np.random.default_rng(2)):
        manager.fit(archive)
        prediction = manager.predict(X[:1], archive, refit=False)
    np.testing.assert_allclose(prediction.value, [[2.0]])


@pytest.mark.parametrize("kind", ["surrogate", "post_fit_child", "per_objective_child"])
def test_refit_false_fits_again_after_surrogate_or_child_change(kind: str) -> None:
    archive = archive_with_columns(X, Y_A)
    problem = state_problem()
    if kind == "surrogate":
        model: Any = InPlaceStateModel()
        manager = Single(model, targets=["f"], rows=AllRows())
        with standalone(manager, problem=problem, rng=np.random.default_rng(3)):
            manager.fit(archive)
        manager.surrogate = InPlaceStateModel(offset=5.0)
    elif kind == "post_fit_child":
        inner = InPlaceStateModel()
        model = PostFitSurrogate(inner)
        manager = Single(model, targets=["f"], rows=AllRows())
        with standalone(manager, problem=problem, rng=np.random.default_rng(3)):
            manager.fit(archive)
        model.inner = InPlaceStateModel(offset=5.0)
    else:
        model = PerObjective([InPlaceStateModel()])
        manager = Single(model, targets=["f"], rows=AllRows())
        with standalone(manager, problem=problem, rng=np.random.default_rng(3)):
            manager.fit(archive)
        model.surrogates[0] = InPlaceStateModel(offset=5.0)
    with standalone(manager, problem=problem, rng=np.random.default_rng(4)):
        prediction = manager.predict(X[:1], archive, refit=False)
    np.testing.assert_allclose(prediction.value, [[7.0]])


def test_learned_places_columns_without_rescaling_and_checks_shape() -> None:
    model = JointPredictionModel()
    problem = multi_objective_sphere_problem(2)
    archive = archive_with_columns(X, np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    manager = Single(model, targets=["f"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(5)):
        prediction = manager.predict(np.zeros((2, 2)), archive, refit=True)
    quantity = prediction.quantities["objective"]
    np.testing.assert_allclose(quantity.value, [[1.0, 2.0], [1.0, 2.0]])
    assert quantity.std is not None
    np.testing.assert_allclose(quantity.std, [[0.5, 0.25], [0.5, 0.25]])
    assert quantity.covariance is not None
    np.testing.assert_allclose(quantity.covariance, np.tile(np.eye(2), (2, 1, 1)))
    assert quantity.samples is not None
    np.testing.assert_allclose(
        quantity.samples[0], [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
    )

    wrong = Single(JointPredictionModel(), targets=["f"], rows=AllRows())
    with (
        standalone(wrong, problem=state_problem(), rng=np.random.default_rng(6)),
        pytest.raises(ValidationError, match="returned shape"),
    ):
        wrong.predict(np.zeros((2, 2)), archive, refit=True)


@pytest.mark.parametrize(
    ("model_class", "returned"),
    [
        (CovarianceJointPredictionModel, "covariance"),
        (SamplesJointPredictionModel, "samples"),
    ],
)
def test_joint_output_spanning_quantities_is_refused(
    model_class: Any, returned: str
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    archive = archive_from_rows(
        X,
        f=np.array([[1.0], [2.0], [3.0]]),
        g=np.array([[0.1], [0.2], [0.3]]),
    )
    manager = Single(model_class(), targets=["f", "g"], rows=AllRows())
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(10)),
        pytest.raises(ValidationError) as error,
    ):
        manager.predict(np.zeros((2, 2)), archive, refit=True)
    message = str(error.value)
    assert model_class.__name__ in message
    assert returned in message
    assert "more than one prediction quantity" in message
    assert "std" in message and "one kind" in message


def test_joint_output_per_quantity_fit_is_kept_for_each_quantity() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    archive = archive_from_rows(
        X,
        f=np.array([[1.0], [2.0], [3.0]]),
        g=np.array([[0.1], [np.nan], [0.3]]),
    )
    manager = Single(SplitJointModel(), targets=["f", "g"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(10)):
        prediction = manager.predict(X[:2], archive, refit=True)
    objective = prediction.quantities["objective"]
    constraint = prediction.quantities["constraint"]
    assert objective.covariance is not None and objective.samples is not None
    assert constraint.covariance is not None and constraint.samples is not None
    assert objective.covariance.shape == (2, 1, 1)
    assert constraint.covariance.shape == (2, 1, 1)


def test_joint_output_split_across_fits_is_refused() -> None:
    problem = multi_objective_sphere_problem(2)
    archive = archive_with_columns(
        X, np.array([[1.0, np.nan], [np.nan, 2.0], [3.0, 4.0]])
    )
    manager = Single(SplitJointModel(), targets=["f"], rows=AllRows())
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(11)),
        pytest.raises(ValidationError) as error,
    ):
        manager.predict(np.zeros((2, 2)), archive, refit=True)
    message = str(error.value)
    assert "SplitJointModel" in message
    assert "covariance" in message and "samples" in message
    assert "split across several fits" in message
    assert "std" in message and "one kind" in message


def test_candidate_learning_drops_joint_output_between_candidates() -> None:
    problem = multi_objective_sphere_problem(2)
    archive = archive_with_columns(X, np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    manager = Single(
        JointPredictionModel(),
        targets=["f"],
        rows=Nearest(2),
        fit_scope="candidate",
    )
    with standalone(manager, problem=problem, rng=np.random.default_rng(12)):
        prediction = manager.predict(np.array([[0.0, 0.0], [1.0, 1.0]]), archive)
    quantity = prediction.quantities["objective"]
    assert quantity.value.shape == (2, 2)
    assert quantity.covariance is None
    assert quantity.samples is None


def test_slot_state_is_refused_with_class_and_attribute() -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_with_columns(X, Y_A)
    manager = Single(SlotStateModel(), targets=["f"], rows=AllRows())
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(13)),
        pytest.raises(ValidationError) as error,
    ):
        manager.fit(archive)
    message = str(error.value)
    assert "SlotStateModel" in message
    assert "'mu'" in message


def test_inherited_slot_state_is_refused_with_child_class_and_attribute() -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_with_columns(X, Y_A)
    manager = Single(ChildSlotStateModel(), targets=["f"], rows=AllRows())
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(14)),
        pytest.raises(ValidationError) as error,
    ):
        manager.fit(archive)
    message = str(error.value)
    assert "ChildSlotStateModel" in message
    assert "'base_mu'" in message


@pytest.mark.parametrize(
    "model",
    [PrivateSlotStateModel(), ChildPrivateSlotStateModel()],
    ids=["own", "inherited"],
)
def test_private_slot_state_is_refused(model: Any) -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_with_columns(X, Y_A)
    manager = Single(model, targets=["f"], rows=AllRows())
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(17)),
        pytest.raises(ValidationError) as error,
    ):
        manager.fit(archive)
    message = str(error.value)
    assert type(model).__name__ in message
    assert "__mu" in message


def test_slot_state_in_a_child_model_is_refused() -> None:
    problem = multi_objective_sphere_problem(2)
    archive = archive_with_columns(X, np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    model = PerObjective([SlotStateModel(), EmptySlotStateModel()])
    manager = Single(model, targets=["f"], rows=AllRows())
    with (
        standalone(manager, problem=problem, rng=np.random.default_rng(15)),
        pytest.raises(ValidationError) as error,
    ):
        manager.fit(archive)
    message = str(error.value)
    assert "SlotStateModel" in message
    assert "'mu'" in message


def test_an_unset_slot_is_not_state() -> None:
    problem = multi_objective_sphere_problem(1)
    archive = archive_with_columns(X, Y_A)
    manager = Single(EmptySlotStateModel(), targets=["f"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(16)):
        manager.fit(archive)
        prediction = manager.predict(np.zeros((1, 2)), archive, refit=False)
    np.testing.assert_allclose(prediction.value, [[0.0]])
