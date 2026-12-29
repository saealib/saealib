"""Learned state data, state restoration, and column predictions."""

from __future__ import annotations

import numpy as np
import pytest
from _support.learning_fixtures import (
    InPlaceStateModel,
    JointPredictionModel,
    ToggleFailModel,
    UncopyableStateModel,
    archive_with_columns,
    state_problem,
)
from _support.problems import multi_objective_sphere_problem

from saealib import ValidationError, standalone
from saealib.surrogate import (
    AllRows,
    PerObjectiveSurrogate,
    PostFitSurrogate,
    SingleSurrogateManager,
)

X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
Y_A = np.array([[1.0], [2.0], [3.0]])
Y_B = np.array([[5.0], [6.0], [7.0]])


def test_state_survives_in_place_updates_and_restores_previous_model() -> None:
    model = InPlaceStateModel()
    archive_a = archive_with_columns(X, Y_A)
    archive_b = archive_with_columns(X, Y_B)
    manager = SingleSurrogateManager(model, targets=["f"], rows=AllRows())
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
    manager = SingleSurrogateManager(model, targets=["f"], rows=AllRows())
    with standalone(manager, problem=state_problem(), rng=np.random.default_rng(1)):
        manager.fit(archive_a)
        model.fit(X, Y_B)
        value = manager.predict(X[:1], archive_a, refit=False).value
        np.testing.assert_allclose(value, [[2.0]])
        np.testing.assert_allclose(model._state, [3.0, 6.0, 0.0])


def test_per_objective_children_keep_their_own_state_without_copying() -> None:
    first = UncopyableStateModel()
    second = UncopyableStateModel(offset=10.0)
    model = PerObjectiveSurrogate([first, second])
    targets_a = np.column_stack([Y_A[:, 0], Y_A[:, 0] + 1.0])
    targets_b = np.column_stack([Y_B[:, 0], Y_B[:, 0] + 1.0])
    archive_a = archive_with_columns(X, targets_a)
    problem = multi_objective_sphere_problem(2)
    manager = SingleSurrogateManager(model, targets=["f"], rows=AllRows())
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
    manager = SingleSurrogateManager(model, targets=["f"], rows=AllRows())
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
    manager = SingleSurrogateManager(model, targets=["f"], rows=AllRows())
    with standalone(manager, problem=state_problem(), rng=np.random.default_rng(4)):
        manager.fit(archive_a)
        model.fit(X, Y_B)
        with pytest.raises(RuntimeError, match="prediction failed"):
            manager.predict(X[:1], archive_a, refit=False)
        assert model.fail is False
        np.testing.assert_allclose(model._state, [3.0, 6.0, 0.0])


def test_learned_places_columns_without_rescaling_and_checks_shape() -> None:
    model = JointPredictionModel()
    problem = multi_objective_sphere_problem(2)
    archive = archive_with_columns(X, np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    manager = SingleSurrogateManager(model, targets=["f"], rows=AllRows())
    with standalone(manager, problem=problem, rng=np.random.default_rng(5)):
        prediction = manager.predict(np.zeros((2, 2)), archive, refit=True)
    channel = prediction.channels["objective"]
    np.testing.assert_allclose(channel.value, [[1.0, 2.0], [1.0, 2.0]])
    assert channel.std is not None
    np.testing.assert_allclose(channel.std, [[0.5, 0.25], [0.5, 0.25]])
    assert channel.covariance is not None
    np.testing.assert_allclose(channel.covariance, np.tile(np.eye(2), (2, 1, 1)))
    assert channel.samples is not None
    np.testing.assert_allclose(channel.samples[0], [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])

    wrong = SingleSurrogateManager(
        JointPredictionModel(), targets=["f"], rows=AllRows()
    )
    with (
        standalone(wrong, problem=state_problem(), rng=np.random.default_rng(6)),
        pytest.raises(ValidationError, match="returned shape"),
    ):
        wrong.predict(np.zeros((2, 2)), archive, refit=True)
