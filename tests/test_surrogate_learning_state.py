"""Learned state data, state restoration, and the transformed-target marker."""

from __future__ import annotations

import numpy as np
import pytest
from _support.component_fakes import archive_from_rows
from _support.learning_fixtures import (
    ArchiveRecorder,
    CallsOtherModel,
    InPlaceStateModel,
    JointPredictionModel,
    RecordingScaledModel,
    UncopyableStateModel,
    state_problem,
)

from saealib import RangeScaling, ValidationError, standalone
from saealib.surrogate import (
    PerObjectiveSurrogate,
    PostFitSurrogate,
    SurrogatePrediction,
    learning,
)

X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
Y_A = np.array([[1.0], [2.0], [3.0]])
Y_B = np.array([[5.0], [6.0], [7.0]])


def test_state_survives_in_place_updates_and_restores_previous_model() -> None:
    model = InPlaceStateModel()
    with standalone(model, problem=state_problem(), rng=np.random.default_rng(0)):
        model.fit(X, Y_A)
        state_a = learning._take_state(model)
        learned_a = learning._Learned(model, [([0], state_a, [(0.0, 1.0)])], 1)
        first_matrix = model._matrix.copy()
        model.fit(X, Y_B)
        state_b = learning._take_state(model)
        learned_b = learning._Learned(model, [([0], state_b, [(0.0, 1.0)])], 1)
        assert model is learned_a.model
        assert model.calls == 2
        assert not np.array_equal(first_matrix, model._matrix)

        value_a, std_a, joint_a = learned_a(X[:1])
        np.testing.assert_allclose(value_a, [[2.0]])
        assert std_a is None
        assert joint_a == (None, None)
        assert model.calls == 2
        np.testing.assert_allclose(model._state, [3.0, 6.0, 0.0])

        value_b, _, _ = learned_b(X[:1])
        np.testing.assert_allclose(value_b, [[6.0]])
        np.testing.assert_allclose(model._state, [3.0, 6.0, 0.0])


def test_state_is_taken_without_copying_an_uncopyable_model() -> None:
    model = UncopyableStateModel()
    with standalone(model, problem=state_problem(), rng=np.random.default_rng(1)):
        model.fit(X, Y_A)
        state_a = learning._take_state(model)
        learned_a = learning._Learned(model, [([0], state_a, [(0.0, 1.0)])], 1)
        model.fit(X, Y_B)
        value, _, _ = learned_a(X[:1])
        np.testing.assert_allclose(value, [[2.0]])
        np.testing.assert_allclose(model._state, [3.0, 6.0, 0.0])


def test_per_objective_children_keep_their_own_state_without_copying() -> None:
    first = UncopyableStateModel()
    second = UncopyableStateModel(offset=10.0)
    model = PerObjectiveSurrogate([first, second])
    targets_a = np.column_stack([Y_A[:, 0], Y_A[:, 0] + 1.0])
    targets_b = np.column_stack([Y_B[:, 0], Y_B[:, 0] + 1.0])
    with standalone(model, problem=state_problem(), rng=np.random.default_rng(2)):
        model.fit(X, targets_a)
        state_a = learning._take_state(model)
        learned_a = learning._Learned(
            model,
            [([0, 1], state_a, [(0.0, 1.0), (0.0, 1.0)])],
            2,
        )
        components = {id(component) for component, _ in state_a}
        assert components == {id(model), id(first), id(second)}
        model.fit(X, targets_b)
        value_a, _, _ = learned_a(X[:1])
        np.testing.assert_allclose(value_a, [[2.0, 13.0]])
        np.testing.assert_allclose(first._state, [3.0, 6.0, 0.0])
        np.testing.assert_allclose(second._state, [3.0, 7.0, 10.0])
        assert model.surrogates[0] is first
        assert model.surrogates[1] is second


def test_post_fit_child_state_is_restored_and_previous_prediction_kept() -> None:
    inner = UncopyableStateModel(offset=5.0)
    model = PostFitSurrogate(inner)
    with standalone(model, problem=state_problem(), rng=np.random.default_rng(3)):
        model.fit(X, Y_A)
        state_a = learning._take_state(model)
        learned_a = learning._Learned(model, [([0], state_a, [(0.0, 1.0)])], 1)
        assert {id(component) for component, _ in state_a} == {id(model), id(inner)}
        model.fit(X, Y_B)
        value_a, _, _ = learned_a(X[:1])
        np.testing.assert_allclose(value_a, [[7.0]])
        np.testing.assert_allclose(inner._state, [3.0, 6.0, 5.0])
        assert model.inner is inner


def test_prediction_failure_restores_the_state_it_found() -> None:
    model = InPlaceStateModel()
    with standalone(model, problem=state_problem(), rng=np.random.default_rng(4)):
        model.fit(X, Y_A)
        model.fail = True
        state_a = learning._take_state(model)
        learned_a = learning._Learned(model, [([0], state_a, [(0.0, 1.0)])], 1)
        model.fail = False
        model.fit(X, Y_B)
        with pytest.raises(RuntimeError, match="prediction failed"):
            learned_a(X[:1])
        assert model.fail is False
        np.testing.assert_allclose(model._state, [3.0, 6.0, 0.0])


def test_learned_rescales_values_std_and_equal_width_joint_information() -> None:
    model = JointPredictionModel()
    learned = learning._Learned(
        model,
        [([0, 1], None, [(1.0, 2.0), (3.0, 2.0)])],
        2,
    )
    value, std, joint = learned(np.zeros((2, 2)))
    np.testing.assert_allclose(value, [[3.0, 7.0], [3.0, 7.0]])
    assert std is not None
    np.testing.assert_allclose(std, [[1.0, 0.5], [1.0, 0.5]])
    assert joint is not None
    covariance, samples = joint
    assert covariance is not None
    np.testing.assert_allclose(covariance, np.tile(4.0 * np.eye(2), (2, 1, 1)))
    assert samples is not None
    np.testing.assert_allclose(
        samples[0],
        [[1.0, 5.0], [5.0, 9.0], [9.0, 13.0]],
    )


def test_learned_drops_covariance_when_widths_differ_and_checks_shape() -> None:
    model = JointPredictionModel()
    learned = learning._Learned(
        model,
        [([0, 1], None, [(1.0, 2.0), (3.0, 3.0)])],
        2,
    )
    value, std, joint = learned(np.zeros((2, 2)))
    np.testing.assert_allclose(value, [[3.0, 9.0], [3.0, 9.0]])
    assert std is not None
    np.testing.assert_allclose(std, [[1.0, 0.75], [1.0, 0.75]])
    assert joint is not None
    covariance, samples = joint
    assert covariance is None
    assert samples is not None
    np.testing.assert_allclose(samples[0, 0], [1.0, 6.0])
    with pytest.raises(ValidationError):
        learning._Learned(model, [([0], None, [(0.0, 1.0)])], 1)(np.zeros((2, 2)))
    with pytest.raises(ValidationError):
        learning._Learned(model, [([0, 1], None, [(0.0, 1.0)])], 2)(np.zeros((2, 2)))


def test_transformed_marker_skips_target_scaling_once_per_call() -> None:
    problem = state_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = np.array([[10.0], [20.0], [40.0]])
    plain = RecordingScaledModel()
    with standalone(plain, problem=problem, rng=np.random.default_rng(5)):
        plain.fit(x, y)
    assert not np.allclose(plain.seen_y[0], y)
    np.testing.assert_allclose(plain.seen_y[0].mean(), 0.0, atol=1e-12)
    assert vars(plain)["_fitted_transform"][1] is not None

    marked = RecordingScaledModel()
    with standalone(marked, problem=problem, rng=np.random.default_rng(5)):
        marked.fit(x, y)
        assert vars(marked)["_fitted_transform"][1] is not None
        with learning._transformed_targets(marked):
            marked.fit(x, y)
            with learning._transformed_targets(marked), pytest.raises(RuntimeError):
                raise RuntimeError("inside")
            marked.fit(x, y)
        assert np.array_equal(marked.seen_y[1], y)
        assert np.array_equal(marked.seen_y[2], y)
        assert vars(marked)["_fitted_transform"][1] is None
        marked.fit(x, y)
        assert not np.allclose(marked.seen_y[3], y)
        assert vars(marked)["_fitted_transform"][1] is not None


def test_transformed_marker_reaches_a_child_model_fit() -> None:
    problem = state_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = np.array([[10.0], [20.0], [40.0]])
    inner = RecordingScaledModel()
    model = PostFitSurrogate(inner)
    with (
        standalone(model, problem=problem, rng=np.random.default_rng(6)),
        learning._transformed_targets(model),
    ):
        model.fit(x, y)
    assert np.array_equal(inner.seen_y[0], y)


def test_transformed_marker_does_not_reach_an_unrelated_model_fit() -> None:
    problem = state_problem()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = np.array([[10.0], [20.0], [40.0]])
    external = RecordingScaledModel()

    def fit_external(train_x: np.ndarray, train_y: np.ndarray) -> None:
        with standalone(external, problem=problem, rng=np.random.default_rng(8)):
            external.fit(train_x, train_y)

    model = CallsOtherModel(fit_external)
    with (
        standalone(model, problem=problem, rng=np.random.default_rng(8)),
        learning._transformed_targets(model),
    ):
        model.fit(x, y)
    assert np.array_equal(model.seen_y[0], y)
    assert not np.allclose(external.seen_y[0], y)
    np.testing.assert_allclose(external.seen_y[0].mean(), 0.0, atol=1e-12)


def test_transformed_marker_does_not_change_acquisition_scoring() -> None:
    problem = state_problem()
    acquisition = ArchiveRecorder().with_transform(f=RangeScaling())
    archive = archive_from_rows(
        np.arange(6.0).reshape(3, 2), f=np.array([[1.0], [2.0], [3.0]])
    )
    prediction = SurrogatePrediction.objective(value=np.ones((2, 1)))
    model = RecordingScaledModel()
    with (
        standalone(acquisition, problem=problem, rng=np.random.default_rng(9)),
        learning._transformed_targets(model),
    ):
        acquisition.evaluate(np.zeros((2, 2)), prediction, archive)
    seen = acquisition.seen[0]
    np.testing.assert_allclose(seen.min(), 0.0)
    np.testing.assert_allclose(seen.max(), 1.0)
    assert not np.allclose(seen, archive.get_array("f"))
