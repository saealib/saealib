"""Tests for the dependency-free Kriging surrogate."""

from __future__ import annotations

import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from _support.problems import (
    multi_objective_sphere_problem,
    sphere_problem_bounded_by_five,
)
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from saealib.exceptions import ValidationError
from saealib.registry import build, get, to_spec
from saealib.surrogate import Kriging, RegressionSurrogate
from saealib.surrogate.training_set import Data

TRAIN_X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
TRAIN_Y = np.array([0.2, 1.1, -0.4, 2.0])
TEST_X = np.array([[0.25, 0.5], [0.75, -0.25], [2.0, 1.0]])


def _target(name: str = "f[0]", levels: object = None) -> SimpleNamespace:
    return SimpleNamespace(name=name, levels=levels)


def _data(*targets: SimpleNamespace) -> Data:
    return Data(n_features=2, targets=targets)


def _reference_gp(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    length_scales: np.ndarray,
    nugget: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def kernel(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        scaled_left = left[:, None, :] / length_scales
        scaled_right = right[None, :, :] / length_scales
        distance = np.sqrt(
            np.maximum(0.0, np.sum((scaled_left - scaled_right) ** 2, axis=-1))
        )
        scaled = np.sqrt(5.0) * distance
        return (1.0 + scaled + (5.0 / 3.0) * distance**2) * np.exp(-scaled)

    covariance = kernel(train_x, train_x) + nugget * np.eye(len(train_x))
    factor = cho_factor(covariance, lower=True, check_finite=False)
    cross = kernel(test_x, train_x)
    mean = cross @ cho_solve(factor, train_y, check_finite=False)
    solved = solve_triangular(factor[0], cross.T, lower=True, check_finite=False)
    posterior = kernel(test_x, test_x) - solved.T @ solved
    posterior = 0.5 * (posterior + posterior.T)
    return mean, np.sqrt(np.maximum(0.0, np.diag(posterior))), posterior


def test_kriging_is_registered_regression_surrogate_with_defaults() -> None:
    assert get("surrogate.Kriging") is Kriging
    assert issubclass(Kriging, RegressionSurrogate)
    assert Kriging.provides_uncertainty is True
    assert Kriging.independent_outputs is True
    model = Kriging()
    assert model.length_scale is None
    assert model.nugget == 1e-10
    assert model.joint_covariance is False
    assert model.length_scales is None
    assert model.n_features_in_ is None
    assert model.n_obj is None
    assert set(Kriging.default_transform) == {"f"}
    assert type(Kriging.default_transform["f"]).__name__ == "StandardScaling"


def test_kriging_matches_closed_form_matern52_ard_posterior() -> None:
    model = Kriging(length_scale=(0.8, 1.4), nugget=0.05, joint_covariance=True)
    model.fit(TRAIN_X, TRAIN_Y)
    prediction = model.predict(TEST_X)
    length_scales = np.array([0.8, 1.4])
    expected_mean, expected_std, expected_cov = _reference_gp(
        TRAIN_X, TRAIN_Y[:, None], TEST_X, length_scales, 0.05
    )
    np.testing.assert_allclose(prediction.value, expected_mean, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        prediction.std,
        np.repeat(expected_std[:, None], 1, axis=1),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        prediction.quantities["objective"].covariance,
        expected_cov,
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(model.length_scales, length_scales)
    assert prediction.x is not None
    np.testing.assert_array_equal(prediction.x, TEST_X)


def test_kriging_prediction_omits_covariance_by_default() -> None:
    default = Kriging(length_scale=(0.8, 1.4), nugget=0.05)
    joint = Kriging(length_scale=(0.8, 1.4), nugget=0.05, joint_covariance=True)
    default.fit(TRAIN_X, TRAIN_Y)
    joint.fit(TRAIN_X, TRAIN_Y)
    prediction = default.predict(TEST_X)
    joint_prediction = joint.predict(TEST_X)
    assert default.joint_covariance is False
    assert joint.joint_covariance is True
    assert prediction.quantities["objective"].covariance is None
    assert joint_prediction.quantities["objective"].covariance is not None
    np.testing.assert_allclose(prediction.value, joint_prediction.value)
    np.testing.assert_allclose(prediction.std, joint_prediction.std)


def test_kriging_interpolates_training_targets_with_small_nugget() -> None:
    model = Kriging()
    model.fit(TRAIN_X, TRAIN_Y)
    prediction = model.predict(TRAIN_X)
    np.testing.assert_allclose(prediction.value[:, 0], TRAIN_Y, rtol=1e-7, atol=1e-7)
    assert np.all(prediction.std >= 0.0)


def test_kriging_forecasts_each_objective_independently() -> None:
    rng = np.random.default_rng(4)
    train_y = rng.normal(size=(len(TRAIN_X), 2))
    model = Kriging(length_scale=0.9, nugget=0.02)
    model.fit(TRAIN_X, train_y)
    prediction = model.predict(TEST_X)
    assert prediction.value.shape == (len(TEST_X), 2)
    assert prediction.std is not None
    assert prediction.std.shape == (len(TEST_X), 2)
    assert prediction.quantities["objective"].covariance is None
    for column in range(2):
        separate = Kriging(length_scale=0.9, nugget=0.02, joint_covariance=True)
        separate.fit(TRAIN_X, train_y[:, column])
        single = separate.predict(TEST_X)
        np.testing.assert_allclose(
            prediction.value[:, column], single.value[:, 0], rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            prediction.std[:, column], single.std[:, 0], rtol=1e-10, atol=1e-10
        )


def test_kriging_refuses_joint_covariance_for_multiple_objectives() -> None:
    rng = np.random.default_rng(4)
    train_y = rng.normal(size=(len(TRAIN_X), 2))
    model = Kriging(length_scale=0.9, nugget=0.02, joint_covariance=True)
    with pytest.raises(ValidationError, match="single target column") as error:
        model.fit(TRAIN_X, train_y)
    message = str(error.value)
    assert "separate managers" in message and "joint_covariance=False" in message
    assert "single-objective regression only" not in message
    assert model.length_scales is None


def test_kriging_check_fit_refuses_joint_covariance_for_multiple_target_columns() -> (
    None
):
    model = Kriging(length_scale=0.9, nugget=0.02, joint_covariance=True)
    assert model.check_fit(_data(_target("f[0]"))) is True
    reason = model.check_fit(_data(_target("f[0]"), _target("g[0]")))
    assert isinstance(reason, str)
    assert "single target column" in reason
    assert "separate managers" in reason and "joint_covariance=False" in reason
    assert "single-objective regression only" not in reason


def test_kriging_broadcasts_scalar_length_scale_and_tracks_hyperparameters() -> None:
    model = Kriging(length_scale=2.5, nugget=0.1)
    model.fit(TRAIN_X, TRAIN_Y)
    np.testing.assert_allclose(model.length_scales, [2.5, 2.5])
    assert model.n_features_in_ == 2
    assert model.n_obj == 1
    fitted = model.predict(TEST_X)
    model.set_params(length_scale=(0.5, 3.0), nugget=0.2)
    assert model.length_scale == (0.5, 3.0)
    assert model.nugget == 0.2
    assert model.length_scales is None
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(TEST_X)
    model.fit(TRAIN_X, TRAIN_Y)
    np.testing.assert_allclose(model.length_scales, [0.5, 3.0])
    assert not np.allclose(model.predict(TEST_X).value, fitted.value)


@pytest.mark.parametrize(
    "length_scale",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        True,
        False,
        "1.0",
        [],
        [1.0, 0.0],
        [1.0, float("nan")],
        [1.0, -2.0],
        [True, 1.0],
        [[1.0, 2.0]],
    ],
)
def test_kriging_rejects_invalid_length_scale(length_scale) -> None:
    with pytest.raises(ValidationError, match="length_scale"):
        Kriging(length_scale=length_scale)


@pytest.mark.parametrize(
    "nugget",
    [-1e-12, float("nan"), float("inf"), float("-inf"), True, False, "0.1", None],
)
def test_kriging_rejects_invalid_nugget(nugget) -> None:
    with pytest.raises(ValidationError, match="nugget"):
        Kriging(nugget=nugget)


@pytest.mark.parametrize("joint_covariance", [1, 0, 1.0, "false", None])
def test_kriging_rejects_non_boolean_joint_covariance(joint_covariance) -> None:
    with pytest.raises(ValidationError, match="joint_covariance"):
        Kriging(joint_covariance=joint_covariance)


def test_kriging_joint_covariance_accepts_numpy_boolean() -> None:
    model = Kriging(joint_covariance=np.bool_(True))
    assert model.joint_covariance is True


def test_kriging_rejects_invalid_hyperparameter_assignment() -> None:
    model = Kriging(length_scale=1.5, nugget=0.01)
    with pytest.raises(ValidationError, match="length_scale"):
        model.set_params(length_scale=0.0)
    with pytest.raises(ValidationError, match="nugget"):
        model.set_params(nugget=-1.0)
    assert model.length_scale == 1.5
    assert model.nugget == 0.01


@pytest.mark.parametrize(
    ("train_x", "train_y"),
    [
        (np.empty((0, 2)), np.empty((0, 1))),
        (np.array([0.0, 1.0]), np.array([0.0])),
        (np.empty((2, 0)), np.array([0.0, 1.0])),
        (np.array([[0.0, np.nan]]), np.array([0.0])),
        (np.array([[0.0, np.inf]]), np.array([0.0])),
        (TRAIN_X, np.zeros((3, 1))),
        (TRAIN_X, np.full((4, 1), np.nan)),
        (TRAIN_X, np.empty((4, 0))),
        (TRAIN_X, np.array([1.0, 2.0, 3.0])),
    ],
)
def test_kriging_fit_rejects_invalid_training_arrays(train_x, train_y) -> None:
    with pytest.raises(ValidationError):
        Kriging().fit(train_x, train_y)


def test_kriging_refuses_per_feature_length_scale_width_mismatch() -> None:
    model = Kriging(length_scale=(1.0, 2.0, 3.0))
    with pytest.raises(ValidationError, match="features"):
        model.fit(TRAIN_X, TRAIN_Y)
    assert model.length_scales is None
    assert isinstance(model._check_training_rows(TRAIN_X, 1), str)


def test_kriging_check_problem_refuses_joint_covariance_for_multiple_objectives() -> (
    None
):
    model = Kriging(length_scale=1.0, joint_covariance=True)
    with pytest.raises(ValidationError, match="single objective") as error:
        model.check_problem(multi_objective_sphere_problem(2), None)
    message = str(error.value)
    assert "PerObjective" not in message
    assert "single-objective regression only" not in message
    assert "joint_covariance=False" in message


def test_kriging_check_problem_warns_on_length_scale_width_mismatch() -> None:
    model = Kriging(length_scale=(1.0, 2.0, 3.0))
    with pytest.warns(RuntimeWarning, match="length_scale"):
        assert model.check_problem(sphere_problem_bounded_by_five(), None) == ()


def test_kriging_check_fit_uses_encoded_feature_width() -> None:
    model = Kriging(length_scale=(1.0, 2.0, 3.0), nugget=0.01)
    assert model.check_fit(Data(n_features=3, targets=(_target("f[0]"),))) is True
    reason = model.check_fit(_data(_target("f[0]")))
    assert isinstance(reason, str)
    assert "length_scale" in reason and "encoded feature width is 2" in reason
    train_x = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    model.fit(train_x, np.array([0.2, 1.1, -0.4, 2.0]))
    np.testing.assert_allclose(model.length_scales, [1.0, 2.0, 3.0])
    assert model.predict(np.array([[0.25, 0.5, 0.25]])).value.shape == (1, 1)


def test_kriging_rejects_singular_covariance_when_nugget_is_zero() -> None:
    duplicate_x = np.array([[0.0, 0.0], [0.0, 0.0]])
    model = Kriging(nugget=0.0)
    with pytest.raises(ValidationError, match="increase nugget"):
        model.fit(duplicate_x, np.array([0.0, 1.0]))
    assert model.length_scales is None
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(duplicate_x)


def test_kriging_rejects_duplicate_rows_away_from_first_and_clears_fit() -> None:
    model = Kriging(nugget=0.0)
    model.fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    assert model.length_scales is not None
    with pytest.raises(ValidationError, match="duplicate"):
        model.fit(
            np.array([[0.0], [0.1], [0.1]]),
            np.array([0.0, 1.0, 2.0]),
        )
    assert model.length_scales is None
    assert model.n_features_in_ is None
    assert model.n_obj is None
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(np.array([[0.0]]))


def test_kriging_fit_owns_training_array_for_mean_and_covariance() -> None:
    train_x = TRAIN_X.copy()
    model = Kriging(length_scale=(0.8, 1.4), nugget=0.03, joint_covariance=True)
    model.fit(train_x, TRAIN_Y)
    expected = model.predict(TEST_X)
    expected_covariance = expected.quantities["objective"].covariance.copy()
    train_x[:] = 7.0
    actual = model.predict(TEST_X)
    np.testing.assert_allclose(actual.value, expected.value)
    np.testing.assert_allclose(actual.std, expected.std)
    np.testing.assert_allclose(
        actual.quantities["objective"].covariance, expected_covariance
    )


def test_kriging_predict_validates_state_and_queries() -> None:
    model = Kriging(joint_covariance=True)
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(TEST_X)
    model.fit(TRAIN_X, TRAIN_Y)
    single = model.predict(TRAIN_X[0])
    assert single.value.shape == (1, 1)
    empty = model.predict(np.empty((0, 2)))
    assert empty.value.shape == (0, 1)
    assert empty.std is not None and empty.std.shape == (0, 1)
    assert empty.quantities["objective"].covariance.shape == (0, 0)
    for bad in (
        np.array([0.0, 1.0, 2.0]),
        np.zeros((2, 3)),
        np.array([[0.0, np.nan]]),
        np.zeros((2, 1, 2)),
    ):
        with pytest.raises(ValidationError):
            model.predict(bad)


def test_kriging_check_fit_and_row_checks_describe_real_targets() -> None:
    model = Kriging()
    assert model.check_fit(_data(_target("f[0]"), _target("g[0]"))) is True
    reason = model.check_fit(_data(_target("f[0]", (0, 1))))
    assert isinstance(reason, str) and reason
    assert model._check_training_rows(TRAIN_X, 1) is True
    for bad in (np.empty((0, 2)), np.array([0.0, 1.0]), np.array([[np.nan, 0.0]])):
        refusal = model._check_training_rows(bad, 1)
        assert isinstance(refusal, str) and refusal


def test_kriging_changing_length_scale_alone_invalidates_fit() -> None:
    model = Kriging(length_scale=(0.8, 1.2), nugget=0.03)
    model.fit(TRAIN_X, TRAIN_Y)
    assert model.length_scales is not None
    model.set_params(length_scale=(0.4, 2.0))
    assert model.length_scales is None
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(TEST_X)
    model.fit(TRAIN_X, TRAIN_Y)
    np.testing.assert_allclose(model.length_scales, [0.4, 2.0])
    model.length_scale = 1.5
    assert model.length_scales is None
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(TEST_X)


def test_kriging_changing_nugget_alone_invalidates_fit() -> None:
    model = Kriging(length_scale=(0.8, 1.2), nugget=0.03)
    model.fit(TRAIN_X, TRAIN_Y)
    assert model.length_scales is not None
    model.set_params(nugget=0.2)
    assert model.length_scales is None
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(TEST_X)
    model.fit(TRAIN_X, TRAIN_Y)
    assert model.nugget == 0.2
    model.nugget = 0.05
    assert model.length_scales is None
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(TEST_X)


def test_kriging_length_scales_returns_independent_copy() -> None:
    model = Kriging(length_scale=(0.8, 1.2), nugget=0.03)
    model.fit(TRAIN_X, TRAIN_Y)
    returned = model.length_scales
    assert returned is not None
    returned[:] = 99.0
    np.testing.assert_allclose(model.length_scales, [0.8, 1.2])
    assert model.length_scales is not model.length_scales


def test_kriging_learns_length_scales_by_default() -> None:
    rng = np.random.default_rng(8)
    train_x = rng.random((24, 3))
    train_y = np.sin(4.0 * train_x[:, 0]) + 0.5 * train_x[:, 1]
    test_x = rng.random((6, 3))
    model = Kriging(nugget=1e-6)
    model.fit(train_x, train_y)
    learned = model.length_scales
    assert learned is not None and learned.shape == (3,)
    assert np.all(np.isfinite(learned))
    assert np.all((learned >= 1e-2) & (learned <= 1e2))
    assert learned[0] < learned[2]
    prediction = model.predict(test_x)
    assert np.all(np.isfinite(prediction.value))
    assert np.all(np.isfinite(prediction.std))
    assert np.std(prediction.value[:, 0]) > 0.05
    unit_mean, unit_std, _ = _reference_gp(
        train_x, train_y[:, None], test_x, learned, 1e-6
    )
    coefficients = np.linalg.solve(
        _reference_covariance(train_x, learned, 1e-6), train_y
    )
    variance = float(train_y @ coefficients) / len(train_y)
    np.testing.assert_allclose(
        prediction.value[:, 0], unit_mean[:, 0], rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(
        prediction.std[:, 0],
        unit_std * np.sqrt(variance),
        rtol=1e-4,
        atol=1e-7,
    )


def test_kriging_learned_joint_covariance_scales_with_signal_variance() -> None:
    rng = np.random.default_rng(14)
    train_x = rng.random((18, 2))
    train_y = np.sin(3.0 * train_x[:, 0]) + 0.5 * train_x[:, 1]
    test_x = rng.random((4, 2))
    model = Kriging(nugget=1e-6, joint_covariance=True)
    model.fit(train_x, train_y)
    prediction = model.predict(test_x)
    scaled = Kriging(nugget=1e-6, joint_covariance=True)
    scaled.fit(train_x, 1000.0 * train_y)
    scaled_prediction = scaled.predict(test_x)
    covariance = prediction.quantities["objective"].covariance
    scaled_covariance = scaled_prediction.quantities["objective"].covariance
    assert covariance is not None and scaled_covariance is not None
    np.testing.assert_allclose(
        scaled.length_scales, model.length_scales, rtol=1e-5, atol=1e-8
    )
    np.testing.assert_allclose(
        scaled_covariance, 1e6 * covariance, rtol=1e-5, atol=1e-8
    )
    learned = model.length_scales
    assert learned is not None
    correlation_covariance = _reference_covariance(train_x, learned, 1e-6)
    factor = cho_factor(correlation_covariance, lower=True, check_finite=False)
    alpha = cho_solve(factor, train_y, check_finite=False)
    signal_variance = float(train_y @ alpha) / len(train_y)
    _, _, expected_correlation_covariance = _reference_gp(
        train_x, train_y[:, None], test_x, learned, 1e-6
    )
    np.testing.assert_allclose(
        covariance,
        signal_variance * expected_correlation_covariance,
        rtol=1e-8,
        atol=1e-10,
    )


def test_kriging_learned_length_scales_use_all_target_columns() -> None:
    rng = np.random.default_rng(15)
    train_x = rng.random((24, 2))
    train_y = np.column_stack(
        [
            np.sin(4.0 * train_x[:, 0]),
            np.sin(4.0 * train_x[:, 1]),
        ]
    )
    model = Kriging(nugget=1e-6)
    model.fit(train_x, train_y)
    learned = model.length_scales
    assert learned is not None and learned.shape == (2,)
    assert learned[1] < 10.0
    test_x = rng.random((8, 2))
    expected = np.column_stack(
        [
            np.sin(4.0 * test_x[:, 0]),
            np.sin(4.0 * test_x[:, 1]),
        ]
    )
    prediction = model.predict(test_x)
    assert np.all(np.max(np.abs(prediction.value - expected), axis=0) < 0.05)


def test_kriging_learns_accurate_predictions_in_raw_large_input_units() -> None:
    rng = np.random.default_rng(16)
    ranges = np.array([1000.0, 100000.0])
    train_x = rng.random((36, 2)) * ranges

    def values(points: np.ndarray) -> np.ndarray:
        return np.sin(2.0 * np.pi * points[:, 0] / ranges[0]) + 0.5 * np.cos(
            2.0 * np.pi * points[:, 1] / ranges[1]
        )

    train_y = values(train_x)
    test_x = rng.random((8, 2)) * ranges
    model = Kriging(nugget=1e-8)
    model.fit(train_x, train_y)
    learned = model.length_scales
    assert learned is not None
    assert np.all((learned >= 1e-2 * ranges) & (learned <= 1e2 * ranges))
    prediction = model.predict(test_x)
    rmse = float(np.sqrt(np.mean((prediction.value[:, 0] - values(test_x)) ** 2)))
    baseline = float(np.sqrt(np.mean((float(np.mean(train_y)) - values(test_x)) ** 2)))
    assert rmse < 0.1 * baseline


def test_kriging_learns_finite_scales_for_constant_feature_columns() -> None:
    train_x = np.column_stack([TRAIN_X, np.full(len(TRAIN_X), 4.0)])
    model = Kriging(nugget=1e-6)
    model.fit(train_x, TRAIN_Y)
    scales = model.length_scales
    assert scales is not None
    assert np.all(np.isfinite(scales)) and np.all(scales > 0.0)
    assert 0.0 < scales[2] <= 1e2
    prediction = model.predict(np.column_stack([TEST_X, np.full(len(TEST_X), 4.0)]))
    assert np.all(np.isfinite(prediction.value))


def test_kriging_learned_bounds_are_per_feature_for_mixed_scales() -> None:
    rng = np.random.default_rng(26)
    ranges = np.array([1.0, 1e6])
    train_x = rng.random((30, 2)) * ranges
    train_y = np.sin(2.0 * np.pi * train_x[:, 0]) + 0.5 * np.cos(
        2.0 * np.pi * train_x[:, 1] / ranges[1]
    )
    model = Kriging(nugget=1e-8)
    model.fit(train_x, train_y)
    scales = model.length_scales
    assert scales is not None
    assert np.all(scales >= 1e-2 * ranges) and np.all(scales <= 1e2 * ranges)


def _reference_covariance(
    train_x: np.ndarray, length_scales: np.ndarray, nugget: float
) -> np.ndarray:
    def kernel(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        scaled_left = left[:, None, :] / length_scales
        scaled_right = right[None, :, :] / length_scales
        distance = np.sqrt(
            np.maximum(0.0, np.sum((scaled_left - scaled_right) ** 2, axis=-1))
        )
        scaled = np.sqrt(5.0) * distance
        return (1.0 + scaled + (5.0 / 3.0) * distance**2) * np.exp(-scaled)

    return kernel(train_x, train_x) + nugget * np.eye(len(train_x))


def test_kriging_constant_target_warns_and_keeps_finite_scales() -> None:
    model = Kriging()
    with pytest.warns(RuntimeWarning, match="constant"):
        model.fit(TRAIN_X, np.full(len(TRAIN_X), 7.0))
    scales = model.length_scales
    assert scales is not None and np.all(np.isfinite(scales))
    assert np.all((scales > 0.0) & (scales <= 1e2))
    prediction = model.predict(TEST_X)
    assert np.all(np.isfinite(prediction.value))
    assert np.all(np.isfinite(prediction.std))
    np.testing.assert_allclose(prediction.value[:, 0], 7.0, rtol=1e-3, atol=1e-3)


def test_kriging_constant_target_fallback_scales_raw_large_inputs() -> None:
    ranges = np.array([1e3, 1e5])
    train_x = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]]) * ranges
    model = Kriging()
    with pytest.warns(RuntimeWarning, match="constant"):
        model.fit(train_x, np.full(len(train_x), 7.0))
    np.testing.assert_array_equal(model.length_scales, 1e2 * ranges)


def test_kriging_check_fit_allows_sequence_when_encoded_width_is_unknown() -> None:
    model = Kriging(length_scale=(1.0, 2.0, 3.0))
    assert model.check_fit(Data(n_features=None, targets=(_target("f[0]"),))) is True


def test_kriging_optimizer_failure_warns_once_with_finite_scales(monkeypatch) -> None:
    import saealib.surrogate._kriging as kriging_module

    class Failed:
        def __init__(self, x):
            self.x = np.asarray(x, dtype=float)
            self.fun = 1e100
            self.success = False

    monkeypatch.setattr(
        kriging_module,
        "minimize",
        lambda fun, start, **kwargs: Failed(start),
    )
    model = Kriging()
    with pytest.warns(RuntimeWarning, match="fallback") as caught:
        model.fit(TRAIN_X, TRAIN_Y)
    assert len(caught) == 1
    scales = model.length_scales
    assert scales is not None and np.all(np.isfinite(scales))
    assert np.all(scales > 0.0)
    prediction = model.predict(TEST_X)
    assert np.all(np.isfinite(prediction.value))
    assert np.all(np.isfinite(prediction.std))


def test_kriging_tiny_length_scale_stays_finite() -> None:
    model = Kriging(length_scale=1e-200, nugget=1e-10, joint_covariance=True)
    model.fit(TRAIN_X, TRAIN_Y)
    prediction = model.predict(TEST_X)
    assert np.all(np.isfinite(prediction.value))
    assert np.all(np.isfinite(prediction.std))
    covariance = prediction.quantities["objective"].covariance
    assert covariance is not None and np.all(np.isfinite(covariance))


def test_kriging_copy_deepcopy_pickle_and_spec_roundtrip_preserve_predictions() -> None:
    model = Kriging(length_scale=(0.8, 1.2), nugget=0.03, joint_covariance=True)
    model.fit(TRAIN_X, TRAIN_Y)
    expected = model.predict(TEST_X)
    expected_covariance = expected.quantities["objective"].covariance.copy()
    for duplicate in (
        copy.copy(model),
        copy.deepcopy(model),
        pickle.loads(pickle.dumps(model)),
    ):
        actual = duplicate.predict(TEST_X)
        np.testing.assert_allclose(actual.value, expected.value)
        np.testing.assert_allclose(actual.std, expected.std)
        np.testing.assert_allclose(
            actual.quantities["objective"].covariance, expected_covariance
        )
        assert duplicate.provides_uncertainty is True
        assert duplicate.joint_covariance is True
    rebuilt = build(to_spec(model))
    assert isinstance(rebuilt, Kriging)
    assert rebuilt.length_scale == (0.8, 1.2)
    assert rebuilt.nugget == 0.03
    assert rebuilt.joint_covariance is True
    rebuilt.fit(TRAIN_X, TRAIN_Y)
    rebuilt_prediction = rebuilt.predict(TEST_X)
    np.testing.assert_allclose(rebuilt_prediction.value, expected.value)
    np.testing.assert_allclose(
        rebuilt_prediction.quantities["objective"].covariance, expected_covariance
    )
