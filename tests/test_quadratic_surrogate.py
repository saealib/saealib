"""Tests for the quadratic response-surface surrogate."""

from __future__ import annotations

import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from saealib.exceptions import ValidationError
from saealib.registry import build, get, to_spec
from saealib.surrogate import Quadratic, RegressionSurrogate
from saealib.surrogate.training_set import Data


def _target(name: str = "f[0]", levels: object = None) -> SimpleNamespace:
    return SimpleNamespace(name=name, levels=levels)


def _data(*targets: SimpleNamespace) -> Data:
    return Data(n_features=2, targets=targets)


def _quadratic_values(points: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    x0 = points[:, 0]
    x1 = points[:, 1]
    basis = np.column_stack([np.ones(len(points)), x0, x1, x0 * x0, x0 * x1, x1 * x1])
    return basis @ coefficients


def test_quadratic_is_registered_regression_surrogate_without_uncertainty() -> None:
    assert get("surrogate.Quadratic") is Quadratic
    assert issubclass(Quadratic, RegressionSurrogate)
    assert Quadratic.provides_uncertainty is False
    model = Quadratic()
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict([[0.0, 0.0]])


def test_quadratic_recovers_full_second_order_polynomial() -> None:
    rng = np.random.default_rng(11)
    train_x = rng.uniform(-2.0, 2.0, size=(18, 2))
    test_x = rng.uniform(-2.0, 2.0, size=(7, 2))
    coefficients = np.array([1.25, -0.5, 2.0, 0.75, -1.25, 0.4])
    train_y = _quadratic_values(train_x, coefficients)
    model = Quadratic()
    model.fit(train_x, train_y)
    prediction = model.predict(test_x)
    expected = _quadratic_values(test_x, coefficients)
    np.testing.assert_allclose(
        prediction.value, expected[:, None], rtol=1e-10, atol=1e-10
    )
    assert prediction.std is None
    assert prediction.x is not None
    np.testing.assert_array_equal(prediction.x, test_x)


def test_quadratic_fits_multiple_objectives_independently() -> None:
    rng = np.random.default_rng(12)
    train_x = rng.uniform(-1.0, 1.0, size=(12, 3))
    test_x = rng.uniform(-1.0, 1.0, size=(4, 3))
    train_y = np.column_stack(
        [
            np.sum(train_x**2, axis=1),
            train_x[:, 0] - 2.0 * train_x[:, 1] + train_x[:, 2] ** 2,
        ]
    )
    model = Quadratic()
    model.fit(train_x, train_y)
    prediction = model.predict(test_x)
    assert prediction.value.shape == (4, 2)
    assert prediction.std is None
    expected = np.column_stack(
        [
            np.sum(test_x**2, axis=1),
            test_x[:, 0] - 2.0 * test_x[:, 1] + test_x[:, 2] ** 2,
        ]
    )
    np.testing.assert_allclose(prediction.value, expected, rtol=1e-10, atol=1e-10)


def test_quadratic_handles_underdetermined_and_rank_deficient_training_data() -> None:
    underdetermined_x = np.array([[0.0, 0.0], [1.0, 2.0]])
    underdetermined_y = np.array([3.0, -1.0])
    model = Quadratic()
    model.fit(underdetermined_x, underdetermined_y)
    prediction = model.predict(underdetermined_x)
    assert np.isfinite(prediction.value).all()
    np.testing.assert_allclose(prediction.value[:, 0], underdetermined_y, atol=1e-10)
    duplicated_x = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    duplicated_y = np.array([1.0, 2.0, 3.0])
    model.fit(duplicated_x, duplicated_y)
    probe = np.array([[1.0, 1.0], [-2.0, 4.0]])
    repeated = model.predict(probe)
    assert np.isfinite(repeated.value).all()
    design = np.column_stack(
        [
            np.ones(len(duplicated_x)),
            duplicated_x,
            duplicated_x[:, 0] ** 2,
            duplicated_x[:, 0] * duplicated_x[:, 1],
            duplicated_x[:, 1] ** 2,
        ]
    )
    coefficients, *_ = np.linalg.lstsq(design, duplicated_y, rcond=None)
    expected_design = np.column_stack(
        [
            np.ones(len(probe)),
            probe,
            probe[:, 0] ** 2,
            probe[:, 0] * probe[:, 1],
            probe[:, 1] ** 2,
        ]
    )
    np.testing.assert_allclose(
        repeated.value[:, 0], expected_design @ coefficients, atol=1e-10
    )
    np.testing.assert_allclose(repeated.value[0, 0], 2.0, atol=1e-10)


@pytest.mark.parametrize(
    ("train_x", "train_y"),
    [
        (np.empty((0, 2)), np.empty((0, 1))),
        (np.array([0.0, 1.0]), np.array([0.0])),
        (np.empty((2, 0)), np.array([0.0, 1.0])),
        (np.array([[0.0, np.nan]]), np.array([0.0])),
        (np.array([[0.0, np.inf]]), np.array([0.0])),
        (np.array([[0.0, 1.0], [2.0, 3.0]]), np.array([0.0])),
        (np.array([[0.0, 1.0], [2.0, 3.0]]), np.array([0.0, np.nan])),
        (np.array([[0.0, 1.0], [2.0, 3.0]]), np.empty((2, 0))),
        (np.array([[0.0, 1.0], [2.0, 3.0]]), np.zeros((2, 1, 1))),
    ],
)
def test_quadratic_fit_rejects_invalid_training_arrays(train_x, train_y) -> None:
    with pytest.raises(ValidationError):
        Quadratic().fit(train_x, train_y)


def test_quadratic_failed_fit_clears_fitted_state() -> None:
    model = Quadratic()
    model.fit(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0.0, 1.0]))
    with pytest.raises(ValidationError):
        model.fit(np.empty((0, 2)), np.empty((0, 1)))
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict([[0.0, 0.0]])


def test_quadratic_predict_validates_queries() -> None:
    model = Quadratic()
    model.fit(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        np.array([0.0, 1.0, 2.0]),
    )
    assert model.predict(np.array([0.5, 0.5])).value.shape == (1, 1)
    empty = model.predict(np.empty((0, 2)))
    assert empty.value.shape == (0, 1)
    assert empty.std is None
    for bad in (
        np.array([0.0, 1.0, 2.0]),
        np.zeros((2, 3)),
        np.array([[0.0, np.nan]]),
        np.zeros((2, 1, 2)),
    ):
        with pytest.raises(ValidationError):
            model.predict(bad)


def test_quadratic_check_fit_and_row_checks_describe_real_targets() -> None:
    model = Quadratic()
    assert model.check_fit(_data(_target("f[0]"), _target("g[0]"))) is True
    reason = model.check_fit(_data(_target("f[0]", (0, 1))))
    assert isinstance(reason, str) and reason
    rows = np.array([[0.0, 1.0], [2.0, 3.0]])
    assert model._check_training_rows(rows, 1) is True
    for bad in (np.empty((0, 2)), np.array([0.0, 1.0]), np.array([[np.inf, 0.0]])):
        refusal = model._check_training_rows(bad, 1)
        assert isinstance(refusal, str) and refusal


def test_quadratic_copy_deepcopy_pickle_and_spec_roundtrip_preserve_predictions() -> (
    None
):
    rng = np.random.default_rng(13)
    train_x = rng.uniform(-1.0, 1.0, size=(10, 2))
    train_y = np.sum(train_x**2, axis=1)
    test_x = rng.uniform(-1.0, 1.0, size=(3, 2))
    model = Quadratic()
    model.fit(train_x, train_y)
    expected = model.predict(test_x)
    for duplicate in (
        copy.copy(model),
        copy.deepcopy(model),
        pickle.loads(pickle.dumps(model)),
    ):
        actual = duplicate.predict(test_x)
        np.testing.assert_allclose(actual.value, expected.value)
        assert actual.std is None
    rebuilt = build(to_spec(model))
    assert isinstance(rebuilt, Quadratic)
    rebuilt.fit(train_x, train_y)
    np.testing.assert_allclose(rebuilt.predict(test_x).value, expected.value)
