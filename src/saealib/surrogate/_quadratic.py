"""Quadratic response-surface surrogate model without optional dependencies."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib.exceptions import ValidationError
from saealib.registry import register
from saealib.surrogate._prediction import SurrogatePrediction
from saealib.surrogate.base import (
    RegressionSurrogate,
    _fit_answer,
    _regression_targets_check,
)


def _validated_train_x(train_x: Any) -> np.ndarray:
    try:
        array = np.asarray(train_x, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(
            "train_x must be convertible to a finite 2-D array"
        ) from error
    if array.ndim != 2:
        raise ValidationError("train_x must be a 2-D array")
    if array.shape[0] == 0:
        raise ValidationError("train_x must contain at least one sample")
    if array.shape[1] == 0:
        raise ValidationError("train_x must have at least one feature")
    if not np.all(np.isfinite(array)):
        raise ValidationError("train_x must contain only finite values")
    return array


def _validated_train_y(train_y: Any, n_samples: int) -> np.ndarray:
    try:
        array = np.asarray(train_y, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(
            "train_y must be convertible to a finite 1-D or 2-D array"
        ) from error
    if array.ndim not in (1, 2):
        raise ValidationError("train_y must be a 1-D or 2-D array")
    if not np.all(np.isfinite(array)):
        raise ValidationError("train_y must contain only finite values")
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.shape[1] == 0:
        raise ValidationError("train_y must have at least one objective")
    if array.shape[0] != n_samples:
        raise ValidationError(
            "train_x and train_y must contain the same number of samples"
        )
    return array


def _quadratic_basis(points: np.ndarray) -> np.ndarray:
    n_samples, n_features = points.shape
    columns = [np.ones((n_samples, 1), dtype=float), points]
    for first in range(n_features):
        for second in range(first, n_features):
            columns.append(
                points[:, first : first + 1] * points[:, second : second + 1]
            )
    return np.hstack(columns)


@register("surrogate.Quadratic")
class Quadratic(RegressionSurrogate):
    """Second-order polynomial response surface fitted by least squares.

    The basis is the constant, every linear term, every squared term, and every
    pairwise cross term, for ``1 + d + d(d + 1) / 2`` coefficients in ``d``
    features. Terms are ordered as ``[1, x_0, ..., x_{d-1}, x_0^2,
    x_0 x_1, ..., x_{d-1}^2]`` with the quadratic pair iterating first index
    then second index.

    The coefficients solve the ordinary least-squares problem through
    ``numpy.linalg.lstsq``. Underdetermined or rank-deficient training sets
    therefore return the minimum-norm least-squares solution instead of
    failing, and predictions remain finite. The model provides no predictive
    uncertainty.
    """

    provides_uncertainty = False

    def __init__(self) -> None:
        self._coefficients: np.ndarray | None = None
        self._n_features_in: int | None = None
        self._n_obj: int | None = None

    def check_fit(self, data: Any) -> bool | str | None:
        """Return whether the target columns are all real-valued."""
        return _fit_answer(self, _regression_targets_check(data))

    def _check_training_rows(
        self, train_x: np.ndarray, n_columns: int
    ) -> bool | str | None:
        """Return whether ``train_x`` has a non-empty finite 2-D shape."""
        del n_columns
        try:
            _validated_train_x(train_x)
        except ValidationError as error:
            return _fit_answer(self, str(error))
        return _fit_answer(self, True)

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        """Fit the polynomial coefficients by least squares.

        Parameters
        ----------
        train_x : np.ndarray
            Training inputs, shape ``(n_samples, n_features)``.
        train_y : np.ndarray
            Training outputs, shape ``(n_samples, n_obj)`` or ``(n_samples,)``.

        Raises
        ------
        ValidationError
            If inputs are empty, non-finite, or have mismatched rows.
        """
        try:
            x = _validated_train_x(train_x)
            y = _validated_train_y(train_y, x.shape[0])
            coefficients, *_ = np.linalg.lstsq(_quadratic_basis(x), y, rcond=None)
        except Exception:
            self._coefficients = None
            self._n_features_in = None
            self._n_obj = None
            raise
        self._coefficients = coefficients
        self._n_features_in = x.shape[1]
        self._n_obj = y.shape[1]

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        """Predict objective values with the fitted polynomial surface.

        Parameters
        ----------
        test_x : np.ndarray
            Query inputs, shape ``(n_test, n_features)`` or ``(n_features,)``.

        Returns
        -------
        SurrogatePrediction
            The ``"objective"`` quantity holds ``value`` of shape
            ``(n_test, n_obj)`` and ``std`` of ``None``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        ValidationError
            If ``test_x`` has invalid shape, non-finite entries, or the wrong
            number of features.
        """
        if self._coefficients is None or self._n_features_in is None:
            raise RuntimeError(
                "surrogate.Quadratic must be fitted before predict() can be called."
            )
        try:
            test = np.asarray(test_x, dtype=float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValidationError(
                "test_x must be convertible to a finite 1-D or 2-D array"
            ) from error
        if test.ndim not in (1, 2):
            raise ValidationError("test_x must be a 1-D or 2-D array")
        if test.ndim == 1:
            test = test.reshape(1, -1)
        if not np.all(np.isfinite(test)):
            raise ValidationError("test_x must contain only finite values")
        if test.shape[1] != self._n_features_in:
            raise ValidationError(
                f"test_x must have {self._n_features_in} features, got {test.shape[1]}"
            )
        value = _quadratic_basis(test) @ self._coefficients
        return SurrogatePrediction.objective(value=value, std=None, x=test)
