"""Gaussian process / Kriging surrogate model without optional dependencies."""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np

from saealib.component.parameters import runtime_parameters
from saealib.exceptions import ValidationError
from saealib.registry import register
from saealib.surrogate._prediction import PredictedQuantity, SurrogatePrediction
from saealib.surrogate.base import (
    RegressionSurrogate,
    _fit_answer,
    _regression_targets_check,
)

_LENGTH_SCALE_ERROR = (
    "length_scale must be a positive finite real number or a non-empty "
    "one-dimensional sequence of positive finite real numbers"
)
_NUGGET_ERROR = "nugget must be a finite real number >= 0"
_JOINT_COVARIANCE_ERROR = "joint_covariance must be a bool"


def _validate_length_scale(value: Any) -> float | tuple[float, ...]:
    if isinstance(value, (bool, np.bool_)):
        raise ValidationError(_LENGTH_SCALE_ERROR)
    if isinstance(value, numbers.Real):
        number = float(value)
        if not np.isfinite(number) or number <= 0.0:
            raise ValidationError(_LENGTH_SCALE_ERROR)
        return number
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(_LENGTH_SCALE_ERROR) from error
    if array.ndim != 1 or array.size == 0:
        raise ValidationError(_LENGTH_SCALE_ERROR)
    items = array.reshape(-1)
    if any(
        isinstance(item, (bool, np.bool_)) or not isinstance(item, numbers.Real)
        for item in items
    ):
        raise ValidationError(_LENGTH_SCALE_ERROR)
    try:
        numbers_array = np.array(items, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(_LENGTH_SCALE_ERROR) from error
    if not np.all(np.isfinite(numbers_array)) or np.any(numbers_array <= 0.0):
        raise ValidationError(_LENGTH_SCALE_ERROR)
    return tuple(float(item) for item in numbers_array)


def _validate_nugget(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValidationError(_NUGGET_ERROR)
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise ValidationError(_NUGGET_ERROR)
    return number


def _validate_joint_covariance(value: Any) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValidationError(_JOINT_COVARIANCE_ERROR)
    return bool(value)


def _matern52(
    left: np.ndarray, right: np.ndarray, length_scales: np.ndarray
) -> np.ndarray:
    scaled_left = left[:, None, :] / length_scales
    scaled_right = right[None, :, :] / length_scales
    distance = np.sqrt(
        np.maximum(0.0, np.sum((scaled_left - scaled_right) ** 2, axis=-1))
    )
    scaled = np.sqrt(5.0) * distance
    return (1.0 + scaled + (5.0 / 3.0) * distance**2) * np.exp(-scaled)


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


@register("surrogate.Kriging")
@runtime_parameters("length_scale", "nugget")
class Kriging(RegressionSurrogate):
    """Gaussian process regression with a Matern 5/2 ARD kernel.

    The kernel is

    ``k(x, x') = (1 + sqrt(5) r + 5/3 r^2) exp(-sqrt(5) r)``

    with ``r = sqrt(sum_j ((x_j - x'_j) / length_scale_j)^2)``. The signal
    variance is 1, the prior mean is zero, and outputs are not normalized.
    ``length_scale`` and ``nugget`` are fixed hyperparameters, not optimized
    during ``fit``: a scalar is broadcast to every feature and a sequence gives
    one automatic relevance determination length scale per feature. ``nugget``
    is added to the training covariance diagonal.

    Each objective is fitted as an independent Gaussian process with the same
    kernel. ``predict`` returns posterior means and standard deviations of shape
    ``(n_test, n_obj)``. By default ``joint_covariance`` is ``False`` and the
    prediction's ``covariance`` is ``None``: the standard deviation is enough
    for the uncertainty-based acquisition functions and avoids carrying an
    unused test-by-test covariance matrix. With ``joint_covariance=True`` the
    posterior covariance across test points is returned with shape
    ``(n_test, n_test)`` for one objective and ``(n_test, n_test, n_obj)`` for
    several objectives, repeating the same covariance for each independent
    objective. A single manager fit that covers both objectives and constraints
    cannot return covariance, because the manager refuses a covariance that
    spans several prediction quantities; with ``joint_covariance=True`` use a
    separate manager for objectives and constraints, or limit the manager to
    objective targets such as ``targets=["f"]``.

    Attributes
    ----------
    length_scale : float or tuple of float
        Configured length scale (scalar or per-feature).
    nugget : float
        Configured observation noise added to the training covariance diagonal.
    joint_covariance : bool
        Whether ``predict`` returns the pairwise posterior covariance across
        test points. Defaults to ``False``.
    length_scales : numpy.ndarray or None
        Per-feature length scales of the most recent successful fit, shape
        ``(n_features,)``; ``None`` before fitting or after a failed fit.
    n_features_in_ : int or None
        Number of input features of the most recent successful fit.
    n_obj : int or None
        Number of objectives of the most recent successful fit.

    References
    ----------
    :cite:`sacks1989dace`: Sacks, J., Welch, W. J., Mitchell, T. J., & Wynn,
    H. P. (1989). Design and analysis of computer experiments. *Statistical
    Science*, 4(4), 409-423.

    :cite:`rasmussen2006gpml`: Rasmussen, C. E., & Williams, C. K. I. (2006).
    Gaussian processes for machine learning. MIT Press.
    """

    provides_uncertainty = True
    independent_outputs = True

    def __init__(
        self,
        length_scale: float | tuple[float, ...] = 1.0,
        nugget: float = 1e-10,
        *,
        joint_covariance: bool = False,
    ) -> None:
        self._length_scale = _validate_length_scale(length_scale)
        self._nugget = _validate_nugget(nugget)
        self._joint_covariance = _validate_joint_covariance(joint_covariance)
        self._invalidate_fit()

    def _invalidate_fit(self) -> None:
        self._train_x: np.ndarray | None = None
        self._length_scales: np.ndarray | None = None
        self._cholesky: np.ndarray | None = None
        self._coefficients: np.ndarray | None = None
        self._n_features_in: int | None = None
        self._n_obj: int | None = None

    @property
    def length_scale(self) -> float | tuple[float, ...]:
        """Return the configured length scale."""
        return self._length_scale

    @length_scale.setter
    def length_scale(self, value: float | tuple[float, ...]) -> None:
        self._length_scale = _validate_length_scale(value)
        self._invalidate_fit()

    @property
    def nugget(self) -> float:
        """Return the configured observation nugget."""
        return self._nugget

    @nugget.setter
    def nugget(self, value: float) -> None:
        self._nugget = _validate_nugget(value)
        self._invalidate_fit()

    @property
    def joint_covariance(self) -> bool:
        """Return whether predictions include the pairwise covariance."""
        return self._joint_covariance

    @property
    def length_scales(self) -> np.ndarray | None:
        """Return per-feature length scales of the last fit, or ``None``."""
        if self._length_scales is None:
            return None
        return self._length_scales.copy()

    @property
    def n_features_in_(self) -> int | None:
        """Return the number of input features of the last fit."""
        return self._n_features_in

    @property
    def n_obj(self) -> int | None:
        """Return the number of objectives of the last fit."""
        return self._n_obj

    def _resolved_length_scales(self, n_features: int) -> np.ndarray:
        value = self._length_scale
        if not isinstance(value, tuple):
            return np.full(n_features, float(value), dtype=float)
        if len(value) != n_features:
            raise ValidationError(
                f"length_scale has {len(value)} entries, but "
                f"train_x has {n_features} features"
            )
        return np.asarray(value, dtype=float)

    def check_fit(self, data: Any) -> bool | str | None:
        """Return whether the target columns are all real-valued."""
        return _fit_answer(self, _regression_targets_check(data))

    def _check_training_rows(
        self, train_x: np.ndarray, n_columns: int
    ) -> bool | str | None:
        """Return whether ``train_x`` has usable shape, values, and length scales."""
        del n_columns
        try:
            array = _validated_train_x(train_x)
            self._resolved_length_scales(array.shape[1])
        except ValidationError as error:
            return _fit_answer(self, str(error))
        return _fit_answer(self, True)

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        """Fit one Gaussian process per objective.

        Parameters
        ----------
        train_x : np.ndarray
            Training inputs, shape ``(n_samples, n_features)``.
        train_y : np.ndarray
            Training outputs, shape ``(n_samples, n_obj)`` or ``(n_samples,)``.

        Raises
        ------
        ValidationError
            If inputs are empty, non-finite, mismatched, or the kernel
            hyperparameters are invalid for the feature dimension.
        """
        try:
            x = np.array(_validated_train_x(train_x), dtype=np.float64, copy=True)
            y = _validated_train_y(train_y, x.shape[0])
            length_scales = self._resolved_length_scales(x.shape[1])
            if self._nugget == 0.0 and len(np.unique(x, axis=0)) != len(x):
                raise ValidationError(
                    "training inputs must not contain duplicate rows when nugget "
                    "is 0; increase nugget"
                )
            covariance = _matern52(x, x, length_scales)
            covariance = covariance + self._nugget * np.eye(len(x))
            try:
                cholesky = np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as error:
                raise ValidationError(
                    "training covariance matrix is not positive definite; "
                    "increase nugget"
                ) from error
            coefficients = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, y))
        except Exception:
            self._invalidate_fit()
            raise
        self._train_x = x
        self._length_scales = length_scales
        self._cholesky = cholesky
        self._coefficients = coefficients
        self._n_features_in = x.shape[1]
        self._n_obj = y.shape[1]

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        """Predict posterior mean, standard deviation, and covariance.

        Parameters
        ----------
        test_x : np.ndarray
            Query inputs, shape ``(n_test, n_features)`` or ``(n_features,)``.

        Returns
        -------
        SurrogatePrediction
            The ``"objective"`` quantity holds ``value`` and ``std`` of shape
            ``(n_test, n_obj)``. Its ``covariance`` is ``None`` unless
            ``joint_covariance=True``; then it has shape ``(n_test, n_test)``
            for one objective or ``(n_test, n_test, n_obj)`` otherwise.

        Raises
        ------
        RuntimeError
            If the model has not been fitted since construction or its last
            hyperparameter change.
        ValidationError
            If ``test_x`` has invalid shape, non-finite entries, or the wrong
            number of features.
        """
        if self._train_x is None or self._cholesky is None:
            raise RuntimeError(
                "surrogate.Kriging must be fitted before predict() can be called, "
                "or re-fitted after changing length_scale or nugget."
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
        assert self._length_scales is not None
        assert self._coefficients is not None
        assert self._n_obj is not None
        if test.shape[0] == 0:
            value = np.empty((0, self._n_obj), dtype=float)
            std = np.empty((0, self._n_obj), dtype=float)
            covariance = None
            if self._joint_covariance:
                covariance = (
                    np.empty((0, 0), dtype=float)
                    if self._n_obj == 1
                    else np.empty((0, 0, self._n_obj), dtype=float)
                )
            quantity = PredictedQuantity(value=value, std=std, covariance=covariance)
            return SurrogatePrediction(quantities={"objective": quantity}, x=test)
        cross = _matern52(test, self._train_x, self._length_scales)
        value = cross @ self._coefficients
        solved = np.linalg.solve(self._cholesky, cross.T)
        output_covariance: np.ndarray | None = None
        if self._joint_covariance:
            test_covariance = _matern52(test, test, self._length_scales)
            covariance = test_covariance - solved.T @ solved
            covariance = 0.5 * (covariance + covariance.T)
            std_single = np.sqrt(np.maximum(0.0, np.diag(covariance)))
            output_covariance = (
                covariance
                if self._n_obj == 1
                else np.repeat(covariance[:, :, None], self._n_obj, axis=2)
            )
        else:
            variance = 1.0 - np.sum(solved * solved, axis=0)
            std_single = np.sqrt(np.maximum(0.0, variance))
        std = np.repeat(std_single[:, None], self._n_obj, axis=1)
        quantity = PredictedQuantity(value=value, std=std, covariance=output_covariance)
        return SurrogatePrediction(quantities={"objective": quantity}, x=test)
