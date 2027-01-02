"""Gaussian process / Kriging surrogate model without optional dependencies."""

from __future__ import annotations

import numbers
import warnings
from typing import Any, ClassVar

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from saealib.component.parameters import runtime_parameters
from saealib.exceptions import ValidationError
from saealib.registry import register
from saealib.surrogate._prediction import PredictedQuantity, SurrogatePrediction
from saealib.surrogate._validation import _validated_train_x, _validated_train_y
from saealib.surrogate.base import (
    RegressionSurrogate,
    _fit_answer,
    _regression_targets_check,
)
from saealib.transform import StandardScaling

_LENGTH_SCALE_ERROR = (
    "length_scale must be None, a positive finite real number, or a non-empty "
    "one-dimensional sequence of positive finite real numbers"
)
_NUGGET_ERROR = "nugget must be a finite real number >= 0"
_JOINT_COVARIANCE_ERROR = "joint_covariance must be a bool"
_JOINT_MULTI_OBJECTIVE_ERROR = (
    "surrogate.Kriging with joint_covariance=True supports a single objective, "
    "but the problem has {n_obj} objectives; per-objective covariances cannot be "
    "combined across objectives. Set joint_covariance=False to fit multiple "
    "objectives."
)
_JOINT_MULTI_COLUMN_ERROR = (
    "surrogate.Kriging with joint_covariance=True supports a single target "
    "column, but {n_columns} target columns were requested; fit the objective "
    "and each constraint with separate managers, or set joint_covariance=False."
)
_LENGTH_SCALE_BOUNDS = (1e-2, 1e2)
_LOG_LENGTH_SCALE_BOUNDS = (
    float(np.log(_LENGTH_SCALE_BOUNDS[0])),
    float(np.log(_LENGTH_SCALE_BOUNDS[1])),
)
_MAX_KERNEL_DISTANCE = 1e3


def _validate_length_scale(value: Any) -> float | tuple[float, ...] | None:
    if value is None:
        return None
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
    """Return the unit-variance Matern 5/2 ARD correlation matrix.

    The scaled distance is evaluated with overflow protection so a very small
    positive length scale behaves like the zero-correlation limit instead of
    producing NaN.
    """
    difference = left[:, None, :] - right[None, :, :]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scaled = difference / length_scales
    finite = np.all(np.isfinite(scaled), axis=-1)
    safe = np.where(np.isfinite(scaled), scaled, 0.0)
    magnitude = np.max(np.abs(safe), axis=-1)
    nonzero = magnitude > 0.0
    safe_magnitude = np.where(nonzero, magnitude, 1.0)
    normalized = safe / safe_magnitude[..., None]
    norm_squared = np.sum(normalized * normalized, axis=-1)
    distance = np.where(nonzero, safe_magnitude * np.sqrt(norm_squared), 0.0)
    usable = finite & (magnitude < 1e150) & (distance <= _MAX_KERNEL_DISTANCE)
    distance = np.where(usable, distance, 0.0)
    scaled_distance = np.sqrt(5.0) * distance
    kernel = (1.0 + scaled_distance + (5.0 / 3.0) * distance**2) * np.exp(
        -scaled_distance
    )
    return np.where(usable, kernel, 0.0)


@register("surrogate.Kriging")
@runtime_parameters("length_scale", "nugget")
class Kriging(RegressionSurrogate):
    """Gaussian process regression with a Matern 5/2 ARD kernel.

    The kernel is

    ``k(x, x') = (1 + sqrt(5) r + 5/3 r^2) exp(-sqrt(5) r)``

    with ``r = sqrt(sum_j ((x_j - x'_j) / length_scale_j)^2)``. The prior mean
    is zero. With the default ``length_scale=None``, one length scale per
    feature is learned by maximizing the Gaussian process log marginal
    likelihood at every ``fit`` in log-length-scale space with deterministic
    multi-start L-BFGS-B with bounds ``[1e-2, 1e2]`` multiplied by each
    feature's training range (using 1 for a constant feature). The profile
    signal variance of each objective is
    ``(y^T A^{-1} y) / n`` for the normalized correlation matrix
    ``A = R + nugget * I``, so the learned covariance is
    ``sigma_f^2 * (R + nugget * I)``. If the optimizer fails, or every target
    is constant, the model keeps finite positive length scales and emits one
    ``RuntimeWarning``; set ``length_scale`` explicitly to avoid optimization.

    A scalar or sequence ``length_scale`` fixes the hyperparameters instead:
    a scalar is broadcast to every feature, a sequence gives one automatic
    relevance determination length scale per feature, and the signal variance
    is one (the covariance is ``R + nugget * I``). ``nugget`` is added to the
    normalized correlation diagonal in both cases.

    ``Kriging`` defaults to ``default_transform={"f": StandardScaling()}``,
    matching ``SklearnGPR``. A manager therefore fits the objective in
    standardized units and rescales predictions and standard deviations back
    to the problem units. ``length_scale`` counts in the units the surrogate
    sees: through a manager, input variables are scaled to ``[0, 1]`` by
    their bounds, while a direct ``fit(x, y)`` call uses the raw units of
    ``x``. A covariance for several objectives cannot be rescaled, so
    ``joint_covariance=True`` is accepted for single-objective regression
    only and is refused for a multi-objective problem before preparation and
    for a multi-column fit. Single-objective ``joint_covariance=True`` returns
    the pairwise posterior covariance in the original objective unit through
    ``StandardScaling`` inverse rescaling.

    Each objective is fitted as an independent Gaussian process with the same
    kernel and, for learned fits, one shared per-feature length-scale vector
    with a per-objective profile signal variance. ``predict`` returns posterior
    means and standard deviations of shape ``(n_test, n_obj)``. By default
    ``joint_covariance`` is ``False`` and the prediction's ``covariance`` is
    ``None``. ``BatchExpectedImprovement`` needs candidate correlations, so it
    requires a single-objective ``Kriging(joint_covariance=True)``; its
    candidate-joint scores otherwise treat candidates as independent. With
    ``joint_covariance=True`` the covariance across test points has shape
    ``(n_test, n_test)``. A single manager fit that covers both objectives and
    constraints cannot return covariance, because the manager refuses a
    covariance that spans several prediction quantities; with
    ``joint_covariance=True`` use a separate manager for objectives and
    constraints, or limit the manager to objective targets such as
    ``targets=["f"]``.

    Attributes
    ----------
    length_scale : float, tuple of float, or None
        Configured length scale (scalar or per-feature), or ``None`` when the
        length scales are learned at each fit.
    nugget : float
        Configured observation noise added to the normalized correlation
        diagonal.
    joint_covariance : bool
        Whether ``predict`` returns the pairwise posterior covariance across
        test points. Defaults to ``False``.
    length_scales : numpy.ndarray or None
        Defensive copy of the active per-feature length scales of the most
        recent successful fit, shape ``(n_features,)``; ``None`` before fitting
        or after a failed fit.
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
    default_transform: ClassVar = {"f": StandardScaling()}

    def __init__(
        self,
        length_scale: float | tuple[float, ...] | None = None,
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
        self._signal_variances: np.ndarray | None = None
        self._n_features_in: int | None = None
        self._n_obj: int | None = None

    @property
    def length_scale(self) -> float | tuple[float, ...] | None:
        """Return the configured length scale, or ``None`` when learned."""
        return self._length_scale

    @length_scale.setter
    def length_scale(self, value: float | tuple[float, ...] | None) -> None:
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
        """Return a copy of the per-feature length scales of the last fit."""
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
        if value is None:
            raise ValidationError("length_scale is learned at fit time")
        if not isinstance(value, tuple):
            return np.full(n_features, float(value), dtype=float)
        if len(value) != n_features:
            raise ValidationError(
                f"length_scale has {len(value)} entries, but "
                f"train_x has {n_features} features"
            )
        return np.asarray(value, dtype=float)

    def check_problem(
        self, problem: Any, population_size: int | None
    ) -> tuple[Any, ...]:
        """Refuse a problem the configured Kriging model cannot fit."""
        del population_size
        n_obj = int(getattr(problem, "n_obj"))
        if self._joint_covariance and n_obj > 1:
            raise ValidationError(_JOINT_MULTI_OBJECTIVE_ERROR.format(n_obj=n_obj))
        value = self._length_scale
        if isinstance(value, tuple):
            dimension = int(getattr(problem, "dim"))
            if len(value) != dimension:
                warnings.warn(
                    f"surrogate.Kriging length_scale has {len(value)} entries, "
                    f"but the problem has {dimension} variables; the encoded "
                    "feature width is checked when fitting. Provide one length "
                    "scale per encoded feature or a scalar.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return ()

    def check_fit(self, data: Any) -> bool | str | None:
        """Return whether the target columns match the configured model."""
        targets = _regression_targets_check(data)
        if targets is not True:
            return _fit_answer(self, targets)
        if self._joint_covariance and len(data.targets) > 1:
            return _fit_answer(
                self, _JOINT_MULTI_COLUMN_ERROR.format(n_columns=len(data.targets))
            )
        if isinstance(self._length_scale, tuple):
            width = getattr(data, "n_features", None)
            if width is not None and len(self._length_scale) != int(width):
                return _fit_answer(
                    self,
                    f"surrogate.Kriging length_scale has "
                    f"{len(self._length_scale)} entries, but the encoded feature "
                    f"width is {width}; provide one length scale per encoded "
                    "feature or a scalar",
                )
        return _fit_answer(self, True)

    def _check_training_rows(
        self, train_x: np.ndarray, n_columns: int
    ) -> bool | str | None:
        """Return whether ``train_x`` has usable shape, values, and length scales."""
        del n_columns
        try:
            array = _validated_train_x(train_x)
            if self._length_scale is not None:
                self._resolved_length_scales(array.shape[1])
        except ValidationError as error:
            return _fit_answer(self, str(error))
        return _fit_answer(self, True)

    def _learn_length_scales(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return length scales learned by profile maximum likelihood."""
        n_samples, n_features = x.shape
        varying = np.ptp(y, axis=0) > 0.0
        col_range = np.ptp(x, axis=0)
        col_range = np.where(col_range > 0.0, col_range, 1.0)
        if not np.any(varying):
            warnings.warn(
                "surrogate.Kriging length_scale optimization has no interior "
                "optimum for constant training targets; keeping finite positive "
                "length scales at the upper bound. Set length_scale explicitly "
                "to silence this warning.",
                RuntimeWarning,
                stacklevel=2,
            )
            return np.full(n_features, _LENGTH_SCALE_BOUNDS[1], dtype=float) * col_range
        targets = y[:, varying]
        n_objectives = targets.shape[1]
        difference = x[:, None, :] - x[None, :, :]
        squared = difference * difference
        sqdiff = np.moveaxis(squared, 2, 0).reshape(n_features, -1)
        sqdiff = sqdiff / np.square(col_range)[:, None]
        diag = np.diag_indices(n_samples)
        identity = np.eye(n_samples, dtype=float)
        sqrt_five = np.sqrt(5.0)
        max_r2 = (_MAX_KERNEL_DISTANCE**2) / 5.0

        def objective_and_gradient(
            log_scales: np.ndarray,
        ) -> tuple[float, np.ndarray]:
            clipped = np.clip(log_scales, *_LOG_LENGTH_SCALE_BOUNDS)
            inv_length_squared = np.exp(-2.0 * clipped)
            with np.errstate(over="ignore", invalid="ignore"):
                r2 = (inv_length_squared @ sqdiff).reshape(n_samples, n_samples)
            usable = np.isfinite(r2) & (r2 <= max_r2)
            safe_r2 = np.where(usable, r2, 0.0)
            distance = np.sqrt(safe_r2)
            scaled = sqrt_five * distance
            exponential = np.exp(-scaled)
            correlation = np.where(
                usable, (1.0 + scaled + (5.0 / 3.0) * safe_r2) * exponential, 0.0
            )
            correlation[diag] += self._nugget
            try:
                factor = cho_factor(
                    correlation, lower=True, check_finite=False, overwrite_a=False
                )
            except (np.linalg.LinAlgError, ValueError):
                return 1e100, np.zeros(n_features, dtype=float)
            try:
                alpha = cho_solve(factor, targets, check_finite=False)
                inverse = cho_solve(factor, identity, check_finite=False)
            except (np.linalg.LinAlgError, ValueError):
                return 1e100, np.zeros(n_features, dtype=float)
            q = np.sum(targets * alpha, axis=0)
            diagonal = np.diag(factor[0])
            if (
                not np.all(np.isfinite(q))
                or np.any(q <= 0.0)
                or np.any(diagonal <= 0.0)
                or not np.all(np.isfinite(diagonal))
            ):
                return 1e100, np.zeros(n_features, dtype=float)
            logdet = 2.0 * float(np.sum(np.log(diagonal)))
            value = 0.5 * (
                n_samples * float(np.sum(np.log(q / n_samples))) + n_objectives * logdet
            )
            factor_matrix = np.where(
                usable, (5.0 / 3.0) * (1.0 + scaled) * exponential, 0.0
            )
            weights = 1.0 / q
            outer = (alpha * weights[None, :]) @ alpha.T
            combined = (
                0.5 * factor_matrix * (n_objectives * inverse - n_samples * outer)
            )
            gradient = inv_length_squared * (sqdiff @ combined.reshape(-1))
            return float(value), gradient

        bounds = [_LOG_LENGTH_SCALE_BOUNDS] * n_features
        starts = (
            np.full(n_features, np.log(0.1)),
            np.full(n_features, np.log(1.0)),
            np.full(n_features, np.log(10.0)),
        )
        best_value = np.inf
        best_scales: np.ndarray | None = None
        any_success = False
        for start in starts:
            try:
                result = minimize(
                    objective_and_gradient,
                    start,
                    jac=True,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 60, "ftol": 1e-9, "gtol": 1e-6},
                )
            except Exception:
                continue
            candidate = np.asarray(result.x, dtype=float).reshape(-1)
            value = float(result.fun)
            usable = (
                np.all(np.isfinite(candidate)) and np.isfinite(value) and value < 1e50
            )
            if usable and value < best_value:
                best_value = value
                best_scales = np.clip(candidate, *_LOG_LENGTH_SCALE_BOUNDS)
            status = getattr(result, "status", None)
            if bool(result.success) or (usable and status == 2):
                any_success = True
        if best_scales is None or not any_success:
            warnings.warn(
                "surrogate.Kriging could not finish the length_scale "
                "optimization; using finite positive fallback length scales. "
                "Set length_scale explicitly to choose fixed hyperparameters.",
                RuntimeWarning,
                stacklevel=2,
            )
            source = (
                np.full(n_features, np.log(1.0)) if best_scales is None else best_scales
            )
        else:
            source = best_scales
        scales = np.exp(np.clip(source, *_LOG_LENGTH_SCALE_BOUNDS))
        scales = np.clip(scales, *_LENGTH_SCALE_BOUNDS)
        return scales * col_range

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
            If inputs are empty, non-finite, mismatched, ``joint_covariance``
            is true for several output columns, or the kernel hyperparameters
            are invalid for the feature dimension.
        """
        try:
            x = np.array(_validated_train_x(train_x), dtype=np.float64, copy=True)
            y = _validated_train_y(train_y, x.shape[0])
            if self._joint_covariance and y.shape[1] > 1:
                raise ValidationError(
                    _JOINT_MULTI_COLUMN_ERROR.format(n_columns=y.shape[1])
                )
            if self._nugget == 0.0 and len(np.unique(x, axis=0)) != len(x):
                raise ValidationError(
                    "training inputs must not contain duplicate rows when nugget "
                    "is 0; increase nugget"
                )
            if self._length_scale is None:
                length_scales = self._learn_length_scales(x, y)
            else:
                length_scales = self._resolved_length_scales(x.shape[1])
            covariance = _matern52(x, x, length_scales)
            covariance = covariance + self._nugget * np.eye(len(x))
            try:
                cholesky = np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as error:
                raise ValidationError(
                    "training covariance matrix is not positive definite; "
                    "increase nugget"
                ) from error
            coefficients = solve_triangular(
                cholesky.T,
                solve_triangular(cholesky, y, lower=True, check_finite=False),
                lower=False,
                check_finite=False,
            )
            if self._length_scale is None:
                quadratic = np.sum(y * coefficients, axis=0)
                signal_variances = np.maximum(quadratic / x.shape[0], 0.0)
            else:
                signal_variances = np.ones(y.shape[1], dtype=float)
        except Exception:
            self._invalidate_fit()
            raise
        self._train_x = x
        self._length_scales = length_scales
        self._cholesky = cholesky
        self._coefficients = coefficients
        self._signal_variances = signal_variances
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
            for the single objective the model accepts.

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
        assert self._signal_variances is not None
        assert self._n_obj is not None
        if test.shape[0] == 0:
            value = np.empty((0, self._n_obj), dtype=float)
            std = np.empty((0, self._n_obj), dtype=float)
            covariance = (
                np.empty((0, 0), dtype=float) if self._joint_covariance else None
            )
            quantity = PredictedQuantity(value=value, std=std, covariance=covariance)
            return SurrogatePrediction(quantities={"objective": quantity}, x=test)
        cross = _matern52(test, self._train_x, self._length_scales)
        value = cross @ self._coefficients
        solved = solve_triangular(
            self._cholesky, cross.T, lower=True, check_finite=False
        )
        if self._joint_covariance:
            test_covariance = _matern52(test, test, self._length_scales)
            covariance = test_covariance - solved.T @ solved
            covariance = 0.5 * (covariance + covariance.T)
            covariance = covariance * self._signal_variances[0]
            std_single = np.sqrt(np.maximum(0.0, np.diag(covariance)))
            output_covariance: np.ndarray | None = covariance
            std = np.repeat(std_single[:, None], self._n_obj, axis=1)
        else:
            variance = 1.0 - np.sum(solved * solved, axis=0)
            std = np.sqrt(
                np.maximum(0.0, variance)[:, None] * self._signal_variances[None, :]
            )
            output_covariance = None
        quantity = PredictedQuantity(value=value, std=std, covariance=output_covariance)
        return SurrogatePrediction(quantities={"objective": quantity}, x=test)
