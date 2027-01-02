"""Evolution-strategy components: recombination, step-size control, covariance.

The components in this module are assembled by :class:`saealib.algorithm.ES`.
A recombination component combines one family of parent rows into one child
row. A step-size component proposes one or more positive step sizes per child
from the recombined parental steps and learns from the selected generation.
A covariance component supplies the square-root and inverse square-root
transform of the sampling distribution and learns from selected normalized
steps.
"""

from __future__ import annotations

import math
import types
from abc import abstractmethod
from functools import wraps
from typing import Any, ClassVar

import numpy as np

from saealib._argument_checks import _positive_int
from saealib._component_names import _component_name
from saealib._rng import _operator_rng
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.registry import register


def _positive_finite(name: str, value: Any) -> float:
    """Return a positive finite real number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(f"{name} must be a positive finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValidationError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _nonnegative_finite(name: str, value: Any) -> float:
    """Return a non-negative finite real number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(f"{name} must be a finite number >= 0, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValidationError(f"{name} must be a finite number >= 0, got {value!r}")
    return number


def _parent_matrix(parents: Any, *, owner: str) -> np.ndarray:
    """Return a validated two-dimensional parent matrix."""
    array = np.asarray(parents, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValidationError(
            f"{owner}.combine() needs a non-empty two-dimensional parent array, "
            f"got shape {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValidationError(
            f"{owner}.combine() needs finite parent values, got non-finite entries"
        )
    return array


def _checked_weight_array(weights: Any) -> np.ndarray:
    """Return validated non-negative weights without summing raw values."""
    if isinstance(weights, np.ndarray):
        raw_input: Any = weights
        if weights.dtype == np.bool_ or (
            weights.dtype == object
            and any(isinstance(item, (bool, np.bool_)) for item in weights.ravel())
        ):
            raise ValidationError("recombination weights must be numbers, not bools")
    else:
        try:
            items = list(weights)
        except TypeError:
            raw_input = weights
        else:
            if any(isinstance(item, (bool, np.bool_)) for item in items):
                raise ValidationError(
                    "recombination weights must be numbers, not bools"
                )
            raw_input = items
    try:
        raw = np.asarray(raw_input)
    except (TypeError, ValueError) as error:
        raise ValidationError("recombination weights must be numeric") from error
    if raw.ndim != 1 or len(raw) == 0:
        raise ValidationError(
            "recombination weights must be a non-empty one-dimensional sequence"
        )
    if raw.dtype == np.bool_ or any(
        isinstance(item, (bool, np.bool_)) for item in raw.ravel()
    ):
        raise ValidationError("recombination weights must be numbers, not bools")
    try:
        array = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValidationError("recombination weights must be numeric") from error
    if not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValidationError("recombination weights must be finite and non-negative")
    maximum = float(np.max(array))
    if not math.isfinite(maximum) or maximum <= 0.0:
        raise ValidationError("recombination weights must have a positive sum")
    scaled = array / maximum
    total = float(np.sum(scaled))
    if not math.isfinite(total) or total <= 0.0:
        raise ValidationError("recombination weights must have a positive finite sum")
    return array


def _normalized_weights(weights: Any) -> np.ndarray:
    """Return validated weights normalized without overflowing their sum."""
    array = _checked_weight_array(weights)
    maximum = float(np.max(array))
    scaled = array / maximum
    return scaled / float(np.sum(scaled))


class Recombination(Component):
    """Base class for recombination of a parent family into one child.

    A recombination component combines one parent family of shape ``(rho, dim)``
    into a single vector of shape ``(dim,)``. The algorithm applies it to object
    vectors and, for self-adaptation, to the per-individual step sizes.

    Notes
    -----
    A custom subclass used with :class:`~saealib.algorithm.es.CSAStepSize` or
    a covariance component must keep :meth:`weights_for` consistent with
    :meth:`combine`. The algorithm derives ``mu_eff`` and covariance rank-mu
    weights from :meth:`weights_for`, while offspring sampling uses
    :meth:`combine`; mismatched weights break cumulative step-size and
    covariance adaptation. The base :meth:`weights_for` returns uniform
    weights, matching uniform recombination.
    """

    @abstractmethod
    def combine(
        self,
        parents: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Combine one family of parent rows into one child row.

        Parameters
        ----------
        parents : np.ndarray
            Parent family of shape ``(rho, dim)``.
        rng : numpy.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the component.

        Returns
        -------
        np.ndarray
            Recombined row of shape ``(dim,)``.
        """
        pass

    def weights_for(self, count: int) -> np.ndarray:
        """Return normalized recombination weights for ``count`` parents.

        Parameters
        ----------
        count : int
            Number of parents in one family.

        Returns
        -------
        np.ndarray
            Non-negative weights of length ``count`` that sum to one.

        Notes
        -----
        Custom recombination subclasses used with cumulative step-size
        adaptation or a covariance component must override this method so that
        the returned weights match the mixture performed by :meth:`combine`.
        """
        _positive_int("count", count)
        return np.full(count, 1.0 / count, dtype=float)


register_role(
    Recombination,
    Role(
        name="recombination",
        methods=(
            RoleMethod(
                name="combine",
                parameters=(
                    ParameterSpec("parents"),
                    ParameterSpec("rng", default=None),
                ),
                returns="one recombined row",
            ),
        ),
    ),
)


@register("algorithm.es.IntermediateRecombination")
class IntermediateRecombination(Recombination):
    """Intermediate recombination: the centroid of the parent family.

    Every parent in the family has equal weight, so the child coordinates are
    the arithmetic mean of the parent coordinates.
    """

    def __init__(self) -> None:
        """Initialize intermediate recombination."""
        pass

    def combine(
        self,
        parents: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return the centroid of the parent family.

        Parameters
        ----------
        parents : np.ndarray
            Parent family of shape ``(rho, dim)``.
        rng : numpy.random.Generator or None, optional
            Random number generator, unused by intermediate recombination.

        Returns
        -------
        np.ndarray
            Centroid of shape ``(dim,)``.
        """
        del rng
        return np.mean(_parent_matrix(parents, owner=_component_name(self)), axis=0)


@register("algorithm.es.WeightedRecombination")
class WeightedRecombination(Recombination):
    """Weighted recombination with normalized rank or explicit weights.

    Parameters
    ----------
    weights : array-like or None, optional
        Non-negative weights applied to the parent rows in family order. They
        are normalized to sum to one when used. ``None`` uses the default
        weights ``log(count + 0.5) - log(i)`` for parent rank ``i = 1..count``.

    Notes
    -----
    Weights must be finite, non-negative numbers; booleans, non-finite values,
    and all-zero totals are refused. Normalization divides by the maximum weight
    before summing so very large finite weights do not overflow. When
    ``weights`` is given, its length must match the recombination mixing number
    ``rho`` of the evolution strategy that uses this component. The default
    rank weights use the parent family size ``count``; :class:`CMAES` supplies
    its own ``lambda``-based CMA-ES rank weights by default.
    """

    def __init__(self, weights: Any = None) -> None:
        """Initialize weighted recombination.

        Parameters
        ----------
        weights : array-like or None, optional
            Explicit non-negative weights, or ``None`` for rank weights.
        """
        if weights is None:
            self.weights = None
        else:
            self.weights = _checked_weight_array(weights).copy()

    def weights_for(self, count: int) -> np.ndarray:
        """Return normalized weights for a family of ``count`` parents.

        Parameters
        ----------
        count : int
            Number of parents in one family.

        Returns
        -------
        np.ndarray
            Normalized weights of length ``count``.
        """
        parent_count = _positive_int("count", count)
        if self.weights is None:
            raw = np.log(parent_count + 0.5) - np.log(
                np.arange(1, parent_count + 1, dtype=float)
            )
        else:
            if len(self.weights) != parent_count:
                raise ValidationError(
                    f"algorithm.es.WeightedRecombination has {len(self.weights)} "
                    f"weight(s), but the parent family has {parent_count} row(s)"
                )
            raw = np.asarray(self.weights, dtype=float)
        return _normalized_weights(raw)

    def combine(
        self,
        parents: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return the weighted average of the parent family.

        Parameters
        ----------
        parents : np.ndarray
            Parent family of shape ``(rho, dim)``.
        rng : numpy.random.Generator or None, optional
            Random number generator, unused by weighted recombination.

        Returns
        -------
        np.ndarray
            Weighted average of shape ``(dim,)``.
        """
        del rng
        array = _parent_matrix(parents, owner=_component_name(self))
        return self.weights_for(len(array)) @ array


@register("algorithm.es.DominantRecombination")
class DominantRecombination(Recombination):
    """Dominant (discrete) recombination: one random parent per coordinate."""

    def __init__(self) -> None:
        """Initialize dominant recombination."""
        pass

    def combine(
        self,
        parents: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return coordinates copied from uniformly chosen parents.

        Parameters
        ----------
        parents : np.ndarray
            Parent family of shape ``(rho, dim)``.
        rng : numpy.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the component.

        Returns
        -------
        np.ndarray
            Recombined row of shape ``(dim,)``.
        """
        array = _parent_matrix(parents, owner=_component_name(self))
        parent_count, dim = array.shape
        if parent_count == 1:
            return array[0].copy()
        generator = _operator_rng(self, rng)
        choices = generator.integers(0, parent_count, size=dim)
        return array[choices, np.arange(dim, dtype=np.intp)]


def _started_step_size_start(method: Any) -> Any:
    @wraps(method)
    def start(self: Any, dim: int, mu_eff: float, initial_step: float) -> Any:
        result = method(self, dim, mu_eff, initial_step)
        object.__setattr__(self, "_es_started", True)
        return result

    return start


def _started_covariance_start(method: Any) -> Any:
    @wraps(method)
    def start(self: Any, dim: int, mu_eff: float) -> Any:
        result = method(self, dim, mu_eff)
        object.__setattr__(self, "_es_started", True)
        return result

    return start


class StepSize(Component):
    """Base class for ES step-size proposal and adaptation.

    `start` initializes the component for one run and dimension. `propose`
    returns one positive step size per coordinate for each offspring, where
    coordinate step sizes are multiplied by standard normal samples to produce
    object-coordinate mutations. `learn` updates adaptation state after
    selection. Global components return the same step size for every row;
    per-individual components return each row's own step sizes.
    """

    uses_parent_steps: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        declared = cls.__dict__.get("start")
        if type(declared) is types.FunctionType:
            cls.start = _started_step_size_start(declared)

    @property
    def is_started(self) -> bool:
        """Return whether the component holds initialized adaptation state.

        Returns
        -------
        bool
            ``True`` once the component has been started.
        """
        return bool(getattr(self, "_es_started", False))

    @abstractmethod
    def start(self, dim: int, mu_eff: float, initial_step: float) -> None:
        """Initialize adaptation state for one problem dimension.

        Parameters
        ----------
        dim : int
            Number of decision variables.
        mu_eff : float
            Effective number of recombined parents for the run.
        initial_step : float
            Initial positive step size.
        """
        pass

    @abstractmethod
    def propose(
        self,
        parent_steps: np.ndarray,
        n_offspring: int,
        dim: int,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return step sizes for ``n_offspring`` new offspring.

        Parameters
        ----------
        parent_steps : np.ndarray
            Recombined parental step sizes, either one scalar column per child
            or one row of ``dim`` coordinate step sizes per child, depending on
            the component.
        n_offspring : int
            Number of offspring to propose.
        dim : int
            Number of decision variables.
        rng : numpy.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the component.

        Returns
        -------
        np.ndarray
            Positive step sizes of shape ``(n_offspring, dim)``.
        """
        pass

    @abstractmethod
    def learn(
        self,
        step: np.ndarray | None = None,
        success: float | None = None,
        mu_eff: float | None = None,
    ) -> None:
        """Update adaptation state from one selected generation.

        Parameters
        ----------
        step : np.ndarray or None, optional
            Selected normalized step mean, prepared for cumulative path
            adaptation. ``None`` when the component does not use a path.
        success : float or None, optional
            Fraction of offspring rows that improved on the parent, or
            ``None`` for components that do not use success counts.
        mu_eff : float or None, optional
            Effective number of recombined parents, if useful to the component.
        """
        pass

    def parent_steps(self, parent_steps: np.ndarray) -> np.ndarray:
        """Return the parental steps this component recombines.

        Parameters
        ----------
        parent_steps : np.ndarray
            Per-parent step sizes of shape ``(n_parents, dim)``.

        Returns
        -------
        np.ndarray
            Columns passed to recombination before `propose`.
        """
        return np.asarray(parent_steps, dtype=float)

    def current_step_size(self) -> float | np.ndarray | None:
        """Return the global step size this component currently uses, if any.

        Returns
        -------
        float, np.ndarray, or None
            Current global step size, or ``None`` for per-individual steps.
        """
        return None

    def h_sigma(self) -> float:
        """Return the covariance path stall coefficient for the current step.

        Returns
        -------
        float
            ``1.0`` when the covariance path update is open. Components without
            a cumulative evolution path keep the path open.
        """
        return 1.0


register_role(
    StepSize,
    Role(
        name="step_size",
        methods=(
            RoleMethod(
                name="start",
                parameters=(
                    ParameterSpec("dim"),
                    ParameterSpec("mu_eff"),
                    ParameterSpec("initial_step"),
                ),
                returns="nothing; the component keeps its adaptation state",
            ),
            RoleMethod(
                name="propose",
                parameters=(
                    ParameterSpec("parent_steps"),
                    ParameterSpec("n_offspring"),
                    ParameterSpec("dim"),
                    ParameterSpec("rng", default=None),
                ),
                returns="one positive step size per coordinate for every offspring",
            ),
            RoleMethod(
                name="learn",
                parameters=(
                    ParameterSpec("step", default=None),
                    ParameterSpec("success", default=None),
                    ParameterSpec("mu_eff", default=None),
                ),
                returns="nothing; the component updates its adaptation state",
            ),
        ),
    ),
)


@register("algorithm.es.SelfAdaptationStepSize")
class SelfAdaptationStepSize(StepSize):
    """Per-individual log-normal step-size self-adaptation.

    Parameters
    ----------
    per_variable : bool, optional
        When ``False`` (default), each individual has one scalar step size and
        combines the coordinate mutations with a single positive scalar. When
        ``True``, each individual carries one step size per decision variable
        and uses the two-factor log-normal rule with common and coordinate
        factors.

    Notes
    -----
    The scalar rule uses ``sigma * exp(tau * N(0, 1))`` with
    ``tau = 1 / sqrt(dim)``. The per-variable rule uses
    ``sigma_i * exp(tau_0 * N_0(0, 1) + tau * N_i(0, 1))`` with
    ``tau_0 = 1 / sqrt(2 * dim)`` and ``tau = 1 / sqrt(2 * sqrt(dim))``, as in
    the log-normal self-adaptation rule of Beyer and Schwefel (2002).
    """

    uses_parent_steps: ClassVar[bool] = True

    def __init__(self, per_variable: bool = False) -> None:
        """Initialize self-adaptation step-size control.

        Parameters
        ----------
        per_variable : bool, optional
            Whether each coordinate has its own step size. Defaults to
            ``False``.
        """
        if not isinstance(per_variable, (bool, np.bool_)):
            raise ValidationError(f"per_variable must be a bool, got {per_variable!r}")
        self.per_variable = bool(per_variable)
        self._dim = 0

    def start(self, dim: int, mu_eff: float, initial_step: float) -> None:
        """Record the dimension and validate the initial step size.

        Parameters
        ----------
        dim : int
            Number of decision variables.
        mu_eff : float
            Effective number of recombined parents.
        initial_step : float
            Initial positive step size.
        """
        _positive_int("dim", dim)
        _positive_finite("mu_eff", mu_eff)
        _positive_finite("initial_step", initial_step)
        self._dim = int(dim)

    def parent_steps(self, parent_steps: np.ndarray) -> np.ndarray:
        """Return scalar or coordinate parental steps for recombination.

        Parameters
        ----------
        parent_steps : np.ndarray
            Parental step sizes of shape ``(n_parents, dim)``.

        Returns
        -------
        np.ndarray
            Shape ``(n_parents, 1)`` for scalar adaptation or
            ``(n_parents, dim)`` for per-variable adaptation.
        """
        array = np.asarray(parent_steps, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValidationError(
                "SelfAdaptationStepSize needs a non-empty two-dimensional "
                f"parent step array, got shape {array.shape}"
            )
        return array if self.per_variable else array[:, :1]

    def propose(
        self,
        parent_steps: np.ndarray,
        n_offspring: int,
        dim: int,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Mutate recombined parental step sizes log-normally.

        Parameters
        ----------
        parent_steps : np.ndarray
            Recombined parental steps. Scalar adaptation expects shape
            ``(n_offspring, 1)``; per-variable adaptation expects shape
            ``(n_offspring, dim)``.
        n_offspring : int
            Number of offspring.
        dim : int
            Number of decision variables.
        rng : numpy.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the component.

        Returns
        -------
        np.ndarray
            Positive step sizes of shape ``(n_offspring, dim)``.
        """
        count = _positive_int("n_offspring", n_offspring)
        dimension = _positive_int("dim", dim)
        array = np.asarray(parent_steps, dtype=float)
        if array.ndim != 2 or array.shape[0] != count:
            raise ValidationError(
                "SelfAdaptationStepSize.propose() needs parent_steps of shape "
                f"({count}, k), got {array.shape}"
            )
        if self.per_variable:
            if array.shape[1] != dimension:
                raise ValidationError(
                    "SelfAdaptationStepSize(per_variable=True) needs one step "
                    f"size per variable, got {array.shape[1]} column(s) for {dimension}"
                )
            base = array
        else:
            if array.shape[1] not in (1, dimension):
                raise ValidationError(
                    "SelfAdaptationStepSize(per_variable=False) needs one scalar "
                    f"step column, got {array.shape[1]} column(s)"
                )
            base = array[:, :1]
        if not np.all(np.isfinite(base)) or np.any(base <= 0.0):
            raise ValidationError(
                "SelfAdaptationStepSize needs finite positive parental step sizes"
            )
        generator = _operator_rng(self, rng)
        if self.per_variable:
            common = generator.standard_normal((count, 1))
            coordinate = generator.standard_normal((count, dimension))
            tau_common = 1.0 / math.sqrt(2.0 * dimension)
            tau_coordinate = 1.0 / math.sqrt(2.0 * math.sqrt(dimension))
            factors = np.exp(
                np.clip(
                    tau_common * common + tau_coordinate * coordinate, -700.0, 700.0
                )
            )
            result = base * factors
        else:
            normal = generator.standard_normal((count, 1))
            tau = 1.0 / math.sqrt(dimension)
            factors = np.exp(np.clip(tau * normal, -700.0, 700.0))
            result = np.repeat(base * factors, dimension, axis=1)
        if not np.all(np.isfinite(result)) or np.any(result <= 0.0):
            raise ValidationError(
                "SelfAdaptationStepSize produced a non-finite or non-positive "
                "step size; lower the parental step sizes"
            )
        return result

    def learn(
        self,
        step: np.ndarray | None = None,
        success: float | None = None,
        mu_eff: float | None = None,
    ) -> None:
        """Do nothing; self-adaptation is carried and selected by the rows.

        Parameters
        ----------
        step : np.ndarray or None, optional
            Unused.
        success : float or None, optional
            Unused.
        mu_eff : float or None, optional
            Unused.
        """
        del step, success, mu_eff
        return None


@register("algorithm.es.OneFifthStepSize")
class OneFifthStepSize(StepSize):
    """Global step-size control by the one-fifth success rule for ``(1+1)`` ES.

    Attributes
    ----------
    sigma : float or None
        Current global step size, or ``None`` before `start`.
    factor : float
        Multiplicative rule factor ``a = 0.85``. A success rate above one
        fifth divides the step size by ``a``, and a rate below one fifth
        multiplies it by ``a``.

    Notes
    -----
    Adapted from the ``(1+1)`` one-fifth rule of Beyer and Schwefel (2002):
    the step size stays constant for a period of ``G = dim`` generations, counts
    the successful generations, compares ``P_s = successes / G`` with ``1/5``,
    and then adjusts ``sigma`` by dividing or multiplying by ``a = 0.85``.
    """

    uses_parent_steps: ClassVar[bool] = False
    factor: float = 0.85
    target_success: float = 0.2

    def __init__(self) -> None:
        """Initialize the one-fifth step-size component."""
        self.sigma: float | None = None
        self._dim = 0
        self._period = 0
        self._trials = 0
        self._successes = 0.0

    @property
    def is_started(self) -> bool:
        """Return whether the global step size has been initialized."""
        return self.sigma is not None

    def start(self, dim: int, mu_eff: float, initial_step: float) -> None:
        """Initialize the global step size and success window.

        Parameters
        ----------
        dim : int
            Number of decision variables; sets the window length ``G = dim``.
        mu_eff : float
            Effective number of recombined parents, validated and unused.
        initial_step : float
            Initial positive step size.
        """
        self._dim = _positive_int("dim", dim)
        _positive_finite("mu_eff", mu_eff)
        self.sigma = _positive_finite("initial_step", initial_step)
        self._period = max(1, self._dim)
        self._trials = 0
        self._successes = 0.0

    def _initialized(self, dim: int) -> float:
        if self.sigma is None or self._dim != dim:
            raise ConfigurationError(
                "algorithm.es.OneFifthStepSize.start(dim, mu_eff, initial_step) "
                "must be called before it proposes or learns step sizes",
                code="step_size_not_started",
            )
        return self.sigma

    def propose(
        self,
        parent_steps: np.ndarray,
        n_offspring: int,
        dim: int,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return the current global step size for every offspring coordinate.

        Parameters
        ----------
        parent_steps : np.ndarray
            Ignored; the one-fifth rule keeps one global step size.
        n_offspring : int
            Number of offspring.
        dim : int
            Number of decision variables.
        rng : numpy.random.Generator or None, optional
            Unused; proposing a global step size draws nothing.

        Returns
        -------
        np.ndarray
            Positive step sizes of shape ``(n_offspring, dim)``.
        """
        del parent_steps, rng
        count = _positive_int("n_offspring", n_offspring)
        dimension = _positive_int("dim", dim)
        sigma = self._initialized(dimension)
        return np.full((count, dimension), sigma, dtype=float)

    def learn(
        self,
        step: np.ndarray | None = None,
        success: float | None = None,
        mu_eff: float | None = None,
    ) -> None:
        """Accumulate a success observation and apply the one-fifth rule.

        Parameters
        ----------
        step : np.ndarray or None, optional
            Unused.
        success : float or None, optional
            Success indicator in ``[0, 1]`` for one generation, normally ``1``
            for an improved child and ``0`` otherwise.
        mu_eff : float or None, optional
            Unused.
        """
        del step, mu_eff
        if success is None:
            return
        if self.sigma is None:
            raise ConfigurationError(
                "algorithm.es.OneFifthStepSize.start(dim, mu_eff, initial_step) "
                "must be called before it learns from a generation",
                code="step_size_not_started",
            )
        value = _nonnegative_finite("success", success)
        if value > 1.0:
            raise ValidationError(f"success must be in [0, 1], got {success!r}")
        self._successes += value
        self._trials += 1
        if self._trials < self._period:
            return
        rate = self._successes / self._trials
        if rate > self.target_success:
            self.sigma = self.sigma / self.factor
        elif rate < self.target_success:
            self.sigma = self.sigma * self.factor
        if not math.isfinite(self.sigma) or self.sigma <= 0.0:
            raise ValidationError(
                "OneFifthStepSize produced a non-finite or non-positive step size"
            )
        self._trials = 0
        self._successes = 0.0

    def current_step_size(self) -> float | np.ndarray | None:
        """Return the current global step size.

        Returns
        -------
        float or None
            Current ``sigma``, or ``None`` before `start`.
        """
        return self.sigma


@register("algorithm.es.CSAStepSize")
class CSAStepSize(StepSize):
    """Global step-size control by cumulative step-size adaptation (CSA).

    Attributes
    ----------
    sigma : float or None
        Current global step size, or ``None`` before `start`.
    path : np.ndarray or None
        Cumulative evolution path, or ``None`` before `start`.

    Notes
    -----
    The cumulation coefficient and damping follow Hansen (2016):
    ``c = (mu_eff + 2) / (dim + mu_eff + 5)`` and
    ``damping = 1 + 2 * max(0, sqrt((mu_eff - 1) / (dim + 1)) - 1) + c``.
    The path is updated as
    ``path <- (1 - c) * path + sqrt(c * (2 - c) * mu_eff) * step`` and the
    step size as
    ``sigma <- sigma * exp((c / damping) * (||path|| / E||N(0, I)|| - 1))``,
    with ``E||N(0, I)||`` approximated by
    ``sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim**2))``. Updating with a new
    ``mu_eff`` refreshes ``c`` and ``damping`` while keeping the learned
    ``sigma`` and ``path``. :meth:`h_sigma` reports whether the normalized path
    length stays below ``(1.4 + 2 / (dim + 1)) * E||N(0, I)||`` for the current
    generation; covariance components use that coefficient to stall their path
    update.
    """

    uses_parent_steps: ClassVar[bool] = False

    def __init__(self) -> None:
        """Initialize cumulative step-size adaptation."""
        self.sigma: float | None = None
        self.path: np.ndarray | None = None
        self._dim = 0
        self._mu_eff = 1.0
        self._c = 0.0
        self._damping = 1.0
        self._chi = 1.0
        self._generation = 0

    @property
    def is_started(self) -> bool:
        """Return whether the step size and evolution path are initialized."""
        return self.sigma is not None and self.path is not None

    def start(self, dim: int, mu_eff: float, initial_step: float) -> None:
        """Initialize the step size, path, and derived constants.

        Parameters
        ----------
        dim : int
            Number of decision variables.
        mu_eff : float
            Effective number of recombined parents.
        initial_step : float
            Initial positive step size.
        """
        dimension = _positive_int("dim", dim)
        effective = _positive_finite("mu_eff", mu_eff)
        self._dim = dimension
        self._mu_eff = effective
        self.sigma = _positive_finite("initial_step", initial_step)
        self.path = np.zeros(dimension, dtype=float)
        self._generation = 0
        self._c, self._damping = self._constants_for(effective)
        self._chi = math.sqrt(dimension) * (
            1.0 - 1.0 / (4.0 * dimension) + 1.0 / (21.0 * dimension * dimension)
        )

    def _constants_for(self, mu_eff: float) -> tuple[float, float]:
        """Return the cumulation coefficient and damping for ``mu_eff``."""
        c = (mu_eff + 2.0) / (self._dim + mu_eff + 5.0)
        damping = (
            1.0
            + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (self._dim + 1.0)) - 1.0)
            + c
        )
        return c, damping

    def _initialized(self, dim: int) -> float:
        if self.sigma is None or self._dim != dim:
            raise ConfigurationError(
                "algorithm.es.CSAStepSize.start(dim, mu_eff, initial_step) must "
                "be called before it proposes or learns step sizes",
                code="step_size_not_started",
            )
        return self.sigma

    def propose(
        self,
        parent_steps: np.ndarray,
        n_offspring: int,
        dim: int,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return the current global step size for every offspring coordinate.

        Parameters
        ----------
        parent_steps : np.ndarray
            Ignored; CSA keeps one global step size.
        n_offspring : int
            Number of offspring.
        dim : int
            Number of decision variables.
        rng : numpy.random.Generator or None, optional
            Unused; proposing a global step size draws nothing.

        Returns
        -------
        np.ndarray
            Positive step sizes of shape ``(n_offspring, dim)``.
        """
        del parent_steps, rng
        count = _positive_int("n_offspring", n_offspring)
        dimension = _positive_int("dim", dim)
        sigma = self._initialized(dimension)
        return np.full((count, dimension), sigma, dtype=float)

    def learn(
        self,
        step: np.ndarray | None = None,
        success: float | None = None,
        mu_eff: float | None = None,
    ) -> None:
        """Cumulate the selected step and update the global step size.

        Parameters
        ----------
        step : np.ndarray or None, optional
            Selected normalized step mean, already conjugated by the
            covariance inverse square root when a covariance component is
            present. ``None`` leaves the state unchanged.
        success : float or None, optional
            Unused.
        mu_eff : float or None, optional
            Effective number of recombined parents. A value different from the
            started one refreshes the cumulation and damping constants while
            keeping ``sigma`` and ``path``.
        """
        del success
        effective = (
            self._mu_eff if mu_eff is None else _positive_finite("mu_eff", mu_eff)
        )
        if step is None:
            if mu_eff is not None and self._dim > 0 and self.sigma is not None:
                self._mu_eff = effective
                self._c, self._damping = self._constants_for(effective)
            return
        sigma = self._initialized(self._dim)
        if self.path is None:
            raise ConfigurationError(
                "algorithm.es.CSAStepSize.start(dim, mu_eff, initial_step) must "
                "be called before it learns from a generation",
                code="step_size_not_started",
            )
        vector = np.asarray(step, dtype=float)
        if vector.shape != (self._dim,) or not np.all(np.isfinite(vector)):
            raise ValidationError(
                "CSAStepSize.learn() needs a finite step vector of shape "
                f"({self._dim},), got {vector.shape}"
            )
        c, damping = self._constants_for(effective)
        updated_path = (1.0 - c) * self.path + math.sqrt(
            c * (2.0 - c) * effective
        ) * vector
        length = float(np.linalg.norm(updated_path))
        updated = sigma * math.exp((c / damping) * (length / self._chi - 1.0))
        if not math.isfinite(updated) or updated <= 0.0:
            raise ValidationError(
                "CSAStepSize produced a non-finite or non-positive step size"
            )
        self._mu_eff = effective
        self._c = c
        self._damping = damping
        self.path = updated_path
        self._generation += 1
        self.sigma = updated

    def current_step_size(self) -> float | np.ndarray | None:
        """Return the current global step size.

        Returns
        -------
        float or None
            Current ``sigma``, or ``None`` before `start`.
        """
        return self.sigma

    def h_sigma(self) -> float:
        """Return the Hansen covariance path stall coefficient.

        Returns
        -------
        float
            ``1.0`` while the normalized evolution-path length stays below
            ``(1.4 + 2 / (dim + 1)) * chi``, otherwise ``0.0`` so covariance
            learning stalls the path update and compensates the decay.
        """
        if self._generation <= 0 or self.path is None or self._dim <= 0:
            return 1.0
        denominator = math.sqrt(
            max(0.0, 1.0 - (1.0 - self._c) ** (2.0 * self._generation))
        )
        if not math.isfinite(denominator) or denominator <= 0.0:
            return 1.0
        length = float(np.linalg.norm(self.path))
        threshold = (1.4 + 2.0 / (self._dim + 1.0)) * self._chi
        return 1.0 if length / denominator < threshold else 0.0


class Covariance(Component):
    """Base class for sampling-covariance components.

    A covariance component supplies the square-root transform ``root`` and its
    inverse ``inverse`` of the sampling covariance and learns from selected
    normalized steps. The identity transform is used when ``ES(covariance=None)``.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        declared = cls.__dict__.get("start")
        if type(declared) is types.FunctionType:
            cls.start = _started_covariance_start(declared)

    @property
    def is_started(self) -> bool:
        """Return whether the component holds initialized covariance state.

        Returns
        -------
        bool
            ``True`` once the component has been started.
        """
        return bool(getattr(self, "_es_started", False))

    @abstractmethod
    def start(self, dim: int, mu_eff: float) -> None:
        """Initialize covariance state for one problem dimension.

        Parameters
        ----------
        dim : int
            Number of decision variables.
        mu_eff : float
            Effective number of recombined parents.
        """
        pass

    @abstractmethod
    def root(self) -> np.ndarray:
        """Return the square-root transform of the sampling covariance.

        Returns
        -------
        np.ndarray
            Matrix of shape ``(dim, dim)`` used to transform standard normal
            vectors by right multiplication with its transpose.
        """
        pass

    @abstractmethod
    def inverse(self) -> np.ndarray:
        """Return the inverse square-root transform of the covariance.

        Returns
        -------
        np.ndarray
            Matrix of shape ``(dim, dim)`` used to conjugate evolution paths.
        """
        pass

    @abstractmethod
    def learn(
        self,
        steps: np.ndarray,
        weights: np.ndarray,
        shift: np.ndarray,
        *,
        mu_eff: float | None = None,
        h_sigma: float = 1.0,
    ) -> None:
        """Update covariance state from one selected generation.

        Parameters
        ----------
        steps : np.ndarray
            Selected normalized step vectors of shape ``(n_selected, dim)``.
        weights : np.ndarray
            Normalized selection weights of length ``n_selected``.
        shift : np.ndarray
            Weighted mean selected normalized step of shape ``(dim,)``.
        mu_eff : float or None, optional
            Current effective parent count. A value different from the started
            one refreshes the learning constants while keeping the learned
            covariance and path.
        h_sigma : float, optional
            Hansen covariance path stall coefficient in ``[0, 1]``. ``0`` stalls
            the path update and adds the ``(1 - h_sigma) c_c (2 - c_c)`` decay
            compensation term; the default keeps the path open.
        """
        pass


register_role(
    Covariance,
    Role(
        name="covariance",
        methods=(
            RoleMethod(
                name="start",
                parameters=(ParameterSpec("dim"), ParameterSpec("mu_eff")),
                returns="nothing; the component keeps its covariance state",
            ),
            RoleMethod(
                name="root",
                parameters=(),
                returns="the square-root transform of the sampling covariance",
            ),
            RoleMethod(
                name="inverse",
                parameters=(),
                returns="the inverse square-root transform of the covariance",
            ),
            RoleMethod(
                name="learn",
                parameters=(
                    ParameterSpec("steps"),
                    ParameterSpec("weights"),
                    ParameterSpec("shift"),
                ),
                returns="nothing; the component updates its covariance state",
            ),
        ),
    ),
)


def _covariance_inputs(
    steps: Any,
    weights: Any,
    shift: Any,
    dim: int,
    *,
    owner: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return validated selected steps, normalized weights, and shift."""
    vectors = np.asarray(steps, dtype=float)
    if (
        vectors.ndim != 2
        or vectors.shape[0] == 0
        or vectors.shape[1] != dim
        or not np.all(np.isfinite(vectors))
    ):
        raise ValidationError(
            f"{owner}.learn() needs a non-empty finite step array of shape "
            f"(n, {dim}), got shape {vectors.shape}"
        )
    raw_weights = _checked_weight_array(weights)
    if len(raw_weights) != vectors.shape[0]:
        raise ValidationError(
            f"{owner}.learn() needs one weight per step vector, got "
            f"{len(raw_weights)} weight(s) for {vectors.shape[0]} step(s)"
        )
    normalized_weights = _normalized_weights(raw_weights)
    direction = np.asarray(shift, dtype=float)
    if direction.shape != (dim,) or not np.all(np.isfinite(direction)):
        raise ValidationError(
            f"{owner}.learn() needs a finite shift vector of shape ({dim},), "
            f"got shape {direction.shape}"
        )
    return vectors, normalized_weights, direction


def _checked_h_sigma(h_sigma: Any) -> float:
    """Return a validated covariance path stall coefficient in [0, 1]."""
    if isinstance(h_sigma, (bool, np.bool_)) or not isinstance(
        h_sigma, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(f"h_sigma must be in [0, 1], got {h_sigma!r}")
    value = float(h_sigma)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValidationError(f"h_sigma must be in [0, 1], got {h_sigma!r}")
    return value


def _cma_constants(dim: int, mu_eff: float) -> tuple[float, float, float]:
    """Return the covariance path and learning constants of CMA-ES."""
    cc = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    c1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
    cmu = min(
        1.0 - c1,
        2.0 * (0.25 + mu_eff + 1.0 / mu_eff - 2.0) / ((dim + 2.0) ** 2 + mu_eff),
    )
    return cc, c1, cmu


@register("algorithm.es.DiagonalCovariance")
class DiagonalCovariance(Covariance):
    """Diagonal covariance adaptation for sep-CMA-ES.

    The component keeps one variance per decision variable and supplies
    diagonal square-root and inverse square-root transforms. Each update
    applies the CMA-ES covariance path and rank-mu terms to the variances only,
    ignoring off-diagonal covariance entries.

    Notes
    -----
    The covariance path follows
    ``p <- (1 - c_c) * p + h_sigma * sqrt(c_c * (2 - c_c) * mu_eff) * shift``
    with ``c_c = (4 + mu_eff / dim) / (dim + 4 + 2 * mu_eff / dim)`` and the
    Hansen stall coefficient ``h_sigma``. The variance update is
    ``diag(C) <- (1 - c_1 - c_mu + c_1 * delta) * diag(C) + c_1 * p**2
    + c_mu * sum_i w_i * step_i**2`` with
    ``delta = (1 - h_sigma) * c_c * (2 - c_c)``,
    ``c_1 = 2 / ((dim + 1.3)**2 + mu_eff)`` and
    ``c_mu = min(1 - c_1, 2 * (1/4 + mu_eff + 1 / mu_eff - 2)
    / ((dim + 2)**2 + mu_eff))``. Calling ``learn`` with a new ``mu_eff``
    refreshes the constants while keeping the learned variances and path.
    ``root`` and ``inverse`` return dense diagonal matrices, so sampling and
    transform construction remain dense even though the learned covariance is
    diagonal.

    Examples
    --------
    >>> import saealib as sl
    >>> cma = sl.algorithm.CMAES(covariance=sl.algorithm.es.DiagonalCovariance())
    >>> cma.step_size.__class__.__name__
    'CSAStepSize'
    """

    def __init__(self) -> None:
        """Initialize diagonal covariance adaptation."""
        self._dim = 0
        self._mu_eff = 1.0
        self._cc = 0.0
        self._c1 = 0.0
        self._cmu = 0.0
        self._variances: np.ndarray | None = None
        self._path: np.ndarray | None = None

    @property
    def is_started(self) -> bool:
        """Return whether the variances and path are initialized."""
        return self._dim > 0 and self._variances is not None and self._path is not None

    def start(self, dim: int, mu_eff: float) -> None:
        """Initialize unit variances, the covariance path, and constants.

        Parameters
        ----------
        dim : int
            Number of decision variables.
        mu_eff : float
            Effective number of recombined parents.
        """
        dimension = _positive_int("dim", dim)
        effective = _positive_finite("mu_eff", mu_eff)
        self._dim = dimension
        self._mu_eff = effective
        self._cc, self._c1, self._cmu = _cma_constants(dimension, effective)
        self._variances = np.ones(dimension, dtype=float)
        self._path = np.zeros(dimension, dtype=float)

    def _started(self) -> tuple[np.ndarray, np.ndarray]:
        if self._dim == 0 or self._variances is None or self._path is None:
            raise ConfigurationError(
                "algorithm.es.DiagonalCovariance.start(dim, mu_eff) must be "
                "called before it supplies transforms or learns",
                code="covariance_not_started",
            )
        return self._variances, self._path

    def root(self) -> np.ndarray:
        """Return the diagonal square root of the covariance matrix.

        Returns
        -------
        np.ndarray
            Diagonal matrix of shape ``(dim, dim)``.
        """
        variances, _ = self._started()
        return np.diag(np.sqrt(variances))

    def inverse(self) -> np.ndarray:
        """Return the diagonal inverse square root of the covariance matrix.

        Returns
        -------
        np.ndarray
            Diagonal matrix of shape ``(dim, dim)``.
        """
        variances, _ = self._started()
        return np.diag(1.0 / np.sqrt(variances))

    def learn(
        self,
        steps: np.ndarray,
        weights: np.ndarray,
        shift: np.ndarray,
        *,
        mu_eff: float | None = None,
        h_sigma: float = 1.0,
    ) -> None:
        """Update the diagonal covariance from selected normalized steps.

        Parameters
        ----------
        steps : np.ndarray
            Selected normalized step vectors of shape ``(n_selected, dim)``.
        weights : np.ndarray
            Non-negative selection weights of length ``n_selected``.
        shift : np.ndarray
            Weighted mean selected normalized step of shape ``(dim,)``.
        mu_eff : float or None, optional
            Current effective parent count for refreshing the learning constants.
        h_sigma : float, optional
            Covariance path stall coefficient in ``[0, 1]``; zero stalls the
            path update and compensates the covariance decay.
        """
        variances, path = self._started()
        vectors, normalized_weights, direction = _covariance_inputs(
            steps, weights, shift, self._dim, owner=_component_name(self)
        )
        effective = (
            self._mu_eff if mu_eff is None else _positive_finite("mu_eff", mu_eff)
        )
        cc, c1, cmu = (
            (self._cc, self._c1, self._cmu)
            if mu_eff is None
            else _cma_constants(self._dim, effective)
        )
        stall = _checked_h_sigma(h_sigma)
        updated_path = (1.0 - cc) * path + stall * math.sqrt(
            cc * (2.0 - cc) * effective
        ) * direction
        delta = (1.0 - stall) * cc * (2.0 - cc)
        rank_mu = normalized_weights @ (vectors * vectors)
        updated = (
            (1.0 - c1 - cmu + c1 * delta) * variances
            + c1 * updated_path * updated_path
            + cmu * rank_mu
        )
        if not np.all(np.isfinite(updated)) or not np.all(np.isfinite(updated_path)):
            raise ValidationError(
                "algorithm.es.DiagonalCovariance.learn() produced non-finite "
                "covariance state"
            )
        self._mu_eff = effective
        self._cc, self._c1, self._cmu = cc, c1, cmu
        self._path = updated_path
        self._variances = np.maximum(updated, 1e-20)


@register("algorithm.es.FullCovariance")
class FullCovariance(Covariance):
    """Full covariance adaptation for CMA-ES.

    The component keeps a symmetric positive definite covariance matrix and
    supplies its symmetric square-root and inverse square-root transforms. Each
    update combines the covariance evolution path with the rank-mu update and
    refreshes the eigendecomposition.

    Notes
    -----
    The path and learning constants follow the diagonal component:
    ``p <- (1 - c_c) * p + h_sigma * sqrt(c_c * (2 - c_c) * mu_eff) * shift``
    and ``C <- (1 - c_1 - c_mu + c_1 * delta) * C + c_1 * p p^T
    + c_mu * sum_i w_i * step_i step_i^T`` with
    ``delta = (1 - h_sigma) * c_c * (2 - c_c)``,
    ``c_1 = 2 / ((dim + 1.3)**2 + mu_eff)`` and
    ``c_mu = min(1 - c_1, 2 * (1/4 + mu_eff + 1 / mu_eff - 2)
    / ((dim + 2)**2 + mu_eff))``. Calling ``learn`` with a new ``mu_eff``
    refreshes the constants while keeping the learned matrix and path.
    Eigenvalues are floored at ``1e-20`` before the square-root transforms are
    formed.

    Examples
    --------
    >>> import saealib as sl
    >>> cma = sl.algorithm.CMAES()
    >>> cma.covariance.__class__.__name__
    'FullCovariance'
    """

    def __init__(self) -> None:
        """Initialize full covariance adaptation."""
        self._dim = 0
        self._mu_eff = 1.0
        self._cc = 0.0
        self._c1 = 0.0
        self._cmu = 0.0
        self._covariance: np.ndarray | None = None
        self._root: np.ndarray | None = None
        self._inverse: np.ndarray | None = None
        self._path: np.ndarray | None = None

    @property
    def is_started(self) -> bool:
        """Return whether the covariance matrix, transforms, and path are set."""
        return (
            self._dim > 0
            and self._covariance is not None
            and self._root is not None
            and self._inverse is not None
            and self._path is not None
        )

    def start(self, dim: int, mu_eff: float) -> None:
        """Initialize the identity covariance, path, and constants.

        Parameters
        ----------
        dim : int
            Number of decision variables.
        mu_eff : float
            Effective number of recombined parents.
        """
        dimension = _positive_int("dim", dim)
        effective = _positive_finite("mu_eff", mu_eff)
        self._dim = dimension
        self._mu_eff = effective
        self._cc, self._c1, self._cmu = _cma_constants(dimension, effective)
        identity = np.eye(dimension, dtype=float)
        self._covariance = identity.copy()
        self._root = identity.copy()
        self._inverse = identity.copy()
        self._path = np.zeros(dimension, dtype=float)

    def _started(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if (
            self._dim == 0
            or self._covariance is None
            or self._root is None
            or self._inverse is None
            or self._path is None
        ):
            raise ConfigurationError(
                "algorithm.es.FullCovariance.start(dim, mu_eff) must be called "
                "before it supplies transforms or learns",
                code="covariance_not_started",
            )
        return self._covariance, self._root, self._inverse, self._path

    def root(self) -> np.ndarray:
        """Return the symmetric square root of the covariance matrix.

        Returns
        -------
        np.ndarray
            Matrix of shape ``(dim, dim)``.
        """
        _, root, _, _ = self._started()
        return root.copy()

    def inverse(self) -> np.ndarray:
        """Return the symmetric inverse square root of the covariance matrix.

        Returns
        -------
        np.ndarray
            Matrix of shape ``(dim, dim)``.
        """
        _, _, inverse, _ = self._started()
        return inverse.copy()

    def learn(
        self,
        steps: np.ndarray,
        weights: np.ndarray,
        shift: np.ndarray,
        *,
        mu_eff: float | None = None,
        h_sigma: float = 1.0,
    ) -> None:
        """Update the covariance matrix from selected normalized steps.

        Parameters
        ----------
        steps : np.ndarray
            Selected normalized step vectors of shape ``(n_selected, dim)``.
        weights : np.ndarray
            Non-negative selection weights of length ``n_selected``.
        shift : np.ndarray
            Weighted mean selected normalized step of shape ``(dim,)``.
        mu_eff : float or None, optional
            Current effective parent count for refreshing the learning constants.
        h_sigma : float, optional
            Covariance path stall coefficient in ``[0, 1]``; zero stalls the
            path update and compensates the covariance decay.
        """
        covariance, _, _, path = self._started()
        vectors, normalized_weights, direction = _covariance_inputs(
            steps, weights, shift, self._dim, owner=_component_name(self)
        )
        effective = (
            self._mu_eff if mu_eff is None else _positive_finite("mu_eff", mu_eff)
        )
        cc, c1, cmu = (
            (self._cc, self._c1, self._cmu)
            if mu_eff is None
            else _cma_constants(self._dim, effective)
        )
        stall = _checked_h_sigma(h_sigma)
        updated_path = (1.0 - cc) * path + stall * math.sqrt(
            cc * (2.0 - cc) * effective
        ) * direction
        delta = (1.0 - stall) * cc * (2.0 - cc)
        rank_mu = (normalized_weights[:, None] * vectors).T @ vectors
        updated = (
            (1.0 - c1 - cmu + c1 * delta) * covariance
            + c1 * np.outer(updated_path, updated_path)
            + cmu * rank_mu
        )
        if not np.all(np.isfinite(updated)) or not np.all(np.isfinite(updated_path)):
            raise ValidationError(
                "algorithm.es.FullCovariance.learn() produced non-finite "
                "covariance state"
            )
        symmetric = 0.5 * (updated + updated.T)
        eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
        if not np.all(np.isfinite(eigenvalues)) or not np.all(
            np.isfinite(eigenvectors)
        ):
            raise ValidationError(
                "algorithm.es.FullCovariance.learn() produced a non-finite "
                "eigendecomposition"
            )
        scales = np.sqrt(np.maximum(eigenvalues, 1e-20))
        self._mu_eff = effective
        self._cc, self._c1, self._cmu = cc, c1, cmu
        self._covariance = symmetric
        self._path = updated_path
        self._root = (eigenvectors * scales) @ eigenvectors.T
        self._inverse = (eigenvectors / scales) @ eigenvectors.T


__all__ = [
    "CSAStepSize",
    "Covariance",
    "DiagonalCovariance",
    "DominantRecombination",
    "FullCovariance",
    "IntermediateRecombination",
    "OneFifthStepSize",
    "Recombination",
    "SelfAdaptationStepSize",
    "StepSize",
    "WeightedRecombination",
]
