"""
Acquisition function base module.

This module defines the abstract base class for acquisition (infill criterion)
functions used in surrogate-assisted optimization.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib._rng import _operator_rng
from saealib.component._declared import Declared
from saealib.component._direction import (
    _checked_direction,
    _Directed,
    _passed_to,
    _running_calls,
    _unpassed_direction,
)
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.component.tree import build_tree
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.surrogate._prediction import (
    _OBJECTIVE_TARGET,
    _SCORE_TARGET,
    _reading_quantity,
    _stored_kind,
    _target_kind_of_prediction,
)
from saealib.surrogate._prediction_meaning import (
    _COMPARES,
    _KIND_NAMES,
    _accepts,
    _advice,
    _mismatch_message,
    _misreading,
    _quantities,
    _quantity_hint,
    _quantity_read,
    _reads,
)

if TYPE_CHECKING:
    from saealib.population import Archive
    from saealib.surrogate._prediction import SurrogatePrediction


def direction_to_minimize_sign(direction: np.ndarray | None) -> np.ndarray | float:
    """Return the multiplicative sign converting objectives to minimize-space.

    Every direction-sensitive acquisition function's formulas are written
    assuming minimization. Multiplying a raw-objective-space quantity
    (``archive.f``, ``prediction.value``, a user-supplied ``reference``) by
    this sign converts it into minimize-space before the formula runs.
    Uncertainty magnitudes (``prediction.std``, ``sigma``) must never be
    multiplied by this sign.

    Parameters
    ----------
    direction : np.ndarray or None
        Per-objective optimization direction (+1 = maximize, -1 = minimize).
        shape: (n_obj,). ``None`` means already-minimize.

    Returns
    -------
    np.ndarray or float
        ``-direction`` if *direction* is given, else the scalar ``1.0``.
        Both broadcast correctly against ``(n_obj,)`` or ``(n, n_obj)`` arrays.
    """
    return -direction if direction is not None else 1.0


# Sentinel distinct from `None`, since a `prepare()`/`compute_reference()`
# implementation may legitimately return `None` as its prepared reference.
_UNSET = object()


@dataclass
class AcquisitionResult:
    """
    Result of :meth:`AcquisitionFunction.evaluate`.

    Attributes
    ----------
    scores : np.ndarray or None
        Acquisition scores. shape: (n_candidates,), dtype float64. Higher
        values are better.
    artifacts : dict[str, Any]
        Additional per-call information (e.g. joint or set-valued
        acquisition output) not captured by ``scores``.
    """

    scores: np.ndarray | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)


# An acquisition, what the prediction it reads holds, and the output count.
_Reader = tuple[Any, str, int]

# The prediction being scored and who reads something other than objectives from it.
_SCORING: ContextVar[tuple[Any, tuple[_Reader, ...]] | None] = ContextVar(
    "saealib_acquisition_scoring", default=None
)


def _refuse_kind(text: str, kind: str, reads: tuple[str, ...], hint: str = "") -> None:
    raise ConfigurationError(
        _mismatch_message(
            text, "the surrogate manager", kind, _advice(kind, reads) + hint, reads
        ),
        code="prediction_kind_mismatch",
    )


def _require_readable(acquisition: Any, prediction: SurrogatePrediction | None) -> None:
    """Refuse a prediction whose values ``acquisition`` would misread."""
    if prediction is None or _hands_on_quantities(acquisition):
        return

    for name in _quantities(acquisition):
        if isinstance(acquisition, Composite) and name not in acquisition.acquisitions:
            continue
        quantity = prediction.quantities.get(name)
        if quantity is None:
            if _reads(acquisition, name) in (None, ()):
                continue
            raise ConfigurationError(
                f"{_component_name(acquisition)} "
                f"reads prediction quantity {name!r}, but "
                f"the prediction has only {sorted(prediction.quantities)}. Write "
                "quantities = ('<name>',) in the acquisition function to read "
                "another one",
                code="missing_acquisition_quantity",
            )
        kind = _stored_kind(quantity)
        if kind is None:
            continue
        misreading = _misreading(acquisition, kind, name)
        if misreading is not None:
            _refuse_kind(
                misreading[0],
                kind,
                misreading[1],
                _quantity_hint(acquisition, misreading[1]),
            )


def _require_comparable(
    acquisition: Any, prediction: SurrogatePrediction | None = None
) -> None:
    """Refuse to compare anything but predicted objectives with the archive.

    Every bundled comparison calls this where it starts, so that a subclass
    calling it through ``super()`` is covered.  Without ``prediction`` the
    prediction that ``acquisition`` is being evaluated on counts.
    """
    kind = _target_kind_of_prediction(prediction)
    if prediction is None:
        active = _SCORING.get()
        for reader, read_kind, _ in () if active is None else active[1]:
            if reader is acquisition and _reads_kind(acquisition, read_kind):
                kind = read_kind
    if kind != _OBJECTIVE_TARGET:
        _refuse_kind(
            f"{_component_name(acquisition)} {_COMPARES}", kind, (_OBJECTIVE_TARGET,)
        )


def _readers_of(
    acquisition: Any, prediction: SurrogatePrediction | None
) -> tuple[_Reader, ...]:
    """Return ``acquisition`` and those inside it unless they read objectives."""
    kind = _target_kind_of_prediction(prediction)
    if prediction is None or kind == _OBJECTIVE_TARGET:
        return ()
    readers = (
        build_tree(acquisition).values()
        if isinstance(acquisition, Component)
        else (acquisition,)
    )
    return tuple((reader, kind, prediction.value.shape[1]) for reader in readers)


@contextmanager
def _scoring(prediction: Any, readers: tuple[_Reader, ...]) -> Generator[None]:
    token = _SCORING.set((prediction, readers) if readers else None)
    try:
        yield
    finally:
        _SCORING.reset(token)


def _reads_kind(acquisition: Any, kind: str, quantity: str | None = None) -> bool:
    reads = _reads(acquisition, quantity)
    return reads is not None and kind in reads


def _scoring_kind(acquisition: Any, prediction: Any) -> str:
    """Return what the prediction handed to the scoring holds."""
    quantity = getattr(prediction, "quantities", {}).get(
        getattr(prediction, "_main", "objective")
    )
    kind = None if quantity is None else getattr(quantity, "kind", None)
    if kind is not None:
        return kind
    active = _SCORING.get()
    for reader, read_kind, _ in () if active is None else active[1]:
        if reader is acquisition and _reads_kind(acquisition, read_kind):
            return read_kind
    return _OBJECTIVE_TARGET


def _scoring_direction(
    acquisition: Any, prediction: Any, columns: int
) -> np.ndarray | None:
    """Return the direction the scoring of ``prediction`` follows."""
    passed = _passed_to(acquisition)
    if passed is not None:
        return passed
    if _scoring_kind(acquisition, prediction) == _SCORE_TARGET:
        return np.ones(columns)
    return _unpassed_direction(acquisition)


@contextmanager
def _reading(
    acquisition: Any, prediction: SurrogatePrediction | None
) -> Generator[None]:
    """Give ``acquisition`` the direction of what ``prediction`` holds.

    A score is better when larger, so the direction of the acquisition and of
    the acquisitions inside it is +1 per output while it evaluates one.
    """
    _require_readable(acquisition, prediction)
    active = _SCORING.get()
    if (
        active is not None
        and active[0] is prediction
        and any(reader is acquisition for reader, _, _ in active[1])
    ):
        yield
        return
    with _scoring(prediction, _readers_of(acquisition, prediction)):
        yield


def _finite_prediction_rows(prediction: Any) -> np.ndarray:
    """Return the rows whose predicted objective values are all finite."""
    rows = len(prediction.value)
    if rows == 0:
        return np.zeros(0, dtype=bool)
    value = np.asarray(prediction.value, dtype=float).reshape(rows, -1)
    finite = np.isfinite(value).all(axis=1)
    std = getattr(prediction, "std", None)
    if std is not None:
        std_values = np.asarray(std, dtype=float).reshape(rows, -1)
        finite = finite & np.isfinite(std_values).all(axis=1)
    quantity = prediction.quantities.get(getattr(prediction, "_main", "objective"))
    covariance = None if quantity is None else quantity.covariance
    if covariance is not None:
        covariance_values = np.asarray(covariance, dtype=float)
        if covariance_values.ndim >= 2 and covariance_values.shape[0] == rows:
            finite = finite & np.isfinite(covariance_values).all(
                axis=tuple(range(1, covariance_values.ndim))
            )
    return np.asarray(finite, dtype=bool).reshape(-1)


def _scores_without_reference(prediction: Any) -> np.ndarray:
    """Return 1 for finite predictions and 0 for non-finite rows."""
    scores = np.ones(len(prediction.value), dtype=np.float64)
    scores[~_finite_prediction_rows(prediction)] = 0.0
    return scores


def _scoring_view(acquisition: Any, prediction: Any, direction: Any) -> Any:
    """Return the view of the declared quantity and check a passed direction."""
    if prediction is None:
        return None
    name = _quantity_read(acquisition)
    quantity = getattr(prediction, "quantities", {}).get(name)
    if quantity is None:
        return prediction
    view = _reading_quantity(prediction, name)
    if direction is not None and acquisition.direction_sensitive:
        _checked_direction(direction, quantity.value.shape[1])
    return view


def _objective_columns(archive: Any) -> int | None:
    f = np.asarray(archive.get_array("f"))
    return f.shape[1] if f.ndim == 2 else None


_TARGET_NAMES: tuple[str, ...] = ("objective", "constraint")


def _declaration_value(cls: type, name: str) -> Any:
    for base in cls.__mro__:
        if name in vars(base):
            value = vars(base)[name]
            return None if isinstance(value, Declared) else value
    return None


def _checks_target_name(name: Any) -> bool:
    return isinstance(name, str) and name in _KIND_NAMES


class _Accepts(Declared):
    """The kinds of prediction values an acquisition can handle."""

    def accepts(self, value: Any) -> bool:
        if type(value) is tuple:
            return len(set(value)) == len(value) and all(
                _checks_target_name(name) for name in value
            )
        if isinstance(value, Mapping):
            if not value:
                return False
            return all(
                isinstance(name, str)
                and bool(name)
                and type(kinds) is tuple
                and len(set(kinds)) == len(kinds)
                and all(_checks_target_name(kind) for kind in kinds)
                for name, kinds in value.items()
            )
        return False

    def _unusable(self, cls: type, problem: str) -> ConfigurationError:
        return ConfigurationError(
            f"{_component_name(cls)}.accepts {problem}; use a tuple of kinds from "
            f"{', '.join(map(repr, _KIND_NAMES))}, or a mapping from prediction "
            "quantity names to such tuples",
            code="unknown_declared_value",
        )


class _RequiresUncertainty(Declared):
    def __init__(self) -> None:
        super().__init__(
            {
                False: "works without uncertainty estimates",
                True: "needs the standard deviation of its prediction quantity",
            },
            about=("evaluate", "score"),
            meaning=(
                "whether it needs the standard deviation of its prediction quantity"
            ),
        )

    def accepts(self, value: Any) -> bool:
        if type(value) is bool:
            return True
        if isinstance(value, Mapping):
            return bool(value) and all(
                isinstance(name, str)
                and bool(name)
                and (
                    type(held) is bool
                    or (
                        type(held) is tuple
                        and len(set(held)) == len(held)
                        and all(_checks_target_name(kind) for kind in held)
                    )
                )
                for name, held in value.items()
            )
        return (
            isinstance(value, tuple)
            and bool(value)
            and all(_checks_target_name(name) for name in value)
            and len(set(value)) == len(value)
        )

    def _unusable(self, cls: type, problem: str) -> ConfigurationError:
        return ConfigurationError(
            f"{_component_name(cls)}.requires_uncertainty "
            f"{problem}; use True, False, a "
            "non-empty tuple of distinct kinds, or a mapping from quantity names",
            code="unknown_declared_value",
        )

    def check(self, cls: type, value: Any) -> None:
        if type(value) is bool:
            return
        if not self.accepts(value):
            raise self._unusable(cls, f"is {value!r}")
        accepted = _declaration_value(cls, "accepts")
        quantities_value = _declaration_value(cls, "quantities")
        if isinstance(accepted, Mapping):
            allowed = {
                kind
                for kinds in accepted.values()
                if isinstance(kinds, tuple)
                for kind in kinds
            }
            allowed_quantities = set(accepted)
        elif isinstance(accepted, tuple):
            allowed = set(accepted)
            allowed_quantities = (
                set(quantities_value)
                if isinstance(quantities_value, tuple)
                else {"objective"}
            )
        else:
            allowed = set()
            allowed_quantities = (
                set(quantities_value)
                if isinstance(quantities_value, tuple)
                else {"objective"}
            )
        named: list[str] = []
        if isinstance(value, Mapping):
            for name, held in value.items():
                if name not in allowed_quantities:
                    named.append(name)
                if isinstance(held, tuple):
                    named.extend(kind for kind in held if kind not in allowed)
        elif isinstance(value, tuple):
            named.extend(kind for kind in value if kind not in allowed)
        if named:
            names = ", ".join(repr(name) for name in dict.fromkeys(named))
            raise self._unusable(
                cls, f"names {names} that accepts does not allow ({value!r})"
            )


def _effective_raw_declaration(cls: type, name: str) -> Any:
    """Return the nearest raw declaration value, ignoring Declared sentinels."""
    for base in cls.__mro__:
        if name in vars(base):
            value = vars(base)[name]
            if isinstance(value, Declared):
                return None
            return value
    return None


def _computed_value(value: Any) -> bool:
    return isinstance(value, (property, cached_property))


def _validate_quantities_value(cls: type, value: Any) -> None:
    if _computed_value(value):
        return
    if (
        type(value) is not tuple
        or not value
        or len(set(value)) != len(value)
        or any(not isinstance(name, str) or not name for name in value)
    ):
        raise ConfigurationError(
            f"{_component_name(cls)}.quantities must be a non-empty tuple of distinct "
            f"strings, or a property, not {value!r}",
            code="unknown_declared_value",
        )


def _validate_effective_acquisitions(cls: type) -> None:
    accepted = _effective_raw_declaration(cls, "accepts")
    quantities_value = _effective_raw_declaration(cls, "quantities")
    if _computed_value(quantities_value):
        return
    if quantities_value is not None:
        _validate_quantities_value(cls, quantities_value)
    if isinstance(accepted, Mapping):
        if isinstance(quantities_value, tuple) and set(accepted) != set(
            quantities_value
        ):
            raise ConfigurationError(
                f"{_component_name(cls)}.accepts "
                f"names quantities {sorted(accepted)}, but "
                f"quantities is {quantities_value!r}",
                code="unknown_declared_value",
            )
    elif (
        isinstance(accepted, tuple)
        and isinstance(quantities_value, tuple)
        and len(quantities_value) > 1
    ):
        raise ConfigurationError(
            f"{_component_name(cls)}.quantities "
            f"names {quantities_value!r}; with more than "
            "one quantity, accepts must map each quantity to its kinds",
            code="unknown_declared_value",
        )
    if (
        accepted is not None
        and not isinstance(accepted, Declared)
        and not _computed_value(accepted)
    ):
        _ACCEPTS.check(cls, accepted)
    requirement = _effective_raw_declaration(cls, "requires_uncertainty")
    if requirement is not None and not _computed_value(requirement):
        _REQUIRES_UNCERTAINTY.check(cls, requirement)


def _validate_declaration_assignment(cls: type, name: str, value: Any) -> None:
    """Validate a declaration assigned after class creation."""
    if name in ("reads_targets", "channel"):
        raise ConfigurationError(
            f"{_component_name(cls)} cannot assign the retired acquisition attribute "
            f"{name!r}; use accepts = (kinds...) and quantities = (names...)",
            code="unknown_declared_value",
        )
    if name == "quantities":
        _validate_quantities_value(cls, value)
        accepted = _effective_raw_declaration(cls, "accepts")
        if _computed_value(value):
            return
        if isinstance(accepted, Mapping):
            if set(accepted) != set(value):
                raise ConfigurationError(
                    f"{_component_name(cls)}.accepts "
                    f"names quantities {sorted(accepted)}, "
                    f"but quantities is {value!r}",
                    code="unknown_declared_value",
                )
        elif isinstance(accepted, tuple) and len(value) > 1:
            raise ConfigurationError(
                f"{_component_name(cls)}.quantities "
                f"names {value!r}; with more than one "
                "quantity, accepts must map each quantity to its kinds",
                code="unknown_declared_value",
            )
    elif name == "accepts":
        if not isinstance(value, Declared) and not _computed_value(value):
            _ACCEPTS.check(cls, value)
            quantities_value = _effective_raw_declaration(cls, "quantities")
            if isinstance(value, Mapping) and isinstance(quantities_value, tuple):
                if set(value) != set(quantities_value):
                    raise ConfigurationError(
                        f"{_component_name(cls)}.accepts "
                        f"names quantities {sorted(value)}, "
                        f"but quantities is {quantities_value!r}",
                        code="unknown_declared_value",
                    )
            elif (
                isinstance(value, tuple)
                and isinstance(quantities_value, tuple)
                and len(quantities_value) > 1
            ):
                raise ConfigurationError(
                    f"{_component_name(cls)}.quantities "
                    f"names {quantities_value!r}; with "
                    "more than one quantity, accepts must map each quantity to "
                    "its kinds",
                    code="unknown_declared_value",
                )
    elif name == "requires_uncertainty":
        if not isinstance(value, Declared) and not _computed_value(value):
            _REQUIRES_UNCERTAINTY.check(cls, value)


_ACCEPTS = _Accepts(
    _KIND_NAMES,
    about=("evaluate", "score"),
    meaning="which kinds of predictions it can handle",
    several=True,
    by_quantity=True,
)
_REQUIRES_UNCERTAINTY = _RequiresUncertainty()


class AcquisitionFunction(_Directed, Component):
    """
    Abstract base class for acquisition functions (infill criteria).

    An acquisition function converts a SurrogatePrediction (and/or the
    Archive) into a scalar score per candidate, which is used to rank
    candidates for true evaluation. It is completely decoupled from
    Surrogate/SurrogateManager: it knows nothing about how predictions are
    generated.

    Attributes
    ----------
    direction : np.ndarray or None
        Per-objective direction (+1 = maximize, -1 = minimize), read-only: the
        ``direction`` passed to the current call, else +1 per output while labels
        or ranks are scored, else the direction of the problem being solved.
        None, outside a run, minimizes every objective.
    accepts : tuple of str or mapping
        The kinds of prediction values the scoring can handle: ``"objective"``
        for objective values, ``"score"`` for labels or ranks, and
        ``"constraint"`` for constraint values, or a mapping from prediction
        quantity names to such tuples. There is no default: a class that
        defines ``evaluate()`` or ``score()`` states it.
    quantities : tuple of str
        Prediction quantity names the scoring reads; ``("objective",)`` by
        default. When several are named, ``accepts`` maps each quantity to the
        kinds it handles.
    requires_uncertainty : bool, tuple of str, or mapping
        Whether the scoring needs uncertainty estimates.
    direction_sensitive : bool
        Whether scoring reads ``direction``. Only then is the length of a
        direction passed to a call checked.
    """

    accepts: tuple[str, ...] | Mapping[str, tuple[str, ...]] = cast(Any, _ACCEPTS)
    quantities: tuple[str, ...] = cast(Any, ("objective",))
    requires_uncertainty: bool | tuple[str, ...] = cast(Any, _REQUIRES_UNCERTAINTY)

    direction_sensitive: bool = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        retired: list[str] = []
        if "reads" in vars(cls):
            declared_reads = vars(cls)["reads"]
            dotted = isinstance(declared_reads, property) or (
                type(declared_reads) is tuple
                and all(
                    type(name) is str and name.count(".") == 1
                    for name in declared_reads
                )
                and declared_reads != ()
            )
            if not dotted and declared_reads != ():
                retired.append("reads")
        for name in ("reads_targets", "channel"):
            if name in vars(cls):
                retired.append(name)
        if retired:
            names = ", ".join(repr(name) for name in retired)
            raise ConfigurationError(
                f"{_component_name(cls)} declares the retired acquisition attribute(s) "
                f"{names}; use accepts = (kinds...) and quantities = (names...) on "
                "the class",
                code="unknown_declared_value",
            )
        _validate_effective_acquisitions(cls)

    # Whether the reference is taken from the objectives in the archive.
    _compares_with_objectives: bool = False

    # Whether ``weights`` holds the importance of each objective.
    _weighs_objectives: bool = False

    def _current_direction(self) -> Any:
        passed = _passed_to(self)
        if passed is not None:
            return passed
        scoring = _SCORING.get()
        for reader, kind, n_output in () if scoring is None else scoring[1]:
            if (
                reader is self
                and kind == _SCORE_TARGET
                and _reads_kind(self, _SCORE_TARGET)
            ):
                return np.ones(n_output)
        return _unpassed_direction(self)

    def _direction_columns(
        self, method: str, arguments: Mapping[str, Any]
    ) -> int | None:
        if not self.direction_sensitive:
            return None
        if method == "prepare":
            # A direction that a running acquisition hands on was checked there.
            if any(
                call.direction is arguments["direction"]
                and isinstance(call.component, AcquisitionFunction)
                for call in _running_calls()
            ):
                return None
            return _objective_columns(arguments["archive"])
        prediction = arguments["prediction"]
        if prediction is None:
            return _objective_columns(arguments["archive"])
        name = _quantity_read(self)
        if name != getattr(prediction, "_main", "objective"):
            return None
        quantity = getattr(prediction, "quantities", {}).get(name)
        return None if quantity is None else quantity.value.shape[1]

    def prepare(
        self,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        direction: np.ndarray | None = None,
    ) -> Any:
        """
        Compute a generation-scoped reference value shared across ``evaluate()`` calls.

        Concrete hook returning ``None`` by default. :class:`PointwiseAcquisition`
        overrides it with the ``compute_reference()`` behavior; archive-only
        acquisitions need not override it.

        Parameters
        ----------
        archive : Archive
            Archive of evaluated solutions.
        rng : numpy.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the component.
        direction : np.ndarray or None, optional
            Per-objective direction (+1 = maximize, -1 = minimize) for this
            call, also for labels and ranks. ``None`` uses ``self.direction``.
            Pass the same one to ``prepare()`` and ``evaluate()``.

        Returns
        -------
        Any
            A prepared reference value, passed to ``evaluate(..., prepared=...)``.
        """
        return None

    @abstractmethod
    def evaluate(
        self,
        candidates_x: np.ndarray,
        prediction: SurrogatePrediction | None,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        prepared: Any = _UNSET,
        direction: np.ndarray | None = None,
    ) -> AcquisitionResult:
        """
        Compute acquisition scores for a set of candidates.

        Parameters
        ----------
        candidates_x : np.ndarray
            Candidate design vectors. shape: (n_candidates, dim).
        prediction : SurrogatePrediction or None
            Surrogate predictions for ``candidates_x``, or ``None`` for an
            archive-only acquisition that needs no prediction.
        archive : Archive
            Archive of evaluated solutions.
        rng : numpy.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the component.
        prepared : Any, optional
            A previously computed reference value, as returned by
            ``prepare()``. The default sentinel ``_UNSET`` means "compute
            it now via ``prepare(archive, rng=rng)``"; an
            explicit ``None`` is a valid prepared value in its own right and
            skips ``prepare()``.
        direction : np.ndarray or None, optional
            Per-objective direction (+1 = maximize, -1 = minimize) for this
            call, also for labels and ranks. ``None`` uses ``self.direction``.
            Pass the same one to ``prepare()`` and ``evaluate()``.

        Returns
        -------
        AcquisitionResult
            ``scores`` is an owned ``(n_candidates,)`` float64 array; higher
            is better.
        """
        ...


register_role(
    AcquisitionFunction,
    Role(
        name="acquisition",
        methods=(
            RoleMethod(
                name="prepare",
                parameters=(
                    ParameterSpec("archive"),
                    ParameterSpec("rng", default=None),
                    ParameterSpec(
                        "direction", kind=ParameterKind.KEYWORD_ONLY, default=None
                    ),
                ),
                returns="a reference value passed to evaluate",
            ),
            RoleMethod(
                name="evaluate",
                parameters=(
                    ParameterSpec("candidates_x"),
                    ParameterSpec("prediction"),
                    ParameterSpec("archive"),
                    ParameterSpec("rng", default=None),
                    ParameterSpec(
                        "prepared", kind=ParameterKind.KEYWORD_ONLY, default=None
                    ),
                    ParameterSpec(
                        "direction", kind=ParameterKind.KEYWORD_ONLY, default=None
                    ),
                ),
                returns="one acquisition score per candidate",
            ),
        ),
    ),
)


class PointwiseAcquisition(AcquisitionFunction):
    """
    Base for acquisitions using the existing ``compute_reference()``/``score()`` split.

    Concrete subclasses implement ``compute_reference()`` (once per prepared
    reference) and ``score()`` (per candidate batch, given that reference).
    """

    # The evaluate() below is the same for all, so that score() is described.
    accepts = cast(Any, _ACCEPTS)
    requires_uncertainty = cast(Any, _REQUIRES_UNCERTAINTY)

    @abstractmethod
    def compute_reference(
        self,
        archive: Archive,
        rng: np.random.Generator | None = None,
    ) -> Any:
        """
        Compute the reference value required by this acquisition function.

        Each acquisition function derives its appropriate reference from the
        archive. If ``self.reference`` is set (injected externally at
        construction or later), implementations should return it instead of
        computing from the archive, allowing users to supply domain
        knowledge or a fixed reference point.

        Parameters
        ----------
        archive : Archive
            Archive of evaluated solutions.
        rng : numpy.random.Generator or None, optional
            Random number generator. ``prepare()`` always passes one: its own
            ``rng`` argument, or else the generator the run bound to the
            component. A direct call without ``rng`` follows the
            implementation's own fallback, such as a constructor ``rng``.
            Implementations that draw random numbers should use this argument
            whenever it is given.

        Returns
        -------
        Any
            Reference value passed to ``score``. Return ``None`` if this
            acquisition function does not use a reference.
        """
        ...

    @abstractmethod
    def score(
        self,
        prediction: SurrogatePrediction,
        reference: Any,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Compute acquisition scores for a set of candidates.

        Parameters
        ----------
        prediction : SurrogatePrediction
            Predictions from a surrogate model.
        reference : Any
            Reference value produced by ``compute_reference``.
        rng : numpy.random.Generator or None, optional
            Random number generator. ``evaluate()`` always passes one: its own
            ``rng`` argument, or else the generator the run bound to the
            component. A direct call without ``rng`` follows the
            implementation's own fallback, such as a constructor ``rng``.

        Returns
        -------
        np.ndarray
            Acquisition scores. shape: (n_samples,)
            Higher scores indicate more promising candidates.
        """
        ...

    def prepare(
        self,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        direction: np.ndarray | None = None,
    ) -> Any:
        """
        Delegate to ``compute_reference()`` with a resolved generator.

        An ``rng`` argument is used as given. ``None`` takes the generator the
        run bound to the component, and raises ``ConfigurationError`` (code
        ``component_unbound``) when no run bound it.
        """
        return self.compute_reference(archive, rng=_operator_rng(self, rng))

    def evaluate(
        self,
        candidates_x: np.ndarray,
        prediction: SurrogatePrediction | None,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        prepared: Any = _UNSET,
        direction: np.ndarray | None = None,
    ) -> AcquisitionResult:
        """
        Reject ``prediction is None``, resolve the reference, then ``score()``.

        An ``rng`` argument is used as given. ``None`` takes the generator the
        run bound to the component, and raises ``ConfigurationError`` (code
        ``component_unbound``) when no run bound it.

        See :meth:`AcquisitionFunction.evaluate` for the shared parameter
        contract, including the ``_UNSET`` vs. explicit ``prepared=None``
        distinction.
        """
        if len(candidates_x) == 0:
            return AcquisitionResult(scores=np.empty(0, dtype=np.float64))
        if prediction is None:
            raise TypeError(f"{_component_name(self)} requires a prediction, got None")
        rng = _operator_rng(self, rng)
        prediction = _scoring_view(self, prediction, direction)
        with _reading(self, prediction):
            reference = (
                self.prepare(archive, rng=rng) if prepared is _UNSET else prepared
            )
            scores = self.score(prediction, reference, rng=rng)
        scores = np.array(scores, dtype=np.float64, order="C", copy=True)
        if scores.shape != (len(candidates_x),):
            raise ValidationError(
                f"{_component_name(self)}.score() returned shape {scores.shape}, "
                f"expected ({len(candidates_x)},)"
            )
        return AcquisitionResult(scores=scores)


class Composite(AcquisitionFunction):
    """
    Combine per-quantity acquisition scores from a multi-quantity prediction.

    Pairs with :class:`~saealib.surrogate.manager.Composite`
    The manager only composes predictions (one named ``PredictedQuantity`` per
    sub-manager); this acquisition composes the
    *scores*. It never stores or invokes a ``SurrogateManager`` -- it only
    projects each configured quantity out of an already-produced
    ``SurrogatePrediction`` (via :meth:`SurrogatePrediction.select_quantity`)
    and hands it to that quantity's child ``AcquisitionFunction``.

    Parameters
    ----------
    acquisitions : dict[str, AcquisitionFunction]
        Maps a prediction quantity name to the acquisition function that
        scores it. Must be non-empty. Insertion order is the deterministic
        order of the score arrays passed to ``combine_fn``.
    combine_fn : callable(list[np.ndarray]) -> np.ndarray
        Accepts a list of score arrays (each shape ``(n_candidates,)``, in
        ``acquisitions`` insertion order) and returns a single combined score
        array of the same shape. Use
        :func:`~saealib.surrogate.manager.product_combine` for element-wise
        product (e.g. EI x PoF) or
        :func:`~saealib.surrogate.manager.rank_weighted_combine` for a
        rank-normalised weighted average.
    """

    def __init__(
        self,
        acquisitions: dict[str, AcquisitionFunction],
        combine_fn: Callable[[list[np.ndarray]], np.ndarray],
    ):
        if not acquisitions:
            raise ValidationError(
                "acquisition.Composite requires at least one acquisition."
            )
        self.acquisitions = acquisitions
        self.combine_fn = combine_fn

    @property
    def quantities(self) -> tuple[str, ...]:  # ty: ignore[incompatible-property-override]
        """The prediction quantity names of the parts of this composite."""
        return tuple(self.acquisitions)

    @property
    def accepts(self) -> Mapping[str, tuple[str, ...]]:  # ty: ignore[incompatible-property-override]
        """The kinds each part accepts from the quantity of its name."""
        found: dict[str, tuple[str, ...]] = {}
        for name, part in self.acquisitions.items():
            kinds = _accepts(part, _quantity_read(part))
            if kinds is None:
                kinds = ()
            found[name] = kinds
        return found

    @property
    def requires_uncertainty(self) -> bool | tuple[str, ...]:  # ty: ignore[incompatible-property-override]
        """Whether at least one part needs uncertainty estimates."""
        held = [part.requires_uncertainty for part in self.acquisitions.values()]
        if any(value is True for value in held):
            return True
        for value in held:
            if isinstance(value, Mapping) and any(
                item is True for item in value.values()
            ):
                return True
        names = tuple(
            dict.fromkeys(
                name
                for value in held
                if isinstance(value, tuple)
                for name in value
                if isinstance(name, str)
            )
        )
        if names:
            return names
        quantity_names = tuple(
            dict.fromkeys(
                f"{quantity}.{name}"
                for value in held
                if isinstance(value, Mapping)
                for quantity, item in value.items()
                if isinstance(item, tuple)
                for name in item
            )
        )
        return quantity_names if quantity_names else False

    def _direction_columns(
        self, method: str, arguments: Mapping[str, Any]
    ) -> int | None:
        if method == "prepare":
            return super()._direction_columns(method, arguments)
        # Each part checks the length against its own quantity.
        return None

    def _passed_on(self) -> dict[str, Any]:
        """Return the direction this call was given, as an argument for the parts.

        An override without ``direction`` does not hand it to ``super()``, so the
        running call counts and not the parameter.
        """
        direction = _passed_to(self)
        return {} if direction is None else {"direction": direction}

    def prepare(
        self,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        direction: np.ndarray | None = None,
    ) -> Any:
        """Prepare every child acquisition; returns ``{name: child_prepared}``."""
        passed = self._passed_on()
        return {
            name: acq.prepare(archive, rng=rng, **passed)
            for name, acq in self.acquisitions.items()
        }

    def evaluate(
        self,
        candidates_x: np.ndarray,
        prediction: SurrogatePrediction | None,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        prepared: Any = _UNSET,
        direction: np.ndarray | None = None,
    ) -> AcquisitionResult:
        """
        Evaluate every configured child acquisition, then ``combine_fn`` the scores.

        See :meth:`AcquisitionFunction.evaluate` for the shared parameter
        contract.

        Raises
        ------
        TypeError
            If ``prediction is None``.
        ValidationError
            If a configured quantity is missing from ``prediction.quantities``,
            a child acquisition returns no scores, a child's or the combined
            result's score shape is not ``(len(candidates_x),)``.
        """
        if len(candidates_x) == 0:
            return AcquisitionResult(scores=np.empty(0, dtype=np.float64))
        if prediction is None:
            raise TypeError(f"{_component_name(self)} requires a prediction, got None")
        n = len(candidates_x)
        projections: dict[str, SurrogatePrediction] = {}
        for name in self.acquisitions:
            if name not in prediction.quantities:
                raise ValidationError(
                    f"acquisition.Composite: missing configured quantity {name!r}"
                )
            projections[name] = prediction.select_quantity(name)
        passed = self._passed_on()
        prepared_map = prepared
        if prepared is _UNSET:
            readers: tuple[_Reader, ...] = ()
            for name, acq in self.acquisitions.items():
                _require_readable(acq, projections[name])
                readers += _readers_of(acq, projections[name])
            with _scoring(None, readers):
                prepared_map = self.prepare(archive, rng=rng, **passed)
        score_list: list[np.ndarray] = []
        for name, acq in self.acquisitions.items():
            projected = projections[name]
            child_prepared = (
                prepared_map[name] if isinstance(prepared_map, dict) else _UNSET
            )
            with _reading(acq, projected):
                result = acq.evaluate(
                    candidates_x,
                    projected,
                    archive,
                    rng=rng,
                    prepared=child_prepared,
                    **passed,
                )
            if result.scores is None:
                raise ValidationError(
                    f"acquisition.Composite: acquisition {name!r} returned no scores"
                )
            if result.scores.shape != (n,):
                raise ValidationError(
                    f"acquisition.Composite: acquisition {name!r} returned scores of "
                    f"shape {result.scores.shape}, expected ({n},)"
                )
            score_list.append(result.scores)
        combined = np.array(self.combine_fn(score_list), dtype=np.float64, copy=True)
        if combined.shape != (n,):
            raise ValidationError(
                f"acquisition.Composite: combine_fn returned shape {combined.shape}, "
                f"expected ({n},)"
            )
        return AcquisitionResult(scores=combined)


def _hands_on_quantities(acquisition: Any) -> bool:
    """Return whether each part of ``acquisition`` gets the quantity of its name."""
    return (
        isinstance(acquisition, Composite)
        and type(acquisition).evaluate is Composite.evaluate
        and isinstance(acquisition.acquisitions, Mapping)
    )


_publish_public_module("saealib", [AcquisitionResult])

_publish_public_module(
    "saealib.acquisition",
    [
        AcquisitionFunction,
        Composite,
        PointwiseAcquisition,
    ],
)


def __getattr__(name: str) -> object:
    if name == "__path__":
        return []
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
