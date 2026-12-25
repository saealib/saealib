"""
Acquisition function base module.

This module defines the abstract base class for acquisition (infill criterion)
functions used in surrogate-assisted optimization.
"""

from __future__ import annotations

import functools
import types
from abc import abstractmethod
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from saealib._rng import _operator_rng
from saealib.component._declared import Declared
from saealib.component._direction import (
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
from saealib.surrogate._prediction_meaning import (
    _COMPARES,
    _KIND_NAMES,
    _advice,
    _channel_hint,
    _channel_read,
    _mismatch_message,
    _misreading,
    _reads,
)
from saealib.surrogate.prediction import (
    _OBJECTIVE_TARGET,
    _SCORE_TARGET,
    _channel_kind,
    _stored_kind,
)

if TYPE_CHECKING:
    from saealib.execution.driving import Progress
    from saealib.population import Archive
    from saealib.surrogate.prediction import SurrogatePrediction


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

# The acquisitions whose outermost evaluate()/score() call is running.
_ACTIVE: ContextVar[tuple[Any, ...]] = ContextVar(
    "saealib_acquisition_active", default=()
)


def _is_active(acquisition: Any) -> bool:
    """Return whether ``acquisition`` is already inside its outermost call."""
    return any(active is acquisition for active in _ACTIVE.get())


def _refuse_kind(text: str, kind: str, reads: tuple[str, ...], hint: str = "") -> None:
    raise ConfigurationError(
        _mismatch_message(
            text, "the surrogate manager", kind, _advice(kind, reads) + hint, reads
        ),
        code="prediction_kind_mismatch",
    )


def _require_readable(acquisition: Any, prediction: SurrogatePrediction | None) -> None:
    """Refuse a prediction whose values ``acquisition`` would misread."""
    if prediction is None or _hands_on_channels(acquisition):
        return
    name = _channel_read(acquisition)
    if (
        isinstance(acquisition, CompositeAcquisition)
        and name not in acquisition.acquisitions
    ):
        return
    channel = prediction.channels.get(name)
    if channel is None:
        if _reads(acquisition) in (None, ()):
            return
        raise ConfigurationError(
            f"{type(acquisition).__name__} reads prediction channel {name!r}, but "
            f"the prediction has only {sorted(prediction.channels)}. Write "
            "channel = '<name>' in the acquisition function to read another one",
            code="missing_acquisition_channel",
        )
    kind = _stored_kind(channel)
    if kind is None:
        return
    misreading = _misreading(acquisition, kind)
    if misreading is not None:
        _refuse_kind(
            misreading[0],
            kind,
            misreading[1],
            _channel_hint(acquisition, misreading[1]),
        )


def _read_channel_of(
    acquisition: Any, prediction: SurrogatePrediction | None
) -> tuple[str | None, int]:
    """Return the kind and width of the channel ``acquisition`` reads."""
    if prediction is None:
        return None, 0
    channel = prediction.channels.get(_channel_read(acquisition))
    if channel is None:
        return None, 0
    return _channel_kind(channel), channel.value.shape[1]


def _require_comparable(
    acquisition: Any, prediction: SurrogatePrediction | None = None
) -> None:
    """Refuse to compare anything but predicted objectives with the archive.

    Every bundled comparison calls this where it starts, so that a subclass
    calling it through ``super()`` is covered.  Without ``prediction`` the
    prediction that ``acquisition`` is being evaluated on counts.
    """
    if prediction is not None:
        kind, _ = _read_channel_of(acquisition, prediction)
        kind = kind or _OBJECTIVE_TARGET
    else:
        kind = _OBJECTIVE_TARGET
        active = _SCORING.get()
        for reader, read_kind, _ in () if active is None else active[1]:
            if reader is acquisition:
                kind = read_kind
    if kind != _OBJECTIVE_TARGET:
        _refuse_kind(
            f"{type(acquisition).__name__} {_COMPARES}", kind, (_OBJECTIVE_TARGET,)
        )


def _readers_of(
    acquisition: Any, prediction: SurrogatePrediction | None
) -> tuple[_Reader, ...]:
    """Return ``acquisition`` and those inside it unless they read objectives."""
    kind, n_output = _read_channel_of(acquisition, prediction)
    if kind is None or kind == _OBJECTIVE_TARGET:
        return ()
    if _hands_on_channels(acquisition):
        readers: Any = (acquisition,)
    elif isinstance(acquisition, Component):
        readers = build_tree(acquisition).values()
    else:
        readers = (acquisition,)
    return tuple((reader, kind, n_output) for reader in readers)


@contextmanager
def _scoring(prediction: Any, readers: tuple[_Reader, ...]) -> Generator[None]:
    token = _SCORING.set((prediction, readers) if readers else None)
    try:
        yield
    finally:
        _SCORING.reset(token)


def _prediction_view(
    acquisition: Any, prediction: SurrogatePrediction | None
) -> SurrogatePrediction | None:
    """Return the shallow view of ``prediction`` this acquisition reads."""
    if prediction is None:
        return None
    _require_readable(acquisition, prediction)
    with_channel = getattr(prediction, "_with_read_channel", None)
    if callable(with_channel):
        return with_channel(_channel_read(acquisition))
    return prediction


@contextmanager
def _reading(
    acquisition: Any, prediction: SurrogatePrediction | None
) -> Generator[SurrogatePrediction | None]:
    """Give ``acquisition`` the direction and channel of what it reads.

    A score is better when larger, so the direction of the acquisition and of
    the acquisitions inside it is +1 per output while it evaluates one.  The
    yielded shallow view resolves the prediction's value properties through
    the channel the acquisition declares in ``channel``.  Only the outermost
    ``evaluate()`` or ``score()`` call of one acquisition instance decides
    that direction and channel; calls nested inside it keep its decision.
    """
    if _is_active(acquisition):
        yield prediction
        return
    view = _prediction_view(acquisition, prediction)
    token = _ACTIVE.set((*_ACTIVE.get(), acquisition))
    try:
        with _scoring(view, _readers_of(acquisition, view)):
            yield view
    finally:
        _ACTIVE.reset(token)


def _objective_columns(archive: Any) -> int | None:
    f = np.asarray(archive.get_array("f"))
    return f.shape[1] if f.ndim == 2 else None


_READS = Declared(
    _KIND_NAMES,
    about=("evaluate", "score"),
    meaning="which predictions it reads",
    several=True,
)
_REQUIRES_UNCERTAINTY = Declared(
    {
        False: "works without uncertainty estimates",
        True: "needs the standard deviation of its prediction channel",
    },
    about=("evaluate", "score"),
    meaning="whether it needs the standard deviation of its prediction channel",
)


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
    reads : tuple of str
        The kinds of predictions the scoring can read: ``"objective"`` for
        objective values, ``"score"`` for labels or ranks, and ``"constraint"``
        for constraint values. ``()`` reads no prediction. There is no default: a
        class that defines ``evaluate()`` or ``score()`` states it, and a subclass
        that leaves both alone inherits it.
    requires_uncertainty : bool
        Whether the scoring needs uncertainty estimates. Stated like ``reads``.
    channel : str
        Name of the prediction channel the scoring reads.
    direction_sensitive : bool
        Whether scoring reads ``direction``. Only then is the length of a
        direction passed to a call checked.
    """

    reads: tuple[str, ...] = cast(Any, _READS)
    requires_uncertainty: bool = cast(Any, _REQUIRES_UNCERTAINTY)
    channel: str = "objective"

    direction_sensitive: bool = True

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
            if reader is self and kind == _SCORE_TARGET:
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
        channel = getattr(prediction, "channels", {}).get(_channel_read(self))
        return None if channel is None else channel.value.shape[1]

    def prepare(
        self,
        archive: Archive,
        rng: np.random.Generator | None = None,
        *,
        progress: Progress,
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
        progress : Progress
            Counters of the decision being made.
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
        progress: Progress,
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
            it now via ``prepare(archive, rng=rng, progress=progress)``"; an
            explicit ``None`` is a valid prepared value in its own right and
            skips ``prepare()``.
        progress : Progress
            Counters of the decision being made.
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
                    ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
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
                    ParameterSpec("progress", kind=ParameterKind.KEYWORD_ONLY),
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
    reads = cast(Any, _READS)
    requires_uncertainty = cast(Any, _REQUIRES_UNCERTAINTY)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        raw = cls.__dict__.get("score")
        if not isinstance(raw, types.FunctionType) or getattr(
            raw, "_reads_declared_channel", False
        ):
            return

        @functools.wraps(raw)
        def score(self: Any, *args: Any, **options: Any) -> Any:
            if _is_active(self):
                return raw(self, *args, **options)
            if args:
                with _reading(self, args[0]) as prediction:
                    return raw(self, prediction, *args[1:], **options)
            if "prediction" in options:
                forwarded = dict(options)
                prediction = forwarded.pop("prediction")
                with _reading(self, prediction) as view:
                    return raw(self, *args, prediction=view, **forwarded)
            return raw(self, *args, **options)

        setattr(score, "_reads_declared_channel", True)
        setattr(cls, "score", score)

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
        progress: Progress,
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
        progress: Progress,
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
            raise TypeError(f"{type(self).__name__} requires a prediction, got None")
        rng = _operator_rng(self, rng)
        with _reading(self, prediction) as read_prediction:
            reference = (
                self.prepare(archive, rng=rng, progress=progress)
                if prepared is _UNSET
                else prepared
            )
            assert read_prediction is not None
            scores = self.score(read_prediction, reference, rng=rng)
        scores = np.array(scores, dtype=np.float64, order="C", copy=True)
        if scores.shape != (len(candidates_x),):
            raise ValidationError(
                f"{type(self).__name__}.score() returned shape {scores.shape}, "
                f"expected ({len(candidates_x)},)"
            )
        return AcquisitionResult(scores=scores)


class CompositeAcquisition(AcquisitionFunction):
    """
    Combine per-channel acquisition scores from a multi-channel prediction.

    Pairs with :class:`~saealib.surrogate.manager.CompositeSurrogateManager`
    The manager only composes predictions (one named ``PredictionChannel`` per
    sub-manager); this acquisition composes the
    *scores*. It never stores or invokes a ``SurrogateManager`` -- it only
    projects each configured channel out of an already-produced
    ``SurrogatePrediction`` (via :meth:`SurrogatePrediction.select_channel`)
    and hands it to that channel's child ``AcquisitionFunction``.

    Parameters
    ----------
    acquisitions : dict[str, AcquisitionFunction]
        Maps a prediction channel name to the acquisition function that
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
                "CompositeAcquisition requires at least one acquisition."
            )
        self.acquisitions = acquisitions
        self.combine_fn = combine_fn

    @property
    def reads(self) -> tuple[str, ...]:  # ty: ignore[incompatible-property-override]
        """The kinds of predictions that at least one part reads."""
        held = [_reads(part) or () for part in self.acquisitions.values()]
        return tuple(kind for kind in _KIND_NAMES if any(kind in r for r in held))

    @property
    def requires_uncertainty(self) -> bool:  # ty: ignore[incompatible-property-override]
        """Whether at least one part needs uncertainty estimates."""
        return any(
            part.requires_uncertainty is True for part in self.acquisitions.values()
        )

    def _direction_columns(
        self, method: str, arguments: Mapping[str, Any]
    ) -> int | None:
        if method == "prepare":
            return super()._direction_columns(method, arguments)
        # Each part checks the length against its own channel.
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
        progress: Progress,
        direction: np.ndarray | None = None,
    ) -> Any:
        """Prepare every child acquisition; returns ``{name: child_prepared}``."""
        passed = self._passed_on()
        return {
            name: acq.prepare(archive, rng=rng, progress=progress, **passed)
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
        progress: Progress,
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
            If a configured channel is missing from ``prediction.channels``,
            a child acquisition returns no scores, a child's or the combined
            result's score shape is not ``(len(candidates_x),)``.
        """
        if len(candidates_x) == 0:
            return AcquisitionResult(scores=np.empty(0, dtype=np.float64))
        if prediction is None:
            raise TypeError(f"{type(self).__name__} requires a prediction, got None")
        n = len(candidates_x)
        projections: dict[str, SurrogatePrediction] = {}
        for name in self.acquisitions:
            if name not in prediction.channels:
                raise ValidationError(
                    f"CompositeAcquisition: missing configured channel {name!r}"
                )
            projections[name] = prediction.select_channel(name)
        passed = self._passed_on()
        prepared_map = prepared
        if prepared is _UNSET:
            readers: tuple[_Reader, ...] = ()
            for name, acq in self.acquisitions.items():
                _require_readable(acq, projections[name])
                readers += _readers_of(acq, projections[name])
            with _scoring(None, readers):
                prepared_map = self.prepare(
                    archive, rng=rng, progress=progress, **passed
                )
        score_list: list[np.ndarray] = []
        for name, acq in self.acquisitions.items():
            projected = projections[name]
            child_prepared = (
                prepared_map[name] if isinstance(prepared_map, dict) else _UNSET
            )
            with _reading(acq, projected) as read_projected:
                result = acq.evaluate(
                    candidates_x,
                    read_projected,
                    archive,
                    rng=rng,
                    prepared=child_prepared,
                    progress=progress,
                    **passed,
                )
            if result.scores is None:
                raise ValidationError(
                    f"CompositeAcquisition: acquisition {name!r} returned no scores"
                )
            if result.scores.shape != (n,):
                raise ValidationError(
                    f"CompositeAcquisition: acquisition {name!r} returned scores of "
                    f"shape {result.scores.shape}, expected ({n},)"
                )
            score_list.append(result.scores)
        combined = np.array(self.combine_fn(score_list), dtype=np.float64, copy=True)
        if combined.shape != (n,):
            raise ValidationError(
                f"CompositeAcquisition: combine_fn returned shape {combined.shape}, "
                f"expected ({n},)"
            )
        return AcquisitionResult(scores=combined)


def _hands_on_channels(acquisition: Any) -> bool:
    """Return whether each part of ``acquisition`` gets the channel of its name."""
    return (
        isinstance(acquisition, CompositeAcquisition)
        and type(acquisition).evaluate is CompositeAcquisition.evaluate
        and isinstance(acquisition.acquisitions, Mapping)
    )
