"""Decision rules consulted once per committed step.

A controller returns :class:`~saealib.execution.commit.ReplaceComponent` and
:class:`~saealib.execution.commit.SetParameter` commands.  The runtime applies
them at the commit point of the step, in registration order, so a controller
never touches the plan, the binding version, or the state counters itself.
Command positions are the positions of the run's component tree, such as
``"strategy.algorithm"``.

A controller keeps its own state in its attributes.  ``decide`` is called once
per committed step, and a retried step does not call it again.  While ``decide``
runs, and while the commands it returns are read, ``self.rng`` is the random
generator the run derives from its seed and the controller's registration
position.  A surrogate accuracy reported by a component is read from
``state.surrogate_accuracy``, a read-only mapping from the component's position
to its last accuracy.

Supported
---------
Registering controllers with ``Runtime.add_controller`` and having each one
decide once per committed step in registration order for plans run
synchronously or asynchronously.  A controller replaces a component position
(:class:`~saealib.execution.commit.ReplaceComponent`, including a transition)
or writes one parameter value (:class:`~saealib.execution.commit.SetParameter`).
The helpers in this module and :class:`EpsilonSchedule` cover the accuracy
threshold, smoothing, stagnation and schedule rules.

Extensible toward
-----------------
Saving controller state in a checkpoint, events and History entries for a
controller decision, propagating a controller to inner optimizations, and a
controller whose ``decide`` runs while evaluations are still in flight.

Out of scope
------------
A relative epsilon specification (it needs a statistic of the initial
constraint violation that is not decided), renaming ``eps_cv``, changing what
``Result`` treats as feasible, and a controller that requests an evaluation,
a checkpoint, or termination: a controller changes components and parameter
values only.
"""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from saealib._argument_checks import (
    _non_negative_int,
    _positive_probability,
    _probability,
)
from saealib._component_names import _component_name
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.commit import ReplaceComponent, SetParameter

if TYPE_CHECKING:
    from saealib.execution.observation import OptimizationState

__all__ = [
    "Controller",
    "EpsilonSchedule",
    "FixedSchedule",
    "ParameterSchedule",
    "Smoothed",
    "Stagnation",
    "Threshold",
]

_MISSING = object()

_STREAM: ContextVar[Any] = ContextVar("saealib_controller_stream", default=None)


@contextmanager
def _drawing(stream: Any) -> Generator[None]:
    """Give controllers the stream of the run that consults them."""
    token = _STREAM.set(stream)
    try:
        yield
    finally:
        _STREAM.reset(token)


class Controller(ABC):
    """One decision rule a run consults at every committed step.

    A controller is called once per committed step at the commit point, before
    the binding difference is read, and returns the commands the runtime
    applies there.  A step that fails and is retried does not call ``decide``
    again.

    Mutable controller state belongs to the controller instance.  A controller
    is never part of the plan.

    Notes
    -----
    A controller is not a plan node and declares no contract.  Register it
    with ``Runtime.add_controller``.  What the framework supports today, what
    the seam is meant to allow later, and what a controller cannot do are
    stated in the module documentation.

    ``self.rng`` is available inside ``decide`` and while the returned commands
    are read; reading it outside a run's call of ``decide`` raises
    ``ConfigurationError`` with the code ``component_unbound``, and assigning or
    defining ``rng`` raises ``ConfigurationError`` with the code
    ``reserved_attribute``.  The stream belongs to the run's call of ``decide``,
    not to the controller object, so a controller that calls the ``decide`` of
    another controller shares its stream with it.  The run derives one stream
    per controller from its seed and the controller's registration position and
    keeps the generator, so the controller does not store it and adding a
    controller does not change component streams.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.rng is not Controller.rng:
            raise ConfigurationError(
                f"{_component_name(cls)} defines rng; a run provides every controller "
                "its random stream inside decide()",
                code="reserved_attribute",
            )

    @property
    def rng(self) -> Any:
        """Return the generator of the run consulting this controller."""
        stream = _STREAM.get()
        if stream is None:
            raise ConfigurationError(
                f"{_component_name(self)}.rng is available only while a run "
                "calls decide()",
                code="component_unbound",
            )
        return stream

    @rng.setter
    def rng(self, value: Any) -> None:
        raise ConfigurationError(
            f"{_component_name(self)} cannot assign 'rng': a run gives every "
            "controller its random stream",
            code="reserved_attribute",
        )

    @rng.deleter
    def rng(self) -> None:
        raise ConfigurationError(
            f"{_component_name(self)} cannot delete 'rng': a run gives every "
            "controller its random stream",
            code="reserved_attribute",
        )

    @abstractmethod
    def decide(
        self, state: OptimizationState
    ) -> Sequence[SetParameter | ReplaceComponent]:
        """Return the commands this step applies.

        Parameters
        ----------
        state : OptimizationState
            The observation published before this step.

        Returns
        -------
        Sequence[SetParameter | ReplaceComponent]
            Replacements and parameter writes to apply at this commit point.
        """


def _metric_from_accuracy(accuracy: Any, metric: str) -> float:
    """Return one accuracy metric from a reported accuracy, or ``nan``."""
    if accuracy is None:
        return math.nan
    metrics = getattr(accuracy, "metrics", None)
    if not isinstance(metrics, Mapping):
        metrics = accuracy if isinstance(accuracy, Mapping) else None
    if not isinstance(metrics, Mapping):
        return math.nan
    value = metrics.get(metric, _MISSING)
    if value is _MISSING or value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _require_known_metric(accuracy: Any, metric: str, owner: str) -> None:
    """Refuse a metric name that a reported accuracy does not hold."""
    metrics = getattr(accuracy, "metrics", accuracy)
    if isinstance(metrics, Mapping) and metrics and metric not in metrics:
        raise ValidationError(
            f"{owner}: the surrogate accuracy has no metric {metric!r}; it reports "
            f"{', '.join(repr(name) for name in metrics)}"
        )


def _error_from_metric(value: float, metric: str) -> float:
    """Map an accuracy metric to an error in ``[0, 1]``."""
    if metric in ("spearman", "r2"):
        return 0.5 * (1.0 - float(value))
    return float(max(0.0, min(1.0, value)))


class EpsilonSchedule(Controller):
    """Write the comparator's constraint relaxation from a generation schedule.

    The controller returns
    ``SetParameter("comparator.constraint_rule", "eps_cv", schedule(gen))`` at
    every commit point, where ``gen`` is the generation in the observation
    published before the step, so the selection of a step uses ``schedule(gen)``.
    A generation-based strategy advances ``gen`` by more than one per step, and
    the schedule follows that counter.

    Parameters
    ----------
    schedule : Callable[[int], float]
        Maps a generation index to the search-time relaxation.

    Notes
    -----
    The value is not part of any contract, so writing it changes neither the
    plan nor the binding version, and a pending asynchronous evaluation does
    not delay it.

    This controller moves the search-side relaxation of the comparator's
    constraint rule only; the rule must declare ``eps_cv``.  The problem's
    constraint definitions and the Pareto archive keep their own thresholds.
    """

    def __init__(self, schedule: Callable[[int], float]) -> None:
        if not callable(schedule):
            raise ValidationError(
                "controller.EpsilonSchedule requires a callable schedule"
            )
        self.schedule = schedule

    def decide(
        self, state: OptimizationState
    ) -> Sequence[SetParameter | ReplaceComponent]:
        """Return the relaxation the step starts with."""
        return (
            SetParameter(
                position="comparator.constraint_rule",
                name="eps_cv",
                value=float(self.schedule(state.gen)),
            ),
        )


class ParameterSchedule(Controller):
    """Write a scheduled value to one runtime parameter at every commit point.

    Parameters
    ----------
    position : str or Position
        Position of the component that holds the parameter.
    name : str
        Runtime parameter name the command writes.
    schedule : callable
        Value rule.  When ``max_fe`` is given, it receives the used share of
        that evaluation limit in ``[0, 1]`` (``state.fe / max_fe``).  Without
        ``max_fe`` it receives the published observation ``state`` directly.
    max_fe : int or float or None, optional
        Evaluation limit the schedule ratio is measured against.  ``None``
        passes the state itself to ``schedule``.
    value : callable or None, optional
        Alias for ``schedule`` when it is passed by keyword.
    """

    def __init__(
        self,
        position: Any,
        name: str,
        schedule: Callable[..., Any] | None = None,
        max_fe: int | float | None = None,
        *,
        value: Callable[..., Any] | None = None,
    ) -> None:
        if schedule is None:
            schedule = value
        elif value is not None:
            raise ValidationError(
                "controller.ParameterSchedule "
                "takes one callable, not both schedule and value"
            )
        if not callable(schedule):
            raise ValidationError(
                "controller.ParameterSchedule requires a callable schedule"
            )
        if not isinstance(name, str) or not name:
            raise ValidationError(
                "controller.ParameterSchedule requires a non-empty name"
            )
        if max_fe is not None:
            if isinstance(max_fe, bool) or not isinstance(max_fe, (int, float)):
                raise ValidationError(
                    "controller.ParameterSchedule "
                    "max_fe must be a positive finite number"
                )
            if not math.isfinite(float(max_fe)) or float(max_fe) <= 0.0:
                raise ValidationError(
                    "controller.ParameterSchedule "
                    "max_fe must be a positive finite number"
                )
        self.position = position
        self.name = name
        self.schedule = schedule
        self.max_fe = max_fe

    def decide(
        self, state: OptimizationState
    ) -> Sequence[SetParameter | ReplaceComponent]:
        """Return the scheduled write for the current observation."""
        if self.max_fe is None:
            written = self.schedule(state)
        else:
            ratio = min(1.0, float(state.fe) / float(self.max_fe))
            written = self.schedule(ratio)
        return (SetParameter(self.position, self.name, written),)


class FixedSchedule(Controller):
    """Emit a fixed command sequence at chosen steps or generations.

    Parameters
    ----------
    schedule : Mapping[int, Sequence[SetParameter | ReplaceComponent]]
        Commands keyed by the step value (or by the generation when ``key`` is
        ``"gen"``).  A value that has no entry emits nothing.
    key : {"step", "gen"}, optional
        Counter the schedule is keyed by. Default: ``"step"``.  A
        generation-based strategy advances ``gen`` by more than one per step,
        so keying by ``"gen"`` skips entries in that flow.

    Notes
    -----
    ``decide`` never advances the counters it reads, so a schedule keyed by
    ``gen`` in a flow that skips generations simply fires fewer times.
    """

    def __init__(
        self,
        schedule: Mapping[int, Sequence[SetParameter | ReplaceComponent]],
        key: str = "step",
    ) -> None:
        if key not in {"step", "gen"}:
            raise ValidationError(
                "controller.FixedSchedule key must be 'step' or 'gen'"
            )
        self.schedule = dict(schedule)
        self.key = key

    def decide(
        self, state: OptimizationState
    ) -> Sequence[SetParameter | ReplaceComponent]:
        """Return the commands scheduled for the current counter value."""
        index = state.step if self.key == "step" else state.gen
        return tuple(self.schedule.get(index, ()))


class Threshold(Controller):
    """Replace a component when an accuracy metric crosses a threshold.

    The levels are ``(lower_bound, component)`` pairs in ascending order: the
    component of the highest bound that does not exceed the metric is written
    to ``position``.  A missing or non-finite metric selects the first level,
    so the first entry is the fallback.  Two entries give a binary switch,
    three entries give a three-way split.

    Parameters
    ----------
    position : str
        Position of the component to replace, for example
        ``"strategy.surrogate_manager"`` or ``"strategy"``.
    levels : Sequence[tuple[float, object]]
        Ascending ``(lower_bound, component)`` pairs.
    metric : str, optional
        Metric key inside the reported accuracy. Default: ``"spearman"``.
    source : str, optional
        Position of the component whose accuracy is read from
        ``state.surrogate_accuracy``. Default: ``"strategy.surrogate_manager"``.

    Notes
    -----
    The accuracy the observation reports comes from the latest fit before the
    step, so a threshold never sees the accuracy of the step it affects.
    Selecting the component that is already bound publishes nothing.
    """

    def __init__(
        self,
        position: str,
        levels: Sequence[tuple[float, object]],
        metric: str = "spearman",
        source: str = "strategy.surrogate_manager",
    ) -> None:
        if not levels:
            raise ValidationError("controller.Threshold levels must not be empty")
        bounds = [float(bound) for bound, _ in levels]
        if any(later <= earlier for earlier, later in itertools.pairwise(bounds)):
            raise ValidationError(
                "controller.Threshold levels must be in ascending order"
            )
        self.position = position
        self.levels = tuple((float(bound), component) for bound, component in levels)
        self.metric = metric
        self.source = source

    def decide(
        self, state: OptimizationState
    ) -> Sequence[SetParameter | ReplaceComponent]:
        """Return the replacement the current accuracy selects."""
        value = _metric_from_accuracy(
            state.surrogate_accuracy.get(self.source), self.metric
        )
        component = self.levels[0][1]
        if math.isfinite(value):
            for bound, candidate in self.levels:
                if value >= bound:
                    component = candidate
        return (ReplaceComponent(position=self.position, component=component),)


class Smoothed(Controller):
    r"""Smooth an accuracy metric and write it to an integer parameter.

    The error is estimated from the metric, exponentially smoothed, and mapped
    linearly to the parameter:

    .. math::

        \\varepsilon_t = (1-r_u)\\varepsilon_{t-1} + r_u\\varepsilon_{new}

        g_m = \\operatorname{round}((1-\\varepsilon_t) g_{m,max})

    For Spearman rho and R2, ``epsilon = 0.5 * (1 - value)``; any other metric
    is clamped to ``[0, 1]``.

    Parameters
    ----------
    position : str, optional
        Position of the component holding the parameter. Default: ``"strategy"``.
    name : str, optional
        Parameter name on that component. Default: ``"gen_ctrl"``.
    gm_max : int, optional
        Upper bound of the written value. Default: ``5``.
    gm_min : int, optional
        Lower bound of the written value. Default: ``0``.
    update_rate : float, optional
        Smoothing rate in ``(0, 1]``. Default: ``0.5``.
    metric : str, optional
        Metric key inside the reported accuracy. Default: ``"spearman"``.
    initial_error : float, optional
        Smoothed error before the first observation. Default: ``0.5``.
    source : str, optional
        Position of the component whose accuracy is read from
        ``state.surrogate_accuracy``. Default: ``"strategy.surrogate_manager"``.

    Notes
    -----
    The smoothed error is kept on the controller instance, so two instances do
    not share their state.  The returned command is a parameter value write:
    it does not republish the bindings or raise the configuration version, and
    the new value reaches the next proposal.  A commit point that runs while
    asynchronous evaluations are in flight follows the trial rules of the run.
    A reported accuracy that does not hold ``metric`` raises
    :class:`~saealib.exceptions.ValidationError`; an accuracy without any
    metric, as a fit on too few rows reports, leaves the smoothed error as it is.
    """

    def __init__(
        self,
        position: str = "strategy",
        name: str = "gen_ctrl",
        gm_max: int = 5,
        gm_min: int = 0,
        update_rate: float = 0.5,
        metric: str = "spearman",
        initial_error: float = 0.5,
        source: str = "strategy.surrogate_manager",
    ) -> None:
        checked_max = _non_negative_int("gm_max", gm_max)
        checked_min = _non_negative_int("gm_min", gm_min)
        if checked_max < checked_min:
            raise ValidationError(
                f"gm_max must be >= gm_min, got {gm_max!r} and {gm_min!r}"
            )
        checked_rate = _positive_probability("update_rate", update_rate)
        checked_error = _probability("initial_error", initial_error)
        self.position = position
        self.name = name
        self.gm_max = checked_max
        self.gm_min = checked_min
        self.update_rate = checked_rate
        self.metric = metric
        self.initial_error = checked_error
        self.source = source
        self.smoothed_error = checked_error

    def decide(
        self, state: OptimizationState
    ) -> Sequence[SetParameter | ReplaceComponent]:
        """Update the smoothed error and write the mapped parameter value."""
        accuracy = state.surrogate_accuracy.get(self.source)
        _require_known_metric(accuracy, self.metric, _component_name(self))
        value = _metric_from_accuracy(accuracy, self.metric)
        smoothed = self.smoothed_error
        if math.isfinite(value):
            smoothed = (1.0 - self.update_rate) * smoothed + self.update_rate * (
                _error_from_metric(value, self.metric)
            )
        self.smoothed_error = smoothed
        written = max(
            self.gm_min, min(self.gm_max, round((1.0 - smoothed) * self.gm_max))
        )
        return (SetParameter(position=self.position, name=self.name, value=written),)


class Stagnation(Controller):
    """Emit a command sequence once per patience window without improvement.

    Parameters
    ----------
    patience : int
        Number of steps without improvement before the commands fire.
    commands : Sequence[SetParameter | ReplaceComponent]
        Commands this controller emits. An empty sequence records progress
        without changing anything.
    measure : Callable[[OptimizationState], float]
        Quality of the current state, where a larger value is better.  The
        measure is required because what counts as progress depends on the
        problem.

    Notes
    -----
    The first decision records the measure without firing.  After that, a
    measure above the recorded best moves the last improvement step to the
    current step, and a window of ``patience`` steps without improvement fires
    the commands and starts a new window.  The progress record is kept on the
    controller instance, so two instances do not share their state.
    """

    def __init__(
        self,
        patience: int,
        commands: Sequence[SetParameter | ReplaceComponent],
        measure: Callable[[OptimizationState], float],
    ) -> None:
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
            raise ValidationError("patience must be a positive integer")
        if not callable(measure):
            raise ValidationError("measure must be callable")
        self.patience = patience
        self.commands = tuple(commands)
        self.measure = measure
        self.best: float | None = None
        self.last_improvement_step: int | None = None

    def decide(
        self, state: OptimizationState
    ) -> Sequence[SetParameter | ReplaceComponent]:
        """Return the commands when the current window has run out."""
        step = state.step
        value = float(self.measure(state))
        if self.best is None or self.last_improvement_step is None:
            self.best = value
            self.last_improvement_step = step
            return ()
        if value > self.best:
            self.best = value
            self.last_improvement_step = step
            return ()
        if step - self.last_improvement_step >= self.patience:
            self.last_improvement_step = step
            return tuple(self.commands)
        return ()
