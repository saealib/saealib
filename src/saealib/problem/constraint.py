"""Constraint classes and violation aggregation."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ValidationError
from saealib.registry import register

if TYPE_CHECKING:
    pass


def _copy_bound(value: float) -> float:
    """Return a private copy of an array bound, otherwise the bound itself."""
    if isinstance(value, np.ndarray):
        return cast(float, np.array(value, copy=True))
    return value


class InequalityConstraint:
    """
    A single inequality constraint: g(x) <= threshold.

    Parameters
    ----------
    func : callable
        Constraint function g(x). Should return a scalar float.
    threshold : float, optional
        Right-hand side of the constraint g(x) <= threshold. Default: 0.0.
    computed : bool, optional
        When ``True``, a surrogate does not learn this constraint; it is
        evaluated directly for candidates instead. It still needs its own
        ``func`` and does not count toward evaluation requests. Default:
        ``False``.
    """

    def __init__(
        self,
        func: Callable[..., Any],
        threshold: float = 0.0,
        *,
        computed: bool = False,
    ):
        if not isinstance(computed, bool):
            raise ValidationError(f"computed must be True or False, not {computed!r}")
        if computed and not callable(func):
            raise ValidationError(
                "computed=True requires a constraint function; constraints "
                "without their own function cannot be marked computed"
            )
        self.func = func
        self.threshold: float = _copy_bound(threshold)
        self.computed = computed

    def evaluate(self, x: np.ndarray) -> float:
        """Return the raw constraint value g(x)."""
        return float(self.func(x))

    def violation_from_value(self, g: float) -> float:
        """
        Return the violation for an already-evaluated raw value g(x).

        This is the single source of truth for the per-constraint violation
        formula: :meth:`violation`, :meth:`evaluate_with_violation`, and
        :class:`ViolationAggregator` and feasibility checks delegate to it.
        Subclasses (e.g.
        :class:`EqualityConstraint`) override this one method to change how a
        raw value maps to a violation, without re-evaluating ``func``.

        Parameters
        ----------
        g : float
            Raw constraint value g(x).

        Returns
        -------
        float
            Constraint violation: max(0, g - threshold).
        """
        return max(0.0, g - self.threshold)

    def feasible_intervals(self) -> tuple[tuple[float, float], ...]:
        """Return the feasible values of g(x) as closed intervals.

        A constraint of the form ``g(x) <= threshold`` is feasible for
        ``(-inf, threshold)``. Components that need the boundary read the
        intervals here. Override this together with
        :meth:`violation_from_value` when a subclass changes which values are
        feasible.

        Returns
        -------
        tuple of tuple of float
            Disjoint closed intervals ``(lower, upper)`` of feasible g(x).
        """
        return ((-np.inf, float(self.threshold)),)

    def violation(self, x: np.ndarray) -> float:
        """Return constraint violation: max(0, g(x) - threshold)."""
        return self.violation_from_value(self.evaluate(x))

    def evaluate_with_violation(self, x: np.ndarray) -> tuple[float, float]:
        """
        Return the raw value and violation with a single function evaluation.

        Returns
        -------
        g : float
            Raw constraint value g(x).
        cv : float
            Constraint violation: max(0, g(x) - threshold).
        """
        g = self.evaluate(x)
        return g, self.violation_from_value(g)

    def gradient(self, x: np.ndarray) -> np.ndarray | None:
        """
        Return the gradient of g(x) with respect to x, if available.

        Override this in a subclass to enable gradient-based constraint
        repair. The default returns ``None``, signalling that no analytical
        Jacobian is provided.

        Parameters
        ----------
        x : np.ndarray
            The solution at which to evaluate the gradient. shape = (dim, )

        Returns
        -------
        np.ndarray or None
            Gradient vector with shape = (dim, ), or ``None`` when no
            gradient is available.
        """
        return None


class EqualityConstraint(InequalityConstraint):
    """
    A single equality constraint: h(x) = 0, satisfied within a tolerance.

    The violation is ``max(0, |h(x)| - tolerance)``, reusing the inequality
    violation path so that mixed inequality/equality problems aggregate through
    the same violation path. Only :meth:`violation_from_value` is
    overridden; :meth:`violation` and :meth:`evaluate_with_violation` inherit
    the equality behavior automatically.

    Parameters
    ----------
    func : callable
        Constraint function h(x). Should return a scalar float.
    tolerance : float, optional
        Feasibility tolerance for ``|h(x)| <= tolerance``. Default: 1e-4,
        the equality tolerance used by CEC 2006 and pymoo. The tolerance
        decides reported feasibility; an aggregator that needs the raw
        equality residual reads ``g`` instead of changing this tolerance.

    Notes
    -----
    Provide an analytical Jacobian by overriding :meth:`gradient` to return
    ``∇h(x)``; this enables gradient-based repair.
    """

    def __init__(
        self,
        func: Callable[..., Any],
        tolerance: float = 1e-4,
        *,
        computed: bool = False,
    ):
        super().__init__(func, threshold=0.0, computed=computed)
        self.tolerance: float = _copy_bound(tolerance)

    def feasible_intervals(self) -> tuple[tuple[float, float], ...]:
        """Return ``((-tolerance, tolerance),)``.

        Returns
        -------
        tuple of tuple of float
            The closed interval of feasible h(x).
        """
        tolerance = float(self.tolerance)
        return ((-tolerance, tolerance),)

    def violation_from_value(self, g: float) -> float:
        """Return equality violation: max(0, abs(h(x)) - tolerance)."""
        return max(0.0, abs(g) - self.tolerance)


_BUNDLED_DEFINITIONS = (
    (
        InequalityConstraint.violation_from_value,
        InequalityConstraint.feasible_intervals,
    ),
    (EqualityConstraint.violation_from_value, EqualityConstraint.feasible_intervals),
)
_PROBE_STEPS = (1e-6, 1e-3, 1.0, 1e3)
_BASE_PROBES = (-1e6, -1.0, 0.0, 1.0, 1e6)
_GAP_FRACTIONS = (0.25, 0.5, 0.75)


def _missing_intervals_message(cls: type) -> str:
    return (
        f"{_component_name(cls)} overrides violation_from_value() but does not define "
        "feasible_intervals(). Add feasible_intervals() to the class, returning "
        "the feasible values of g(x) as closed intervals:\n\n"
        "    def feasible_intervals(self) -> tuple[tuple[float, float], ...]:\n"
        "        ...\n\n"
        "If violation_from_value() only scales the base violation, return "
        "super().feasible_intervals() instead:\n\n"
        "    def feasible_intervals(self) -> tuple[tuple[float, float], ...]:\n"
        "        return super().feasible_intervals()"
    )


def _feasible_intervals(constraint: Any) -> tuple[tuple[float, float], ...]:
    """Return the checked, ordered feasible intervals of ``constraint``.

    The intervals are validated, and for a class other than a bundled
    definition they are compared with :meth:`violation_from_value` at points
    near and far from each finite end and inside each gap. The comparison
    catches slips; it is not a proof that the two agree everywhere.
    """
    cls = constraint.__class__
    mro = cls.__mro__
    violation_definer = next(
        (base for base in mro if "violation_from_value" in vars(base)), None
    )
    interval_definer = next(
        (base for base in mro if "feasible_intervals" in vars(base)), None
    )
    if interval_definer is None or (
        violation_definer is not None
        and mro.index(violation_definer) < mro.index(interval_definer)
    ):
        raise ValidationError(_missing_intervals_message(cls))

    raw_result = constraint.feasible_intervals()
    try:
        raw_items = tuple(raw_result)
    except TypeError as error:
        raise ValidationError(
            f"{_component_name(cls)}.feasible_intervals() must return a sequence of "
            f"(lower, upper) pairs, not {_component_name(raw_result)}"
        ) from error
    if not raw_items:
        raise ValidationError(
            f"{_component_name(cls)}.feasible_intervals() returned no intervals; the "
            "feasible values must be stated as at least one closed interval"
        )
    checked: list[tuple[float, float]] = []
    for item in raw_items:
        try:
            lower_raw, upper_raw = item
        except (TypeError, ValueError) as error:
            raise ValidationError(
                f"{_component_name(cls)}.feasible_intervals() returned {item!r}; every "
                "entry must be a (lower, upper) pair"
            ) from error
        try:
            lower, upper = float(lower_raw), float(upper_raw)
        except (TypeError, ValueError) as error:
            raise ValidationError(
                f"{_component_name(cls)}.feasible_intervals() returned {item!r}; both "
                "ends must be numbers"
            ) from error
        if math.isnan(lower) or math.isnan(upper):
            raise ValidationError(
                f"{_component_name(cls)}.feasible_intervals() returned NaN in "
                f"({lower}, {upper})"
            )
        if lower > upper:
            raise ValidationError(
                f"{_component_name(cls)}.feasible_intervals() "
                f"returned ({lower}, {upper}) "
                "with lower greater than upper"
            )
        checked.append((lower, upper))
    checked.sort(key=lambda pair: pair[0])
    for first, second in pairwise(checked):
        if second[0] <= first[1]:
            raise ValidationError(
                f"{_component_name(cls)}.feasible_intervals() returned overlapping or "
                f"touching intervals ({first[0]}, {first[1]}) and "
                f"({second[0]}, {second[1]})"
            )
    if (cls.violation_from_value, cls.feasible_intervals) in _BUNDLED_DEFINITIONS:
        return tuple(checked)

    probes: list[float] = []
    seen: set[float] = set()
    finite_ends = sorted(
        {end for pair in checked for end in pair if math.isfinite(end)}
    )
    margins = [(end, _PROBE_STEPS[0] * max(1.0, abs(end))) for end in finite_ends]

    def add_probe(value: float) -> None:
        if not math.isfinite(value) or value in seen:
            return
        if any(abs(value - end) < margin for end, margin in margins):
            return
        seen.add(value)
        probes.append(value)

    for value in _BASE_PROBES:
        add_probe(value)
    for end in finite_ends:
        scale = max(1.0, abs(end))
        for step in _PROBE_STEPS:
            add_probe(end - step * scale)
            add_probe(end + step * scale)
    for first, second in pairwise(checked):
        gap_low, gap_high = first[1], second[0]
        width = gap_high - gap_low
        for fraction in _GAP_FRACTIONS:
            add_probe(gap_low + fraction * width)
    for g in probes:
        zero = constraint.violation_from_value(g) == 0.0
        inside = any(lower <= g <= upper for lower, upper in checked)
        if zero != inside:
            raise ValidationError(
                f"{_component_name(cls)}.violation_from_value({g!r}) and "
                "feasible_intervals() disagree at g="
                f"{g!r}: violation_from_value returns "
                f"{'0' if zero else 'a nonzero value'}, while feasible_intervals() "
                f"says the value is {'feasible' if inside else 'infeasible'}"
            )
    return tuple(checked)


def _constraint_matrix(g: Any, width: int) -> np.ndarray:
    """Return constraint values as a checked ``(rows, width)`` float matrix."""
    try:
        values = np.asarray(g, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValidationError("constraint values must be numeric") from error
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2:
        raise ValidationError("constraint values must have shape (rows, constraints)")
    if values.shape[1] != width:
        raise ValidationError(
            f"constraint values have {values.shape[1]} column(s); the problem has "
            f"{width} constraint(s)"
        )
    return values


def violation_amounts(
    constraints: Sequence[InequalityConstraint],
    g: Any,
) -> np.ndarray:
    """Return the per-constraint violation amount for every row of ``g``."""
    values = _constraint_matrix(g, len(constraints))
    out = np.zeros((values.shape[0], len(constraints)), dtype=float)
    for column, constraint in enumerate(constraints):
        column_values = values[:, column]
        violation = constraint.__class__.violation_from_value
        if violation is EqualityConstraint.violation_from_value:
            out[:, column] = np.fmax(
                0.0, np.abs(column_values) - float(constraint.tolerance)
            )
        elif violation is InequalityConstraint.violation_from_value:
            out[:, column] = np.fmax(0.0, column_values - float(constraint.threshold))
        else:
            for row in range(values.shape[0]):
                out[row, column] = float(
                    constraint.violation_from_value(float(column_values[row]))
                )
    return out


def _feasible_mask(
    constraints: Sequence[InequalityConstraint],
    g: np.ndarray,
) -> np.ndarray:
    """
    Mark the rows whose every per-constraint violation is zero.

    Feasibility is decided from the constraint definitions alone: a row is
    feasible when :meth:`InequalityConstraint.violation_from_value` returns
    exactly zero for every constraint after its own tolerance; a NaN or
    negative violation from a user-defined constraint counts as infeasible.
    The decision does not depend on how violations are aggregated into ``cv``
    and does not use any search-time epsilon relaxation.

    Parameters
    ----------
    constraints : list[InequalityConstraint]
        The problem's constraints, aligned with the columns of ``g``.
    g : np.ndarray
        Raw constraint values per row. shape = (n_rows, n_constraints)

    Returns
    -------
    np.ndarray
        Boolean mask of feasible rows. shape = (n_rows, )
    """
    amounts = violation_amounts(constraints, g)
    return np.all(amounts == 0.0, axis=1)


def _feasible_rows(
    collection: Any,
    constraints: Sequence[InequalityConstraint],
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Mark the feasible rows of a population or archive.

    Uses :func:`_feasible_mask` over the stored raw constraint values. A
    collection without a ``g`` column falls back to ``cv <= 0``, which the
    default aggregation makes equivalent.

    Parameters
    ----------
    collection : Population or Archive
        Rows to classify. The ``g`` column is read when present.
    constraints : list[InequalityConstraint]
        The problem's constraints, aligned with the ``g`` columns.
    mask : np.ndarray, optional
        Boolean mask selecting the rows to classify. ``None`` classifies every
        row.

    Returns
    -------
    np.ndarray
        Boolean mask of feasible rows. shape = (len(collection), ) or
        ``(np.count_nonzero(mask), )`` when *mask* is given.
    """
    schema = getattr(collection, "schema", {})
    if "g" in schema:
        g = np.asarray(collection.get_array("g"))
        if mask is not None:
            g = g[mask]
        return _feasible_mask(constraints, g)
    cv = np.asarray(collection.get_array("cv"), dtype=float)
    if mask is not None:
        cv = cv[mask]
    return cv <= 0.0


def _best_feasible_row(
    collection: Any,
    constraints: Sequence[InequalityConstraint],
    direction: np.ndarray,
) -> int | None:
    """Return the best feasible row inside the bounds, or None."""
    from saealib.population._population import IN_BOUNDS_COLUMN

    mask = _feasible_rows(collection, constraints)
    if IN_BOUNDS_COLUMN in getattr(collection, "schema", {}):
        mask = mask & collection.get_array(IN_BOUNDS_COLUMN)
    feasible = np.flatnonzero(mask)
    if not len(feasible):
        return None
    f = np.asarray(collection.get_array("f"), dtype=float)
    scores = f[feasible] @ np.asarray(direction, dtype=float)
    return int(feasible[int(np.argmax(scores))])


@register("problem.ViolationAggregator")
class ViolationAggregator(Component):
    """Aggregate per-constraint violations into one value per row.

    The default aggregates by summing every constraint's violation.  Subclass
    it and override :meth:`aggregate`, or pass a plain function
    ``f(violations, x, g)`` to
    :class:`~saealib.execution.optimizer.Optimizer`.
    """

    def aggregate(
        self,
        violations: np.ndarray,
        x: Any,
        g: np.ndarray,
    ) -> np.ndarray:
        """Return one aggregate violation per row.

        Parameters
        ----------
        violations : np.ndarray
            Per-constraint violation amounts, shape ``(n_rows, n_constraints)``.
            Each amount already reflects its constraint's threshold or
            tolerance and is non-negative.  The array is read-only.
        x : Any
            The solutions of these rows.  For vector genomes this is the
            population's ``x`` column; for other representations it is what the
            population stores for them (its genome batch).  Arrays are
            read-only.
        g : np.ndarray
            Raw constraint values, shape ``(n_rows, n_constraints)``.  The
            array is read-only.

        Returns
        -------
        np.ndarray
            One non-negative value per row, shape ``(n_rows,)``.  Positive
            infinity is allowed.
        """
        values = np.asarray(violations, dtype=float)
        return np.sum(values, axis=1)

    def _criterion_key(self) -> tuple:
        """Return a hashable key of this aggregator's type and parameters."""
        from saealib.comparator.constraint_rule import _value_key

        kind = type(self)
        parameters = []
        for name, value in sorted(self.__dict__.items()):
            if name.startswith("__") or name in {"_written_parameters"}:
                continue
            parameters.append((name, _value_key(value)))
        return (kind, tuple(parameters))


register_role(
    ViolationAggregator,
    Role(
        name="violation_aggregator",
        methods=(
            RoleMethod(
                name="aggregate",
                parameters=(
                    ParameterSpec("violations"),
                    ParameterSpec("x"),
                    ParameterSpec("g"),
                ),
                returns="one aggregate constraint violation per row",
            ),
        ),
    ),
)


class _FunctionViolationAggregator(ViolationAggregator):
    """ViolationAggregator that delegates to a plain function."""

    def __init__(self, function: Any) -> None:
        self.function = function

    def aggregate(
        self,
        violations: np.ndarray,
        x: Any,
        g: np.ndarray,
    ) -> np.ndarray:
        """Return the function's aggregate violation per row."""
        return self.function(violations, x, g)


def linear_epsilon_schedule(eps0: float, n_gen: int) -> Callable[[int], float]:
    """
    Return a linear ε schedule: ``eps0`` at gen 0, ``0.0`` at gen ``n_gen``.

    Parameters
    ----------
    eps0 : float
        Initial ε value (gen 0).
    n_gen : int
        Generation at which ε reaches 0.

    Returns
    -------
    callable
        ``schedule(gen) -> float``
    """

    def _schedule(gen: int) -> float:
        return max(0.0, eps0 * (1.0 - gen / n_gen))

    return _schedule


def exponential_epsilon_schedule(eps0: float, decay: float) -> Callable[[int], float]:
    """
    Return an exponential ε schedule: ``eps0 * decay**gen``.

    Parameters
    ----------
    eps0 : float
        Initial ε value (gen 0).
    decay : float
        Multiplicative decay factor per generation (0 < decay < 1).

    Returns
    -------
    callable
        ``schedule(gen) -> float``
    """

    def _schedule(gen: int) -> float:
        return eps0 * (decay**gen)

    return _schedule


_publish_public_module("saealib", [EqualityConstraint, InequalityConstraint])

_publish_public_module("saealib.problem", [ViolationAggregator])
