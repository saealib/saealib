"""Constraint classes and violation aggregation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib.component.base import Component
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.registry import register

if TYPE_CHECKING:
    pass


class InequalityConstraint:
    """
    A single inequality constraint: g(x) <= threshold.

    Parameters
    ----------
    func : callable
        Constraint function g(x). Should return a scalar float.
    threshold : float, optional
        Right-hand side of the constraint g(x) <= threshold. Default: 0.0.
    """

    def __init__(self, func: Callable[..., Any], threshold: float = 0.0):
        self.func = func
        self.threshold = threshold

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

    def __init__(self, func: Callable[..., Any], tolerance: float = 1e-4):
        super().__init__(func, threshold=0.0)
        self.tolerance = tolerance

    def violation_from_value(self, g: float) -> float:
        """Return equality violation: max(0, abs(h(x)) - tolerance)."""
        return max(0.0, abs(g) - self.tolerance)


def sum_violation(
    constraints: list[InequalityConstraint],
    x: np.ndarray,
    g: np.ndarray,
) -> float:
    """
    Aggregate raw constraint values by summing the per-constraint violations.

    Each constraint maps its own raw value through
    :meth:`InequalityConstraint.violation_from_value`, so inequality
    (``max(0, g - threshold)``) and equality (``max(0, |h| - tolerance)``)
    constraints combine freely. The result is zero exactly when every
    per-constraint violation is zero.

    Parameters
    ----------
    constraints : list[InequalityConstraint]
        The problem's constraints, aligned with ``g``.
    x : np.ndarray
        The evaluated design vector. shape = (dim, )
    g : np.ndarray
        Raw constraint values g(x). shape = (n_constraints, )

    Returns
    -------
    float
        Sum of the per-constraint violations; ``0.0`` means feasible.
    """
    cv = 0.0
    for gi, c in zip(g, constraints):
        cv += c.violation_from_value(float(gi))
    return cv


def _feasible_mask(
    constraints: Sequence[InequalityConstraint],
    g: np.ndarray,
) -> np.ndarray:
    """
    Mark the rows whose every per-constraint violation is zero.

    Feasibility is decided from the constraint definitions alone: a row is
    feasible when :meth:`InequalityConstraint.violation_from_value` returns
    zero for every constraint after its own tolerance. The decision does not
    depend on how violations are aggregated into ``cv`` and does not use any
    search-time epsilon relaxation.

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
    values = np.asarray(g, dtype=float)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    feasible = np.ones(values.shape[0], dtype=bool)
    for column, constraint in enumerate(constraints):
        if column >= values.shape[1]:
            break
        column_values = values[:, column]
        violation = constraint.__class__.violation_from_value
        if violation is EqualityConstraint.violation_from_value:
            violations = np.maximum(
                0.0, np.abs(column_values) - float(constraint.tolerance)
            )
            feasible &= ~(violations > 0.0)
        elif violation is InequalityConstraint.violation_from_value:
            violations = np.maximum(0.0, column_values - float(constraint.threshold))
            feasible &= ~(violations > 0.0)
        else:
            for row in range(values.shape[0]):
                if not feasible[row]:
                    continue
                if constraint.violation_from_value(float(column_values[row])) != 0.0:
                    feasible[row] = False
    return feasible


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
    """Return the feasible row with the best directional objective score, or None."""
    feasible = np.flatnonzero(_feasible_rows(collection, constraints))
    if not len(feasible):
        return None
    f = np.asarray(collection.get_array("f"), dtype=float)
    scores = f[feasible] @ np.asarray(direction, dtype=float)
    return int(feasible[int(np.argmax(scores))])


@register()
class ViolationAggregator(Component):
    """Aggregate per-constraint violations into one value per row.

    The default aggregates by summing every constraint's violation.  Subclass
    it and override :meth:`aggregate`, or pass a plain function that receives
    the same violation matrix, to :class:`~saealib.Optimizer`.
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
        from saealib.comparators.rules import _value_key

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
