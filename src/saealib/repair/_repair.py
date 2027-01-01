"""Candidate repair parts and the shared repair function."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._argument_checks import _non_negative_int
from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.component.base import Component
from saealib.component.parameters import updates
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.problem.constraint import EqualityConstraint, _feasible_intervals
from saealib.registry import register

if TYPE_CHECKING:
    from saealib.problem import Problem

__all__ = [
    "BoundReflect",
    "BoundReinit",
    "Gradient",
    "Repair",
    "repair_clipping",
]


def repair_clipping(
    candidates: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """
    Repair operator that clips candidates to the given bounds.

    Parameters
    ----------
    candidates : np.ndarray
        Candidate solutions to be repaired, shape (n, dim).
    bounds : tuple[np.ndarray, np.ndarray]
        A (lb, ub) pair of lower and upper bound arrays.

    Returns
    -------
    np.ndarray
        Repaired candidates.
    """
    lb, ub = bounds
    return np.clip(candidates, lb, ub)


class Repair(Component):
    """One repair step for a single candidate solution.

    A repair receives one solution and returns the repaired one.  Parts placed
    on an :class:`~saealib.execution.optimizer.Optimizer` run in order, and the
    runtime then always clips the result to the bounds and rounds integer and
    categorical variables.
    """

    @abstractmethod
    def repair(
        self,
        x: np.ndarray,
        *,
        constraints: Any,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> np.ndarray:
        """Return the repaired solution for ``x``.

        Parameters
        ----------
        x : np.ndarray
            One solution, shape ``(dim,)``.
        constraints : sequence of InequalityConstraint
            The problem's constraints.
        lb : np.ndarray
            Lower bounds, shape ``(dim,)``.
        ub : np.ndarray
            Upper bounds, shape ``(dim,)``.

        Returns
        -------
        np.ndarray
            The repaired solution, shape ``(dim,)``.
        """


register_role(
    Repair,
    Role(
        name="repair",
        methods=(
            RoleMethod(
                name="repair",
                parameters=(
                    ParameterSpec("x"),
                    ParameterSpec("constraints", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("lb", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("ub", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the repaired solution",
            ),
        ),
    ),
)


@register("repair.BoundReflect")
class BoundReflect(Repair):
    """Reflect out-of-bounds values back into the bounds."""

    def repair(
        self,
        x: np.ndarray,
        *,
        constraints: Any,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> np.ndarray:
        """Reflect each out-of-bounds value across its nearest bound."""
        del constraints
        values = np.asarray(x, dtype=float)
        low = np.asarray(lb, dtype=float)
        high = np.asarray(ub, dtype=float)
        low_b, high_b = np.broadcast_arrays(low, high)
        low_b = np.broadcast_to(low_b, values.shape)
        high_b = np.broadcast_to(high_b, values.shape)
        result = np.array(values, dtype=float, copy=True)
        out = (values < low_b) | (values > high_b)
        if not out.any():
            return result
        span = high_b - low_b
        finite = np.isfinite(low_b) & np.isfinite(high_b)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            folded = np.mod(values - low_b, 2.0 * span)
            reflected = low_b + np.where(folded <= span, folded, 2.0 * span - folded)
        result[out & finite & (span > 0.0)] = reflected[out & finite & (span > 0.0)]
        result[out & finite & (span == 0.0)] = low_b[out & finite & (span == 0.0)]
        one_sided = out & (
            (np.isneginf(low_b) & np.isfinite(high_b))
            | (np.isfinite(low_b) & np.isposinf(high_b))
        )
        mirror = np.where(np.isfinite(low_b), low_b, high_b)
        result[one_sided] = (2.0 * mirror - values)[one_sided]
        return result


@register("repair.BoundReinit")
class BoundReinit(Repair):
    """Replace out-of-bounds values by uniform draws inside the bounds."""

    def __init__(self) -> None:
        pass

    def _generator(self) -> np.random.Generator:
        try:
            return self.rng
        except ConfigurationError:
            state = self.__dict__.get("_standalone_generator")
            seed = getattr(self, "seed", None)
            if state is None or state[0] != seed:
                from saealib.execution._random_streams import _standalone_generator

                generator = _standalone_generator(seed)
                self.__dict__["_standalone_generator"] = (seed, generator)
                return generator
            return state[1]

    def repair(
        self,
        x: np.ndarray,
        *,
        constraints: Any,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> np.ndarray:
        """Draw each out-of-bounds coordinate uniformly within its bounds."""
        del constraints
        values = np.asarray(x, dtype=float)
        low = np.asarray(lb, dtype=float)
        high = np.asarray(ub, dtype=float)
        low_b = np.broadcast_to(low, values.shape)
        high_b = np.broadcast_to(high, values.shape)
        outside = (values < low_b) | (values > high_b)
        result = np.array(values, dtype=float, copy=True)
        if not outside.any():
            return result
        if (np.isinf(low_b) | np.isinf(high_b))[outside].any():
            raise ValidationError(
                "repair.BoundReinit "
                "cannot draw an out-of-bounds value into an infinite "
                "bound; use finite bounds or repair.BoundReflect"
            )
        draws = self._generator().uniform(low_b[outside], high_b[outside])
        result[outside] = draws
        return result


def _numerical_gradient(constraint: Any, x: np.ndarray, value: float) -> np.ndarray:
    """Return a forward-difference approximation of a constraint gradient."""
    step_scale = np.sqrt(np.finfo(float).eps)
    gradient = np.empty_like(x)
    for index in range(x.shape[0]):
        step = step_scale * max(1.0, abs(x[index]))
        perturbed = x.copy()
        perturbed[index] += step
        gradient[index] = (constraint.evaluate(perturbed) - value) / step
    return gradient


@register("repair.Gradient")
class Gradient(Repair):
    """Repair a solution by simultaneous pseudoinverse updates toward feasibility.

    Implements the repair procedure of Chootinan & Chen (2006): each iteration
    collects the violated constraints, their raw values, and their gradients
    into ``ΔV`` and ``J``, and applies ``x <- x + pinv(J) @ ΔV``.  A constraint
    without an analytical gradient uses a forward-difference approximation.
    An infeasible value moves toward the nearest end of its nearest feasible
    interval from ``feasible_intervals()``; an ``EqualityConstraint`` that
    keeps the base ``violation_from_value()`` keeps target 0. The intervals
    are read and checked once per ``repair()`` call.

    Parameters
    ----------
    max_iter : int, optional
        Maximum number of outer iterations per call. Default: 1.
    epsilon : float, optional
        Iteration stops early once ``max(abs(Δx)) < epsilon``. Default: 1e-6.
    """

    def __init__(self, max_iter: int = 1, epsilon: float = 1e-6):
        self.max_iter = _non_negative_int("max_iter", max_iter)
        self.epsilon = epsilon

    @updates("max_iter")
    def _change_max_iter(self, max_iter: int) -> None:
        self.max_iter = _non_negative_int("max_iter", max_iter)

    def repair(
        self,
        x: np.ndarray,
        *,
        constraints: Any,
        lb: np.ndarray,
        ub: np.ndarray,
    ) -> np.ndarray:
        """Apply simultaneous pseudoinverse updates toward feasibility."""
        del lb, ub
        from saealib.component._bindings import _binding_of
        from saealib.problem._problem import _integer_only_problem

        binding = _binding_of(self)
        if binding is not None and _integer_only_problem(binding.problem):
            raise ValidationError(
                "repair.Gradient cannot repair an integer-only problem: constraint "
                "functions receive integer arrays and finite-difference gradients "
                "need fractional perturbations; drop repair.Gradient or use "
                "continuous variables"
            )
        checked = [
            (constraint, _feasible_intervals(constraint)) for constraint in constraints
        ]
        values = np.array(x, dtype=float, copy=True)
        for _ in range(self.max_iter):
            rows = []
            delta_v = []
            for constraint, intervals in checked:
                value = constraint.evaluate(values)
                if (
                    isinstance(constraint, EqualityConstraint)
                    and constraint.__class__.violation_from_value
                    is EqualityConstraint.violation_from_value
                ):
                    if abs(value) <= constraint.tolerance:
                        continue
                    dv = -value
                elif any(lower <= value <= upper for lower, upper in intervals):
                    continue
                else:
                    finite_ends = [
                        end
                        for interval in intervals
                        for end in interval
                        if np.isfinite(end)
                    ]
                    ends = finite_ends or [
                        end for interval in intervals for end in interval
                    ]
                    target = min(ends, key=lambda end: abs(value - end))
                    dv = target - value
                gradient = constraint.gradient(values)
                if gradient is None:
                    gradient = _numerical_gradient(constraint, values, value)
                rows.append(gradient)
                delta_v.append(dv)
            if not rows:
                break
            jacobian = np.stack(rows)
            dx = np.linalg.pinv(jacobian) @ np.array(delta_v)
            values = values + dx
            if np.max(np.abs(dx)) < self.epsilon:
                break
        return values


def _part_name(part: Any) -> str:
    return _component_name(part)


def _repair_parts(repair: Any) -> tuple[Any, ...]:
    if repair is None:
        return ()
    if isinstance(repair, Repair):
        return (repair,)
    if isinstance(repair, (list, tuple)):
        parts = tuple(repair)
        for part in parts:
            if not isinstance(part, Repair):
                raise ValidationError(
                    "repair parts must be repair.Repair components, not "
                    f"{_component_name(part)}"
                )
        return parts
    raise ValidationError(
        f"repair must be a repair.Repair component or a sequence of them, not "
        f"{_component_name(repair)}"
    )


def repair_candidates(
    x: Any,
    *,
    problem: Problem,
    repair: Any = None,
) -> np.ndarray:
    """Run repair parts in order, then clip and round through the problem.

    Parameters
    ----------
    x : array-like
        One solution of shape ``(dim,)`` or a batch of shape ``(n, dim)``.
    problem : Problem
        Problem whose constraints, bounds, and variable kinds drive the parts
        and the final projection.
    repair : Repair, sequence of Repair, or None, optional
        Repair parts to apply in order.

    Returns
    -------
    np.ndarray
        Repaired values with the input shape.
    """
    parts = _repair_parts(repair)
    if any(isinstance(part, Gradient) for part in parts):
        from saealib.problem._problem import _integer_only_problem

        if _integer_only_problem(problem):
            raise ValidationError(
                "repair.Gradient cannot repair an integer-only problem: constraint "
                "functions receive integer arrays and finite-difference gradients "
                "need fractional perturbations; drop repair.Gradient or use "
                "continuous variables"
            )
    array = np.asarray(x, dtype=float)
    scalar = array.ndim == 1
    if not parts:
        return problem.repair(array)
    rows = array[np.newaxis, :].copy() if scalar else array.copy()
    if rows.ndim != 2:
        raise ValidationError("repair expects one solution or a batch of solutions")
    constraints = problem.constraints
    lb = problem.lb
    ub = problem.ub
    for row in range(len(rows)):
        for part in parts:
            result = part.repair(
                rows[row].copy(), constraints=constraints, lb=lb, ub=ub
            )
            name = _part_name(part)
            try:
                repaired = np.asarray(result, dtype=float)
            except (TypeError, ValueError) as error:
                raise ValidationError(
                    f"{name}.repair() must return a numeric array of shape "
                    f"({rows.shape[1]},)"
                ) from error
            if repaired.shape != (rows.shape[1],):
                raise ValidationError(
                    f"{name}.repair() returned shape {repaired.shape}; expected "
                    f"({rows.shape[1]},)"
                )
            if np.isnan(repaired).any():
                raise ValidationError(f"{name}.repair() returned NaN for one solution")
            rows[row] = repaired
    projected = problem.repair(rows)
    return projected[0] if scalar else projected


_publish_public_module("saealib.repair", [BoundReflect, BoundReinit, Gradient, Repair])
