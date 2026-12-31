"""Problem class for optimization."""

from __future__ import annotations

import copy
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from saealib.evaluators import EvaluationAdapter
    from saealib.space import SearchSpace

from saealib.exceptions import ValidationError
from saealib.problem.constraint import InequalityConstraint
from saealib.problem.view import _unwrap_problem
from saealib.variables import (
    CategoricalVariable,
    ContinuousVariable,
    IntegerVariable,
    Variable,
)


class _ProblemIdentity:
    """Identity of one Problem, fixed when it is created."""

    __slots__ = ("__weakref__",)


def _problem_identity(problem: Any) -> _ProblemIdentity:
    """Return the identity of *problem*, unwrapping a ProblemView."""
    return cast("Problem", _unwrap_problem(problem))._identity


def _hard_max_fe_value(value: Any) -> int | None:
    """Return a validated hard evaluation budget."""
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < 0
    ):
        raise ValidationError("hard_max_fe must be a non-negative integer or None")
    return int(value)


def _integer_only_problem(problem: Any) -> bool:
    """Return whether every design variable of ``problem`` is integer."""
    variables = getattr(problem, "variables", None)
    if not variables:
        return False
    mask = getattr(problem, "integer_mask", None)
    if mask is None or not len(mask) or not bool(np.all(mask)):
        return False
    categorical = getattr(problem, "categorical_mask", None)
    return categorical is None or not bool(np.any(categorical))


_RAW_EVALUATION: ContextVar[bool] = ContextVar(
    "saealib_raw_evaluation_payload", default=False
)


@contextmanager
def _raw_evaluation_payload() -> Generator[None, None, None]:
    """Pass evaluation payload rows to user functions without integer conversion."""
    token = _RAW_EVALUATION.set(True)
    try:
        yield
    finally:
        _RAW_EVALUATION.reset(token)


def _function_x(problem: Any, x: Any) -> Any:
    """Return ``x`` in the dtype user functions receive for ``problem``.

    Integer-only problems pass an integer array; continuous and mixed
    problems keep their representation unchanged. Fractional values on an
    integer-only problem are refused rather than rounded.
    """
    if _RAW_EVALUATION.get() or not _integer_only_problem(problem):
        return x
    values = np.asarray(x)
    if np.issubdtype(values.dtype, np.integer):
        return values
    try:
        floats = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            "an integer-only problem evaluates integer design values, but the "
            f"values have dtype {values.dtype}"
        ) from error
    if not np.all(np.isfinite(floats)) or not np.array_equal(floats, np.rint(floats)):
        raise ValidationError(
            "an integer-only problem evaluates integer design values; pass "
            "integer values without fractional parts"
        )
    return np.rint(floats).astype(np.int64)


def _normalize_bounds(
    dim: int, lb: npt.ArrayLike, ub: npt.ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Return broadcast one-dimensional bound arrays of length *dim*."""
    raw_lb = np.array(lb, dtype=float, copy=True)
    raw_ub = np.array(ub, dtype=float, copy=True)
    if raw_lb.ndim == 0:
        raw_lb = np.full(dim, float(raw_lb), dtype=float)
    elif raw_lb.ndim != 1 or raw_lb.size != dim:
        raise ValidationError(
            f"lb has shape={raw_lb.shape} and length={raw_lb.size}; "
            f"expected a scalar or a 1-D array with length dim={dim}"
        )
    if raw_ub.ndim == 0:
        raw_ub = np.full(dim, float(raw_ub), dtype=float)
    elif raw_ub.ndim != 1 or raw_ub.size != dim:
        raise ValidationError(
            f"ub has shape={raw_ub.shape} and length={raw_ub.size}; "
            f"expected a scalar or a 1-D array with length dim={dim}"
        )
    return raw_lb, raw_ub


class Problem:
    """
    Definition of optimization problem.

    Attributes
    ----------
    dim : int
        Dimension of the design variables.
    n_obj : int
        Number of objectives.
    direction : np.ndarray
        Optimization direction per objective. shape = (n_obj, )
        Each element must be +1 (maximize) or -1 (minimize).
    lb : np.ndarray
        Lower bounds for design variables. shape = (dim, )
    ub : np.ndarray
        Upper bounds for design variables. shape = (dim, )
    variables : list[Variable]
        Per-dimension variable definitions.
    func : callable -> float
        Objective function to evaluate solutions.
    constraints : list[InequalityConstraint]
        List of inequality constraint definitions.
    source : Problem or None
        Problem that is evaluated once for every row this problem evaluates.
    hard_max_fe : int or None
        Hard evaluation budget of this problem.
    """

    _REMOVED_ARGUMENTS: ClassVar[dict[str, str]] = {
        "handler": (
            "use Optimizer(problem, repair=..., violation_aggregator=..., "
            "comparator=...) and register EpsilonSchedule with "
            "Runtime.add_controller() for a moving relaxation"
        ),
        "cv_aggregator": (
            "use Optimizer(problem, violation_aggregator=...) with "
            "fn(violations, x, g) or ViolationAggregator"
        ),
        "comparator": "use Optimizer(problem, comparator=...)",
        "eps_cv": (
            "use FeasibilityFirst(eps_cv=...) in the comparator rule of "
            "Optimizer(problem, comparator=...), or register EpsilonSchedule "
            "with Runtime.add_controller()"
        ),
        "eps_obj": (
            "use Optimizer(problem, comparator=...) with eps_obj=... on the comparator"
        ),
        "fidelity": (
            "fidelity is not accepted; pass one objective function and use "
            "EvaluationPlan for evaluation requests"
        ),
    }

    def __init__(
        self,
        func: Callable[..., Any],
        dim: int | None,
        n_obj: int,
        direction: np.ndarray,
        lb: npt.ArrayLike | None = None,
        ub: npt.ArrayLike | None = None,
        constraints: list[InequalityConstraint] | None = None,
        *,
        variables: list[Variable] | None = None,
        space: SearchSpace | None = None,
        evaluation_adapter: EvaluationAdapter | None = None,
        source: Problem | None = None,
        hard_max_fe: int | None = None,
        **removed: Any,
    ):
        """
        Initialize Problem instance.

        Parameters
        ----------
        func : callable -> float
            Objective function to evaluate solutions.
        dim : int or None
            Dimension of the design variables.
        n_obj : int
            Number of objectives.
        direction : np.ndarray
            Optimization direction per objective. shape = (n_obj, )
            Each element must be +1 (maximize) or -1 (minimize).
        lb : array_like, optional
            Lower bounds for design variables. A scalar is broadcast to all
            dimensions; otherwise, the array must have length dim.
            Required when *variables* is not provided. The bundled vector
            initializers sample between the bounds and need finite bounds;
            ``GenomeInitializer`` needs them when the space samples them.
        ub : array_like, optional
            Upper bounds for design variables. A scalar is broadcast to all
            dimensions; otherwise, the array must have length dim.
            Required when *variables* is not provided. The bundled vector
            initializers sample between the bounds and need finite bounds;
            ``GenomeInitializer`` needs them when the space samples them.
        constraints : list[InequalityConstraint], optional
            List of inequality constraint definitions. Default: empty list.
        variables : list[Variable], optional
            Per-dimension variable definitions.  When provided, *lb* and *ub*
            are derived from the variable bounds.  ``len(variables)`` must equal
            *dim*.
        space : SearchSpace, optional
            Search space to use for non-vector representations.  When omitted,
            a :class:`VectorSpace` is constructed from ``variables`` or bounds.
        evaluation_adapter : EvaluationAdapter, optional
            Adapter that transforms genome batches into evaluation payloads.
        source : Problem, optional
            Problem that is evaluated once for every row this problem
            evaluates.  Its evaluation count rises together with this one.
        hard_max_fe : int, optional
            Hard evaluation budget of this problem.
        """
        if removed:
            for name in removed:
                entry = self._REMOVED_ARGUMENTS.get(name)
                if entry is None:
                    raise ValidationError(
                        f"Problem() got an unexpected keyword argument {name!r}"
                    )
                raise ValidationError(
                    f"Problem({name}=...) was removed in 0.2.0; {entry}."
                )
        direction = np.array(direction, dtype=float, copy=True)
        if not np.all(np.abs(direction) == 1):
            raise ValidationError("direction elements must be +1 or -1")

        if dim is None:
            dim = getattr(space, "dim", None)
        if dim is None or not isinstance(dim, int) or dim < 0:
            raise ValidationError("dim must be provided or exposed by space")

        if space is not None and variables is None and lb is None and ub is None:
            self.variables = []
            raw_lb = None
            raw_ub = None
        elif variables is not None:
            if len(variables) != dim:
                raise ValidationError(
                    f"len(variables)={len(variables)} does not match dim={dim}"
                )
            self.variables: list[Variable] = list(variables)
            raw_lb = np.array([v.lb for v in self.variables], dtype=float)
            raw_ub = np.array([v.ub for v in self.variables], dtype=float)
        else:
            if lb is None or ub is None:
                raise ValidationError(
                    "lb and ub are required when variables is not provided"
                )
            raw_lb, raw_ub = _normalize_bounds(dim, lb, ub)
            self.variables = [
                ContinuousVariable(float(raw_lb[i]), float(raw_ub[i]))
                for i in range(dim)
            ]

        if space is None:
            from saealib.space import VectorSpace

            assert raw_lb is not None and raw_ub is not None
            self._space = VectorSpace(dim=dim, lb=raw_lb, ub=raw_ub)
        else:
            self._space = space

        # Cache type masks (computed once).
        self._integer_mask = np.array(
            [isinstance(v, IntegerVariable) for v in self.variables], dtype=bool
        )
        self._categorical_mask = np.array(
            [isinstance(v, CategoricalVariable) for v in self.variables], dtype=bool
        )
        if not self.variables:
            self._integer_mask = np.zeros(dim, dtype=bool)
            self._categorical_mask = np.zeros(dim, dtype=bool)
        self._continuous_mask = ~(self._integer_mask | self._categorical_mask)
        self._n_categories = np.array(
            [
                v.n_categories if isinstance(v, CategoricalVariable) else 0
                for v in self.variables
            ],
            dtype=int,
        )

        self.n_obj = n_obj
        self.direction = direction
        self.func = func
        self.constraints = list(constraints) if constraints is not None else []
        self.evaluation_adapter = evaluation_adapter
        source = _unwrap_problem(source)
        if source is not None and not isinstance(source, Problem):
            raise ValidationError("source must be a Problem or None")
        self._source: Problem | None = source
        self._hard_max_fe: int | None = _hard_max_fe_value(hard_max_fe)
        self._identity = _ProblemIdentity()

    @property
    def space(self) -> SearchSpace:
        """Return the SearchSpace owned by this problem."""
        return self._space

    @property
    def source(self) -> Problem | None:
        """Return the problem evaluated together with this one, if any."""
        return self._source

    @property
    def hard_max_fe(self) -> int | None:
        """Return the hard evaluation budget of this problem, if any."""
        return self._hard_max_fe

    def derive(
        self,
        *,
        lb: npt.ArrayLike | None = None,
        ub: npt.ArrayLike | None = None,
        hard_max_fe: int | None = None,
        **removed: Any,
    ) -> Problem:
        """Return a problem sharing the evaluation function with its own count.

        Parameters
        ----------
        lb : array_like, optional
            Lower bounds of the derived problem.  Defaults to this problem's.
        ub : array_like, optional
            Upper bounds of the derived problem.  Defaults to this problem's.
        hard_max_fe : int, optional
            Hard evaluation budget of the derived problem.  The budget of this
            problem is not copied.

        Returns
        -------
        Problem
            A problem with the same evaluation function whose ``source`` is
            this problem.
        """
        if removed:
            name = next(iter(removed))
            if name == "fidelity":
                raise ValidationError(
                    "fidelity= is not accepted; derive() keeps the same evaluation "
                    "function"
                )
            raise ValidationError(
                f"Problem.derive() got an unexpected keyword argument {name!r}"
            )
        budget = _hard_max_fe_value(hard_max_fe)
        cloned = copy.copy(self)
        cloned._identity = _ProblemIdentity()
        if lb is not None or ub is not None:
            method = getattr(self._space, "_with_bounds", None)
            if method is None:
                raise ValidationError(
                    f"{type(self._space).__name__} cannot change its bounds"
                )
            raw_lb, raw_ub = _normalize_bounds(
                self.dim,
                self.lb if lb is None else lb,
                self.ub if ub is None else ub,
            )
            if self.variables:
                variables = [
                    variable._with_bounds(float(raw_lb[i]), float(raw_ub[i]))
                    for i, variable in enumerate(self.variables)
                ]
                space_lb = np.array([v.lb for v in variables], dtype=float)
                space_ub = np.array([v.ub for v in variables], dtype=float)
                cloned.variables = variables
            else:
                space_lb, space_ub = raw_lb, raw_ub
            cloned._space = method(space_lb, space_ub)
        cloned._source = self
        cloned._hard_max_fe = budget
        return cloned

    @property
    def dim(self) -> int:
        """Dimension of design variables (derived from space)."""
        return cast(int, getattr(self._space, "dim"))

    @property
    def lb(self) -> np.ndarray:
        """Lower bounds of design variables (derived from space)."""
        if not hasattr(self._space, "lb"):
            raise ValidationError("lb is unavailable for this non-vector space")
        return np.asarray(self._space.lb)

    @property
    def ub(self) -> np.ndarray:
        """Upper bounds of design variables (derived from space)."""
        if not hasattr(self._space, "ub"):
            raise ValidationError("ub is unavailable for this non-vector space")
        return np.asarray(self._space.ub)

    @property
    def n_constraints(self) -> int:
        """Number of constraint functions."""
        return len(self.constraints)

    @property
    def continuous_mask(self) -> np.ndarray:
        """Boolean mask of continuous dimensions. shape = (dim,)."""
        return self._continuous_mask

    @property
    def integer_mask(self) -> np.ndarray:
        """Boolean mask of integer dimensions. shape = (dim,)."""
        return self._integer_mask

    @property
    def categorical_mask(self) -> np.ndarray:
        """Boolean mask of categorical dimensions. shape = (dim,)."""
        return self._categorical_mask

    @property
    def n_categories(self) -> np.ndarray:
        """Category counts per dimension (0 for non-categorical). shape = (dim,)."""
        return self._n_categories

    def repair(self, x: np.ndarray) -> np.ndarray:
        """Project *x* onto valid variable domains.

        Rounds integer dimensions to the nearest integer and clips to bounds.
        Rounds categorical dimensions to the nearest valid index.
        Clips continuous dimensions to ``[lb, ub]``.

        Parameters
        ----------
        x : np.ndarray
            Design variable array. shape = ``(dim,)`` or ``(n, dim)``.

        Returns
        -------
        np.ndarray
            Repaired array, same shape as *x*.
        """
        if not self.variables:
            raw_lb = getattr(self._space, "lb", None)
            raw_ub = getattr(self._space, "ub", None)
            if raw_lb is None or raw_ub is None:
                return x
            values = np.asarray(x, dtype=float)
            return np.clip(values, raw_lb, raw_ub)
        x = np.asarray(x, dtype=float)
        scalar = x.ndim == 1
        if scalar:
            x = x[np.newaxis, :]
        result = x.copy()
        for i, v in enumerate(self.variables):
            result[:, i] = v.repair(result[:, i])
        return result[0] if scalar else result

    def evaluate_constraints(self, x: Any) -> np.ndarray:
        """
        Evaluate all constraint functions at x.

        Parameters
        ----------
        x : np.ndarray
            The solution to evaluate. shape = (dim, )

        Returns
        -------
        g : np.ndarray
            Raw constraint values. shape = (n_constraints, )
            Empty array when no constraints are defined.
        """
        if not self.constraints:
            return np.empty(0, dtype=float)
        evaluated_x = _function_x(self, x)
        g = np.empty(len(self.constraints), dtype=float)
        for i, c in enumerate(self.constraints):
            g[i] = c.evaluate(evaluated_x)
        return g

    def evaluate_batch(self, x: Any) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Evaluate the objective and constraint functions for a batch of solutions.

        The default implementation returns ``None``, meaning batch evaluation is
        not supported by this ``Problem`` -- callers should fall back to the
        row-by-row path (:meth:`evaluate` / :meth:`evaluate_constraints` applied
        one row at a time). Subclasses (or ``Problem`` instances constructed
        around a batch-capable ``func``, e.g. a vectorized function, a GPU
        kernel, or an external library such as pymoo that can score many
        designs in one call) may override this method to evaluate all rows of
        *x* in a single call.

        The returned values are raw objectives and raw constraint values.

        Parameters
        ----------
        x : np.ndarray
            Batch of solutions to evaluate. shape = (n, dim)

        Returns
        -------
        tuple[np.ndarray, np.ndarray] or None
            ``(f_batch, g_batch)`` if batch evaluation is supported, else
            ``None``.
            ``f_batch`` : raw objective values. shape = (n, n_obj)
            ``g_batch`` : raw constraint values, in the same column order as
            ``self.constraints``. shape = (n, n_constraints); (n, 0) when the
            problem has no constraints.
            Row order matches the order of rows in *x*.
        """
        return None

    def evaluate(self, x: Any) -> np.ndarray:
        """
        Evaluate the raw objective function at given solution x.

        Parameters
        ----------
        x : np.ndarray
            The solution to evaluate.

        Returns
        -------
        np.ndarray
            The raw objective value(s) at solution x. shape = (n_obj, )
        """
        result = self.func(_function_x(self, x))
        return np.atleast_1d(np.asarray(result, dtype=float))
