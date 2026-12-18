"""Problem class for optimization."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from saealib.execution.evaluator import EvaluationAdapter
    from saealib.space import SearchSpace

from saealib._deprecation import warn_deprecated
from saealib.comparators import Comparator, default_comparator
from saealib.exceptions import ValidationError
from saealib.problem.constraint import (
    ConstraintHandler,
    InequalityConstraint,
    StaticToleranceHandler,
)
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


def _normalize_bounds(
    dim: int, lb: npt.ArrayLike, ub: npt.ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Return broadcast one-dimensional bound arrays of length *dim*."""
    raw_lb = np.asarray(lb, dtype=float)
    raw_ub = np.asarray(ub, dtype=float)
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
    comparator : Comparator
        Deprecated comparator instance of this problem. A run uses the
        ``Optimizer`` comparator slot instead; this value is adopted as an
        explicit ``Optimizer`` setting.
    eps_cv : float
        Deprecated search-time feasibility relaxation for the default
        ``handler``/``comparator``. A run treats ``cv <= eps_cv`` as feasible
        when it ranks solutions, and reported feasibility never uses this
        value. Mutating this attribute afterwards has no runtime effect; the
        running relaxation is the run comparator's ``eps_cv``, which run
        preparation seeds from ``handler.feasibility_threshold`` and
        ``EpsilonSchedule`` writes at every commit point. Default: 0.0.
    cv_aggregator : callable or None
        Aggregation that turns raw constraint values into ``cv``. When set,
        it replaces ``handler.compute_cv``. The default is
        :func:`~saealib.problem.constraint.sum_violation` through the default
        handler.
    eps_obj : float
        Deprecated epsilon for objective value equality comparison. It seeds
        the ``eps_obj`` of the default comparator; configure the comparator
        with ``Optimizer.set_comparator()`` instead.
    func : callable -> float
        Objective function to evaluate solutions.
    constraints : list[InequalityConstraint]
        List of inequality constraint definitions.
    handler : ConstraintHandler
        Constraint-handling strategy used to aggregate violations and augment
        objectives.
    source : Problem or None
        Problem that is evaluated once for every row this problem evaluates.
    hard_max_fe : int or None
        Hard evaluation budget of this problem.
    """

    cv_aggregator: (
        Callable[[list[InequalityConstraint], np.ndarray, np.ndarray], float] | None
    ) = None
    _comparator_explicit: bool = False

    def __init__(
        self,
        func: Callable[..., Any],
        dim: int | None,
        n_obj: int,
        direction: np.ndarray,
        lb: npt.ArrayLike | None = None,
        ub: npt.ArrayLike | None = None,
        comparator: Comparator | None = None,
        constraints: list[InequalityConstraint] | None = None,
        *,
        eps_cv: float | None = None,
        eps_obj: float | None = None,
        handler: ConstraintHandler | None = None,
        cv_aggregator: Callable[
            [list[InequalityConstraint], np.ndarray, np.ndarray], float
        ]
        | None = None,
        variables: list[Variable] | None = None,
        space: SearchSpace | None = None,
        evaluation_adapter: EvaluationAdapter | None = None,
        source: Problem | None = None,
        hard_max_fe: int | None = None,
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
            Required when *variables* is not provided.
        ub : array_like, optional
            Upper bounds for design variables. A scalar is broadcast to all
            dimensions; otherwise, the array must have length dim.
            Required when *variables* is not provided.
        comparator : Comparator, optional
            Deprecated. Configure the comparator with
            :meth:`saealib.Optimizer.set_comparator` instead. A value passed
            here emits a ``DeprecationWarning`` and is adopted as an explicit
            ``Optimizer`` comparator setting. If omitted, the default
            comparator follows ``n_obj``: ``n_obj == 1`` uses
            ``SingleObjectiveComparator`` and ``n_obj > 1`` uses
            ``NSGA2Comparator``. If the passed comparator's ``direction`` is
            unset, this problem's ``direction`` is injected.
        constraints : list[InequalityConstraint], optional
            List of inequality constraint definitions. Default: empty list.
        eps_cv : float, optional
            Deprecated. Search-time feasibility relaxation for the default
            handler and comparator; a run ranks ``cv <= eps_cv`` solutions as
            feasible, and reported feasibility ignores it. Default: 0.0.
        eps_obj : float, optional
            Deprecated. Configure the tolerance on the comparator with
            :meth:`saealib.Optimizer.set_comparator` instead. A value passed
            here emits a ``DeprecationWarning`` and is used as the
            ``eps_obj`` of the default comparator. Default: 1e-6.
        handler : ConstraintHandler, optional
            Constraint-handling strategy. If None, a StaticToleranceHandler
            (sum-of-violations, fixed eps_cv) is used.
        cv_aggregator : callable, optional
            Aggregates raw constraint values into ``cv`` as
            ``cv_aggregator(constraints, x, g) -> float``. It replaces
            ``handler.compute_cv`` when given, and a plain function works. The
            default handler aggregates with
            :func:`~saealib.problem.constraint.sum_violation`, so the default
            ``cv`` is the sum of the per-constraint violations.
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
        direction = np.asarray(direction, dtype=float)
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
        if eps_cv is None:
            eps_cv = 0.0
        else:
            warn_deprecated(
                "Problem(eps_cv=...)",
                since="0.2.0",
                replacement=(
                    "the constraint tolerances, Problem(cv_aggregator=...) for the "
                    "aggregation, or EpsilonSchedule for the schedule"
                ),
            )
        self.eps_cv = eps_cv
        if eps_obj is None:
            eps_obj = 1e-6
        else:
            warn_deprecated(
                "Problem(eps_obj=...)",
                since="0.2.0",
                replacement="Optimizer.set_comparator()",
            )
        self.eps_obj = eps_obj
        self.func = func
        self.constraints = constraints if constraints is not None else []
        self.evaluation_adapter = evaluation_adapter
        self.handler = (
            handler if handler is not None else StaticToleranceHandler(eps_cv=eps_cv)
        )
        self.cv_aggregator = cv_aggregator

        self._comparator_explicit = comparator is not None
        if comparator is not None:
            warn_deprecated(
                "Problem(comparator=...)",
                since="0.2.0",
                replacement="Optimizer.set_comparator()",
            )
            if comparator.direction is None:
                comparator.direction = direction
            self.comparator = comparator
        else:
            self.comparator = default_comparator(
                n_obj, direction, eps_cv=eps_cv, eps_obj=eps_obj
            )
        source = _unwrap_problem(source)
        if source is not None and not isinstance(source, Problem):
            raise ValidationError("source must be a Problem or None")
        self._source: Problem | None = source
        self._hard_max_fe: int | None = _hard_max_fe_value(hard_max_fe)
        self._identity = _ProblemIdentity()

    def __copy__(self) -> Problem:
        """Return this problem; a copy does not create another problem."""
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Problem:
        """Return this problem; a copy does not create another problem."""
        del memo
        return self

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
        budget = _hard_max_fe_value(hard_max_fe)
        cloned = object.__new__(type(self))
        cloned.__dict__.update(self.__dict__)
        for base in type(self).__mro__:
            slots = base.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for name in slots:
                if name in ("__dict__", "__weakref__"):
                    continue
                if hasattr(self, name):
                    setattr(cloned, name, getattr(self, name))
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
            return x
        x = np.asarray(x, dtype=float)
        scalar = x.ndim == 1
        if scalar:
            x = x[np.newaxis, :]
        result = x.copy()
        for i, v in enumerate(self.variables):
            result[:, i] = v.repair(result[:, i])
        return result[0] if scalar else result

    def evaluate_constraints(self, x: Any) -> tuple[np.ndarray, float]:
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
        cv : float
            Aggregate constraint violation, computed by ``cv_aggregator``
            when one is configured and by ``handler.compute_cv`` otherwise.
            0.0 when no constraints are defined.
        """
        if not self.constraints:
            return np.empty(0, dtype=float), 0.0
        g = np.empty(len(self.constraints), dtype=float)
        for i, c in enumerate(self.constraints):
            g[i] = c.evaluate(x)
        cv = self._aggregate_cv(x, g)
        return g, float(cv)

    def _aggregate_cv(self, x: np.ndarray, g: np.ndarray) -> float:
        """Aggregate raw constraint values with the configured aggregator."""
        if self.cv_aggregator is not None:
            return float(self.cv_aggregator(self.constraints, x, g))
        return float(self.handler.compute_cv(self.constraints, x, g))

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

        The returned values are **raw**: unlike :meth:`evaluate`, the objective
        batch is *not* passed through ``handler.augment_objective``, and unlike
        :meth:`evaluate_constraints`, the constraint batch is *not* reduced via
        ``handler.compute_cv``. Callers are expected to apply those
        transformations themselves afterward, per row.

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

    def evaluate(self, x: Any, g: np.ndarray | None = None) -> np.ndarray:
        """
        Evaluate the objective function at given solution x.

        After computing the raw objective, ``handler.augment_objective`` is
        applied so that penalty-based or augmented-Lagrangian handlers can
        transform the objective using constraint information. The default
        ``StaticToleranceHandler`` leaves the objective unchanged.

        Parameters
        ----------
        x : np.ndarray
            The solution to evaluate.
        g : np.ndarray, optional
            Pre-computed raw constraint values g(x), shape = (n_constraints, ).
            When None, constraints are evaluated internally if any are defined.
            Pass this to avoid re-evaluating constraints when ``g`` is already
            available (e.g. from :meth:`evaluate_constraints`).

        Returns
        -------
        np.ndarray
            The objective value(s) at solution x. shape = (n_obj, )
        """
        result = self.func(x)
        f = np.atleast_1d(np.asarray(result, dtype=float))
        if g is None:
            g, _ = self.evaluate_constraints(x)
        return self.handler.augment_objective(f, self.constraints, x, g)
