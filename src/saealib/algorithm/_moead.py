"""Multi-objective evolutionary algorithm based on decomposition (MOEA/D)."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from saealib._argument_checks import _positive_int, _positive_probability
from saealib._component_names import _component_name
from saealib.algorithm.base import (
    Algorithm,
    _driver_bounds,
    _require_role,
)
from saealib.algorithm.moead import Variation
from saealib.component.parameters import updates
from saealib.decomposition import Decomposition, Tchebycheff
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.problem._view import ProblemView
from saealib.registry import register
from saealib.space._representation import RepresentationSpec

if TYPE_CHECKING:
    from saealib.comparator import Comparator
    from saealib.feedback import FeedbackResult

_SUBPROBLEM_ATTRIBUTE = PopulationAttribute("subproblem", np.int64, (), -1)


def _error_diagnostic(
    message: str,
    code: str = "component_protocol_mismatch",
) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code=code,
        message=message,
        path=ContractPath(components=("algorithm",)),
    )


def _checked_weights(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray) and value.dtype == np.bool_:
        raise ConfigurationError("weights must be a numeric 2-D array, not booleans")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(
            "weights must be a 2-D finite non-negative numeric array"
        ) from error
    if raw.dtype == np.bool_ or (
        raw.dtype == object
        and any(isinstance(item, (bool, np.bool_)) for item in raw.reshape(-1))
    ):
        raise ConfigurationError("weights must be a numeric 2-D array, not booleans")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(
            "weights must be a 2-D finite non-negative numeric array"
        ) from error
    if array.ndim != 2:
        raise ConfigurationError(
            f"weights must be two-dimensional, got shape {array.shape}"
        )
    n_weights, n_obj = array.shape
    if n_weights < 2:
        raise ConfigurationError(
            f"weights must have at least 2 rows (subproblems), got {n_weights}"
        )
    if n_obj < 2:
        raise ConfigurationError(
            f"weights must have at least 2 columns (objectives), got {n_obj}"
        )
    if not np.all(np.isfinite(array)):
        raise ConfigurationError("weights must be finite")
    if np.any(array < 0.0):
        raise ConfigurationError("weights must be non-negative")
    norms = np.linalg.norm(array, axis=1)
    if np.any(norms <= 0.0):
        bad = int(np.flatnonzero(norms <= 0.0)[0])
        raise ConfigurationError(
            f"weights row {bad} has zero norm; every row needs a positive norm"
        )
    stored = np.array(array, dtype=np.float64, order="C", copy=True)
    stored.setflags(write=False)
    return stored


def _checked_n_neighbors(value: Any, n_weights: int) -> int:
    try:
        count = _positive_int("n_neighbors", value)
    except ValidationError as error:
        raise ValidationError(
            f"n_neighbors must be a positive integer between 1 and the number of "
            f"weights ({n_weights}), got {value!r}"
        ) from error
    if count > n_weights:
        raise ValidationError(
            f"n_neighbors={count} must not exceed the number of weights ({n_weights})"
        )
    return count


def _checked_batch_size(value: Any, n_weights: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValidationError(
            f"batch_size must be a positive integer between 1 and the number of "
            f"weights ({n_weights}), got {value!r}"
        )
    count = int(value)
    if count < 1:
        raise ValidationError(
            f"batch_size must be a positive integer between 1 and the number of "
            f"weights ({n_weights}), got {value!r}"
        )
    if count > n_weights:
        raise ValidationError(
            f"batch_size={count} must not exceed the number of weights ({n_weights})"
        )
    return count


def _checked_max_replaced(value: Any) -> int | None:
    if value is None:
        return None
    return _positive_int("max_replaced", value)


def _checked_neighbor_mating_prob(value: Any) -> float:
    return _positive_probability("neighbor_mating_prob", value)


def _checked_decomposition(value: Any) -> Decomposition:
    if not isinstance(value, Decomposition) or not callable(
        getattr(value, "aggregate", None)
    ):
        raise ConfigurationError(
            "decomposition must be a saealib.decomposition.Decomposition instance, "
            f"got {_component_name(value)}"
        )
    return value


def _min_frame(f: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return -np.asarray(f, dtype=float) * np.asarray(direction, dtype=float)


@register("algorithm.MOEAD")
class MOEAD(Algorithm):
    """Multi-objective evolutionary algorithm based on decomposition.

    Every row of ``weights`` defines one subproblem with a weight vector and a
    scalarized objective supplied by ``decomposition``.  The algorithm keeps a
    subproblem-to-solution-ID map in ``_subproblem_ids`` (shape ``(n_weights,)``)
    so several subproblems may share one population row while the population
    itself holds each solution once.  Children carry the
    ``PopulationAttribute("subproblem", np.int64, (), -1)`` column so an update
    can be applied from partial feedback.

    Objectives are converted to the minimization frame ``-f * direction``.  The
    ideal point ``_ideal`` is updated before replacement: it is the elementwise
    minimum of the finite rows of the combined parent and offspring pool.  On a
    constrained problem, only finite feasible rows (``cv <= 0``) contribute and
    ``_ideal`` remains ``None`` until the first feasible row is seen; infeasible
    rows never change it.  Once established, the ideal point only decreases
    elementwise.

    Replacement uses feasibility first: a feasible child beats an infeasible
    incumbent; between two infeasible rows the smaller ``cv`` wins; between two
    feasible rows the smaller scalarized value wins.  Ties replace the
    incumbent, following the usual MOEA/D comparison.

    Parameters
    ----------
    weights : array_like
        Weight vectors, shape ``(n_weights, n_obj)`` with ``n_weights >= 2``,
        ``n_obj >= 2``, finite non-negative entries and positive row norms.
        Stored as a read-only float64 array.
    variation : saealib.algorithm.moead.Variation
        Variation component that makes one child per subproblem.
    decomposition : saealib.decomposition.Decomposition, optional
        Scalarization function.  Defaults to
        :class:`~saealib.decomposition.Tchebycheff`.
    n_neighbors : int, optional
        Neighbourhood size in ``[1, n_weights]``, default 20.  Neighbourhoods
        are the closest weight rows by squared Euclidean distance with stable
        index order. Floating-point rounding can affect exact-distance ties.
    neighbor_mating_prob : float, optional
        Probability in ``(0, 1]`` that a subproblem mates inside its
        neighbourhood; otherwise it draws parents from all subproblems.  Default
        1.0.
    max_replaced : int or None, optional
        Maximum number of subproblems one child may replace.  ``None`` (default)
        is unlimited, as in the original MOEA/D; MOEA/D-DE commonly uses 2.
    batch_size : int or None, optional
        Number of subproblems varied per ``ask()`` call.  ``None`` (default)
        varies all ``n_weights`` subproblems in index order each generation.
        An integer in ``[1, n_weights]`` advances through a random permutation
        sweep of all subproblems (drawn from ``self.rng`` at the start of each
        sweep), with the final batch of a sweep holding any remainder; ``1``
        gives the one-subproblem-at-a-time update of the paper.

    Notes
    -----
    ``decomposition``, ``neighbor_mating_prob``, ``max_replaced`` and ``batch_size``
    are runtime parameters validated on both construction and ``SetParameter``;
    changing them keeps the neighbourhood, ideal point, subproblem map, and
    current sweep position.  The algorithm has a single pending
    ask (``_allows_concurrent_asks = False``) and requires a complete feedback
    batch (``_requires_complete_batch = True``), so ``SteadyState`` and
    ``completion="partial_allowed"`` are refused.  When a subproblem's
    neighbourhood has fewer than two members, an extra distinct neighbour is
    added to its mating pool so the binary variation operators can always draw
    two distinct parents.

    References
    ----------
    :cite:`zhang2007moead`: Zhang, Q., & Li, H. (2007). MOEA/D: A multiobjective
    evolutionary algorithm based on decomposition. *IEEE Transactions on
    Evolutionary Computation*, 11(6), 712-731.
    """

    _representation_requirement = RepresentationSpec(kind="vector")
    _child_roles: ClassVar[Mapping[str, str]] = {"variation": "moead_variation"}
    _allows_concurrent_asks = False
    _requires_complete_batch = True
    _parameter_replacement_advice: ClassVar[Mapping[str, str]] = {
        "decomposition": (
            'change the decomposition with SetParameter("strategy.algorithm", '
            '"decomposition", value); the neighbourhood, ideal point, and '
            "subproblem map are retained"
        ),
        "neighbor_mating_prob": (
            'change neighbor_mating_prob with SetParameter("strategy.algorithm", '
            '"neighbor_mating_prob", value); the neighbourhood, ideal point, and '
            "subproblem map are retained"
        ),
        "max_replaced": (
            'change max_replaced with SetParameter("strategy.algorithm", '
            '"max_replaced", value); the neighbourhood, ideal point, and '
            "subproblem map are retained"
        ),
        "batch_size": (
            'change batch_size with SetParameter("strategy.algorithm", '
            '"batch_size", value); the neighbourhood, ideal point, subproblem '
            "map, and sweep position are retained"
        ),
    }

    def __init__(
        self,
        weights: Any,
        variation: Any,
        *,
        decomposition: Decomposition | None = None,
        n_neighbors: int = 20,
        neighbor_mating_prob: float = 1.0,
        max_replaced: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        super().__init__()
        stored_weights = _checked_weights(weights)
        owner = f"{_component_name(self)}"
        checked_variation = cast(
            Variation, _require_role(variation, "moead_variation", owner=owner)
        )
        checked_decomposition = _checked_decomposition(
            Tchebycheff() if decomposition is None else decomposition
        )
        n_weights = int(stored_weights.shape[0])
        checked_neighbours = _checked_n_neighbors(n_neighbors, n_weights)
        checked_mating = _checked_neighbor_mating_prob(neighbor_mating_prob)
        checked_replaced = _checked_max_replaced(max_replaced)
        checked_batch_size = _checked_batch_size(batch_size, n_weights)

        self.weights = stored_weights
        self.variation = checked_variation
        self.decomposition = checked_decomposition
        self.n_neighbors = checked_neighbours
        self.neighbor_mating_prob = checked_mating
        self.max_replaced = checked_replaced
        self.batch_size = checked_batch_size

        self._neighbourhood = self._build_neighbourhood(
            stored_weights, checked_neighbours
        )
        self._subproblem_ids: np.ndarray | None = None
        self._ideal: np.ndarray | None = None
        self._mating_local: dict[int, bool] = {}
        self._sweep_order: np.ndarray | None = None
        self._sweep_cursor: int = 0

    def __getstate__(self) -> dict[str, Any]:
        """Return the instance state with the runtime arrays."""
        return dict(self.__dict__)

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        """Restore instance state and keep the weight table read-only."""
        self.__dict__.update(state)
        weights = self.__dict__.get("weights")
        if isinstance(weights, np.ndarray):
            weights.setflags(write=False)

    def __deepcopy__(self, memo: dict[int, Any]) -> MOEAD:
        """Return an independent copy whose weight table stays read-only."""
        fresh = type(self).__new__(type(self))
        memo[id(self)] = fresh
        for name, value in self.__dict__.items():
            object.__setattr__(fresh, name, copy.deepcopy(value, memo))
        weights = fresh.__dict__.get("weights")
        if isinstance(weights, np.ndarray):
            weights.setflags(write=False)
        return fresh

    @staticmethod
    def _build_neighbourhood(weights: np.ndarray, n_neighbors: int) -> np.ndarray:
        distances = ((weights[:, None, :] - weights[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(distances, -1.0)
        order = np.argsort(distances, axis=1, kind="mergesort")
        return np.asarray(order[:, :n_neighbors], dtype=np.int64)

    def _fixed_candidate_count(self) -> int:
        """Return the configured number of children MOEA/D proposes per ask."""
        n_weights = int(self.weights.shape[0])
        if self.batch_size is None:
            return n_weights
        return int(self.batch_size)

    @updates("decomposition")
    def _change_decomposition(self, decomposition: Decomposition) -> None:
        self.decomposition = _checked_decomposition(decomposition)

    @updates("neighbor_mating_prob")
    def _change_neighbor_mating_prob(self, neighbor_mating_prob: float) -> None:
        self.neighbor_mating_prob = _checked_neighbor_mating_prob(neighbor_mating_prob)

    @updates("max_replaced")
    def _change_max_replaced(self, max_replaced: int | None) -> None:
        self.max_replaced = _checked_max_replaced(max_replaced)

    @updates("batch_size")
    def _change_batch_size(self, batch_size: int | None) -> None:
        self.batch_size = _checked_batch_size(batch_size, int(self.weights.shape[0]))

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the subproblem column attached to every candidate row.

        Parameters
        ----------
        problem : Problem
            Bound problem; unused.

        Returns
        -------
        list of PopulationAttribute
            One int64 scalar column named ``"subproblem"`` with default -1.
        """
        del problem
        return [PopulationAttribute("subproblem", np.int64, (), -1)]

    def on_population_change(
        self,
        population: Population,
        removed: Any,
        added: Any,
    ) -> None:
        """Rebuild the subproblem map after rows change from outside.

        The ideal point is kept because it is a monotone best-so-far value.
        Subproblems whose mapped solution ID was removed are remapped to added
        solution IDs when possible, otherwise to existing population IDs.  A
        map that was never initialised is created from the population when its
        row count equals ``len(weights)``.

        Parameters
        ----------
        population : Population
            Population after the external replacement or migration.
        removed : numpy.ndarray
            Candidate IDs removed by the change.
        added : numpy.ndarray
            Candidate IDs added by the change.
        """
        del removed
        n_weights = int(self.weights.shape[0])
        ids = (
            np.asarray(population.get_array("id"), dtype=np.int64)
            if "id" in population.schema and len(population)
            else np.empty(0, dtype=np.int64)
        )
        if self._subproblem_ids is None:
            if len(ids) == n_weights:
                self._subproblem_ids = np.sort(ids)
            return
        mapping = np.asarray(self._subproblem_ids, dtype=np.int64).copy()
        if not len(ids):
            self._subproblem_ids = np.full(n_weights, -1, dtype=np.int64)
            return
        present = {int(value) for value in ids.tolist()}
        added_present = [
            int(value)
            for value in np.asarray(added, dtype=np.int64).tolist()
            if int(value) in present
        ]
        replacements = added_present or [int(value) for value in ids.tolist()]
        missing = [
            index
            for index, value in enumerate(mapping.tolist())
            if value not in present
        ]
        for cursor, index in enumerate(missing):
            mapping[index] = replacements[cursor % len(replacements)]
        self._subproblem_ids = mapping

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Validate the weight table, components and problem before running.

        Parameters
        ----------
        problem : ProblemView
            Bound problem.
        population_size : int or None
            Current population row count for a live change, or ``None`` during
            preparation.

        Returns
        -------
        tuple of Diagnostic
            Error diagnostics for an unsupported problem, incompatible
            weights, or invalid components and runtime parameters.
        """
        diagnostics: list[Diagnostic] = []
        try:
            weights = _checked_weights(self.weights)
        except ConfigurationError as error:
            weights = None
            diagnostics.append(_error_diagnostic(str(error)))
        if weights is not None:
            columns = int(weights.shape[1])
            if columns != int(problem.n_obj):
                diagnostics.append(
                    _error_diagnostic(
                        f"weights has {columns} column(s) but the problem has "
                        f"{int(problem.n_obj)} objective(s)"
                    )
                )
            if (
                self._subproblem_ids is None
                and population_size is not None
                and int(population_size) != int(weights.shape[0])
            ):
                diagnostics.append(
                    _error_diagnostic(
                        f"MOEA/D has {int(weights.shape[0])} subproblems from its "
                        f"weights, but the population has {int(population_size)} row(s)"
                    )
                )
            try:
                _checked_n_neighbors(self.n_neighbors, int(weights.shape[0]))
            except ValidationError as error:
                diagnostics.append(_error_diagnostic(str(error)))
            try:
                _checked_batch_size(self.batch_size, int(weights.shape[0]))
            except ValidationError as error:
                diagnostics.append(_error_diagnostic(str(error)))
        try:
            _checked_neighbor_mating_prob(self.neighbor_mating_prob)
        except ValidationError as error:
            diagnostics.append(_error_diagnostic(str(error)))
        try:
            _checked_max_replaced(self.max_replaced)
        except ValidationError as error:
            diagnostics.append(_error_diagnostic(str(error)))

        if problem.categorical_mask.any():
            diagnostics.append(
                _error_diagnostic(
                    "algorithm.MOEAD varies continuous and integer coordinates and "
                    "cannot update categorical variables; integer variables are "
                    "allowed and rounded at the ask exit"
                )
            )

        try:
            _driver_bounds(cast(Any, problem))
        except (ConfigurationError, ValidationError) as error:
            diagnostics.append(_error_diagnostic(str(error)))

        try:
            decomposition = _checked_decomposition(self.decomposition)
        except ConfigurationError as error:
            decomposition = None
            diagnostics.append(_error_diagnostic(str(error)))
        if decomposition is not None and not callable(
            getattr(decomposition, "aggregate", None)
        ):
            diagnostics.append(
                _error_diagnostic(
                    "algorithm.MOEAD decomposition must provide aggregate()"
                )
            )

        try:
            variation = cast(
                Variation,
                _require_role(
                    self.variation,
                    "moead_variation",
                    owner="algorithm.MOEAD",
                ),
            )
        except ConfigurationError as error:
            variation = None
            diagnostics.append(_error_diagnostic(str(error)))
        if variation is not None:
            checker = getattr(variation, "check_problem", None)
            if callable(checker):
                try:
                    diagnostics.extend(tuple(checker(problem, population_size)))
                except (ConfigurationError, ValidationError) as error:
                    diagnostics.append(_error_diagnostic(str(error)))
        return tuple(diagnostics)

    def _mapping_for(self, population: Population) -> np.ndarray:
        if "id" not in population.schema:
            raise ValidationError(
                "algorithm.MOEAD needs a population with an 'id' column"
            )
        ids = np.asarray(population.get_array("id"), dtype=np.int64)
        n_weights = int(self.weights.shape[0])
        if self._subproblem_ids is None:
            if len(ids) != n_weights:
                raise ConfigurationError(
                    f"MOEA/D weights define {n_weights} subproblems, but the "
                    f"population has {len(ids)} row(s); use one initial row per "
                    "weight vector or rebuild the mapping"
                )
            return np.sort(ids)
        mapping = np.asarray(self._subproblem_ids, dtype=np.int64).copy()
        if not len(ids):
            raise ValidationError(
                "algorithm.MOEAD needs a non-empty population to map subproblems"
            )
        present = {int(value) for value in ids.tolist()}
        missing = [
            index
            for index, value in enumerate(mapping.tolist())
            if value not in present
        ]
        if missing:
            replacements = [int(value) for value in ids.tolist()]
            for cursor, index in enumerate(missing):
                mapping[index] = replacements[cursor % len(replacements)]
        return mapping

    def ask(
        self,
        population: Population,
        archive: Archive,
        *,
        n_offspring: int | None,
        comparator: Comparator,
    ) -> Population:
        """Return one candidate per selected subproblem.

        When ``batch_size`` is ``None``, MOEA/D varies all ``n_weights``
        subproblems in index order.  When ``batch_size`` is an integer, each
        call varies the next ``batch_size`` subproblems of a random sweep
        (with the final batch of a sweep holding any remainder).
        ``n_offspring`` is accepted for the algorithm protocol and ignored.

        Parameters
        ----------
        population : Population
            Working population; must hold one row per subproblem when the
            subproblem map is first built.
        archive : Archive
            Working archive; unused.
        n_offspring : int or None
            Requested candidate count, ignored.
        comparator : Comparator
            Comparator; unused by MOEA/D.

        Returns
        -------
        Population
            One candidate row per selected subproblem carrying its
            ``subproblem`` index.
        """
        del archive, comparator, n_offspring
        n_weights = int(self.weights.shape[0])
        neighbor_mating_prob = _checked_neighbor_mating_prob(self.neighbor_mating_prob)
        batch_size = _checked_batch_size(self.batch_size, n_weights)
        mapping = self._mapping_for(population)
        if batch_size is None:
            selected = np.arange(n_weights, dtype=np.int64)
            next_sweep_order: np.ndarray | None = None
            next_sweep_cursor = 0
        else:
            if self._sweep_order is None or self._sweep_cursor >= n_weights:
                sweep_order = np.asarray(
                    self.rng.permutation(n_weights), dtype=np.int64
                )
                cursor = 0
            else:
                sweep_order = np.asarray(self._sweep_order, dtype=np.int64)
                cursor = int(self._sweep_cursor)
            selected = sweep_order[cursor : cursor + batch_size].copy()
            next_cursor = cursor + len(selected)
            if next_cursor >= n_weights:
                next_sweep_order = None
                next_sweep_cursor = 0
            else:
                next_sweep_order = sweep_order
                next_sweep_cursor = next_cursor
        batch_len = len(selected)
        local = np.asarray(
            self.rng.random(batch_len) < neighbor_mating_prob, dtype=bool
        )
        all_indices = np.arange(n_weights, dtype=np.int64)
        parent_pools: list[np.ndarray] = []
        for index, subproblem in enumerate(selected.tolist()):
            if local[index]:
                pool = np.asarray(
                    self._neighbourhood[int(subproblem)], dtype=np.int64
                ).copy()
                if len(np.unique(pool)) < 2:
                    extras = [
                        item
                        for item in all_indices.tolist()
                        if item not in set(pool.tolist())
                    ]
                    needed = 2 - len(np.unique(pool))
                    pool = np.concatenate(
                        [pool, np.asarray(extras[:needed], dtype=np.int64)]
                    )
            else:
                pool = all_indices.copy()
            parent_pools.append(pool)

        ids = np.asarray(population.get_array("id"), dtype=np.int64)
        row_of = {int(value): row for row, value in enumerate(ids.tolist())}
        parent_rows = np.asarray(
            [row_of[int(value)] for value in mapping.tolist()], dtype=np.intp
        )
        parent_x = np.asarray(population.get_array("x"), dtype=float)[parent_rows]
        bounds = _driver_bounds(self.problem).bounds
        lower, upper = (np.asarray(value, dtype=float) for value in bounds)
        children = np.asarray(
            self.variation.make(
                parent_x,
                selected.copy(),
                parent_pools,
                (lower, upper),
                rng=None,
            ),
            dtype=float,
        )
        dimension = int(parent_x.shape[1])
        if children.shape != (batch_len, dimension):
            raise ValidationError(
                f"{_component_name(self.variation)}.make() returned shape "
                f"{children.shape}; expected {(batch_len, dimension)}"
            )
        candidates = population.empty_like(capacity=batch_len)
        if "subproblem" not in candidates.schema:
            candidates.add_columns([_SUBPROBLEM_ATTRIBUTE])
        candidates.extend(
            {"x": children, "subproblem": selected.astype(np.int64, copy=True)}
        )
        self._subproblem_ids = mapping
        self._mating_local = {
            int(subproblem): bool(flag)
            for subproblem, flag in zip(selected.tolist(), local.tolist(), strict=True)
        }
        self._sweep_order = next_sweep_order
        self._sweep_cursor = next_sweep_cursor
        return candidates

    def _updated_ideal(
        self, pool: Population
    ) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f = np.asarray(pool.get_array("f"), dtype=float)
        n_obj = int(self.weights.shape[1])
        if f.ndim != 2 or f.shape[1] != n_obj:
            raise ValidationError(
                f"algorithm.MOEAD expected objective rows of width {n_obj}, got "
                f"shape {f.shape}"
            )
        direction = np.asarray(self.problem.direction, dtype=float)
        if direction.shape != (n_obj,):
            raise ConfigurationError(
                f"problem.direction has shape {direction.shape}; expected ({n_obj},)"
            )
        f_min = np.asarray(_min_frame(f, direction), dtype=float)
        finite = np.asarray(np.isfinite(f).all(axis=1), dtype=bool)
        if "cv" in pool.schema:
            cv = np.asarray(pool.get_array("cv"), dtype=float)
        else:
            cv = np.zeros(len(pool), dtype=float)
        constrained = int(getattr(self.problem, "n_constraints", 0)) > 0
        feasible = np.asarray(
            finite & np.isfinite(cv) & (cv <= 0.0) if constrained else finite,
            dtype=bool,
        )
        current = (
            None if self._ideal is None else np.asarray(self._ideal, dtype=float).copy()
        )
        if bool(feasible.any()):
            pool_ideal = np.asarray(f_min[feasible].min(axis=0), dtype=float)
            ideal: np.ndarray = (
                pool_ideal
                if current is None
                else np.asarray(np.minimum(current, pool_ideal), dtype=float)
            )
            return ideal, f_min, finite, feasible, cv
        return current, f_min, finite, feasible, cv

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: FeedbackResult,
        *,
        comparator: Comparator,
    ) -> Population:
        """Update the ideal point, subproblem map and replacement survivors.

        Parameters
        ----------
        population : Population
            Working population; left unchanged.
        offspring : Population
            Evaluated offspring rows in feedback order, carrying their
            ``subproblem`` index and candidate IDs.
        feedback : FeedbackResult
            Feedback values; the rows to update are those of ``offspring``.
        comparator : Comparator
            Comparator; unused by MOEA/D's own feasibility-first rule.

        Returns
        -------
        Population
            The unique surviving rows referenced by the updated subproblem map.
        """
        del comparator
        if len(offspring) == 0:
            return population.extract(np.arange(len(population), dtype=np.intp))
        if "subproblem" not in offspring.schema:
            raise ValidationError(
                "algorithm.MOEAD offspring must carry the 'subproblem' column"
            )
        if "id" not in offspring.schema:
            raise ValidationError("algorithm.MOEAD offspring must carry candidate ids")
        mapping = self._mapping_for(population)
        n_weights = int(self.weights.shape[0])
        off_ids = np.asarray(offspring.get_array("id"), dtype=np.int64)
        off_subproblems = np.asarray(offspring.get_array("subproblem"), dtype=np.int64)
        if off_subproblems.shape != (len(offspring),):
            raise ValidationError(
                "algorithm.MOEAD offspring subproblem column must be one-dimensional"
            )
        if np.any((off_subproblems < 0) | (off_subproblems >= n_weights)):
            bad = int(
                off_subproblems[(off_subproblems < 0) | (off_subproblems >= n_weights)][
                    0
                ]
            )
            raise ValidationError(
                f"algorithm.MOEAD offspring names subproblem {bad}; expected a "
                f"value in 0..{n_weights - 1}"
            )

        pool = population.empty_like(capacity=len(population) + len(offspring))
        pool._extend_internal(population, preserve_ids=True)
        pool._extend_internal(offspring, preserve_ids=True)
        pool_ids = np.asarray(pool.get_array("id"), dtype=np.int64)
        id_to_row = {int(value): row for row, value in enumerate(pool_ids.tolist())}
        at = np.asarray(
            [id_to_row[int(value)] for value in mapping.tolist()], dtype=np.intp
        )

        ideal, f_min, finite, feasible, cv = self._updated_ideal(pool)
        constrained = int(getattr(self.problem, "n_constraints", 0)) > 0
        score_cache: dict[int, np.ndarray] = {}

        def scores_for(subproblem: int) -> np.ndarray:
            if subproblem not in score_cache:
                if ideal is None:
                    raise ValidationError(
                        "algorithm.MOEAD cannot scalarize without a finite ideal point"
                    )
                raw = np.asarray(
                    self.decomposition.aggregate(
                        f_min.copy(), self.weights[subproblem], ideal.copy()
                    ),
                    dtype=float,
                )
                if raw.shape != (len(pool),):
                    raise ValidationError(
                        "algorithm.MOEAD decomposition returned shape "
                        f"{raw.shape}; expected {(len(pool),)}"
                    )
                score_cache[subproblem] = raw
            return score_cache[subproblem]

        def better(child_row: int, incumbent_row: int, subproblem: int) -> bool:
            if not finite[child_row]:
                return False
            if not finite[incumbent_row]:
                return True
            child_feasible = bool(feasible[child_row])
            incumbent_feasible = bool(feasible[incumbent_row])
            if child_feasible != incumbent_feasible:
                return child_feasible
            if not child_feasible:
                if constrained:
                    child_cv = float(cv[child_row])
                    incumbent_cv = float(cv[incumbent_row])
                    if not np.isfinite(incumbent_cv):
                        return True
                    if not np.isfinite(child_cv):
                        return False
                    return child_cv <= incumbent_cv
                return True
            scores = scores_for(subproblem)
            child_score = float(scores[child_row])
            incumbent_score = float(scores[incumbent_row])
            if not np.isfinite(incumbent_score):
                return bool(np.isfinite(child_score))
            if not np.isfinite(child_score):
                return False
            return child_score <= incumbent_score

        max_replaced = _checked_max_replaced(self.max_replaced)
        for child_position in range(len(offspring)):
            subproblem = int(off_subproblems[child_position])
            child_row = id_to_row[int(off_ids[child_position])]
            if not finite[child_row]:
                continue
            local = self._mating_local.get(subproblem, True)
            if local:
                who = self._neighbourhood[subproblem]
            else:
                who = self.rng.permutation(n_weights)
            replaced = 0
            for target in np.asarray(who, dtype=np.int64).tolist():
                if max_replaced is not None and replaced >= max_replaced:
                    break
                incumbent = int(at[target])
                if better(child_row, incumbent, target):
                    at[target] = child_row
                    replaced += 1

        new_ids = np.asarray(pool_ids[at], dtype=np.int64)
        unique_rows = np.unique(at)
        next_population = pool.extract(unique_rows)
        self._ideal = ideal
        self._subproblem_ids = new_ids
        return next_population
