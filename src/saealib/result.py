"""Optimization result returned by the high-level API."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._deprecation import _warn_outside_package
from saealib._migration import _wrap_keyword_member_check
from saealib.comparator import (
    Comparator,
    Pareto,
    non_dominated_sort,
)
from saealib.comparator._comparator import _extended_direction
from saealib.comparator.dominator import Dominator
from saealib.component._direction import _passing
from saealib.exceptions import ValidationError
from saealib.population import _population as _population
from saealib.problem import constraint as _constraint

if TYPE_CHECKING:
    from saealib.execution.history import History
    from saealib.execution.observation import OptimizationState


_HISTORY_X_NAMES = {
    "fe": "Function evaluations",
    "gen": "Generations",
    "decision_count": "Decisions",
}
_HISTORY_X = frozenset(_HISTORY_X_NAMES)


def _in_bounds_indices(archive: Any) -> np.ndarray:
    """Return the archive rows inside the bounds."""
    indices = np.flatnonzero(_population._in_bounds_rows(archive))
    if not len(indices):
        raise ValidationError(
            "Cannot select solutions from a result whose archive holds no row "
            "inside the bounds."
        )
    return indices


def _feasible_in_bounds_rows(archive: Any, problem: Any) -> np.ndarray:
    """Return the archive rows that are feasible and inside the bounds."""
    return _constraint._feasible_rows(
        archive, problem.constraints
    ) & _population._in_bounds_rows(archive)


def _selection_indices(archive: Any, problem: Any) -> np.ndarray:
    """Return the archive rows the default criterion selects from."""
    feasible = np.flatnonzero(_feasible_in_bounds_rows(archive, problem))
    if len(feasible):
        return feasible
    inside = _in_bounds_indices(archive)
    cv = np.asarray(archive.get_array("cv"), dtype=float)
    inside_cv = cv[inside]
    if problem.n_obj == 1:
        return inside[[int(np.argmin(inside_cv))]]
    minimum = np.flatnonzero(inside_cv == np.min(inside_cv))
    return inside[minimum] if len(minimum) else inside


def _first_front_indices(
    archive: Any,
    criterion: Any,
    f: np.ndarray,
    pool: np.ndarray,
    *,
    values: np.ndarray | None = None,
    ranking: Any = None,
) -> np.ndarray:
    """Return the first front indices of ``pool`` under ``criterion``."""
    dominator = getattr(criterion, "dominator", None)
    if isinstance(dominator, Dominator):
        sorter = getattr(criterion, "sorter", None)
        if not callable(sorter):
            sorter = non_dominated_sort
        feature = f[pool] if values is None else values[pool]
        direction = criterion.direction
        if values is not None:
            direction = _extended_direction(direction, feature.shape[1])
        ranks, _ = sorter(feature, direction=direction, dominator=dominator)
        ranks = np.asarray(ranks)
        return pool[np.flatnonzero(ranks == np.min(ranks))]
    if ranking is not None:
        return np.asarray([int(ranking.sort(criterion)[0])], dtype=int)
    order = criterion.sort_population(archive.extract(pool))
    return pool[np.asarray(order[:1], dtype=int)]


def _default_front_indices(archive: Any, problem: Any) -> np.ndarray:
    """Return the first front rows under the default result criterion."""
    criterion = Pareto()
    f = np.asarray(archive.get_array("f"), dtype=float)
    pool = _selection_indices(archive, problem)
    with _passing(criterion, problem.direction):
        return _first_front_indices(archive, criterion, f, pool)


@dataclass(frozen=True)
class HistorySeries:
    """A history series and the names used to describe its coordinates.

    Parameters
    ----------
    x : np.ndarray
        Values for the independent coordinate.
    y : np.ndarray
        Values for the dependent coordinate.
    x_name : str
        Display name for the independent coordinate.
    y_name : str
        Display name for the dependent coordinate.
    """

    x: np.ndarray
    y: np.ndarray
    x_name: str
    y_name: str


@dataclass
class Result:
    """Optimization result returned by :func:`minimize` / :func:`maximize`.

    ``x``/``f``/``fe``/``gen`` are fixed at creation time (the arrays are
    copied). ``history`` is the optimization's recorded history and keeps
    growing while the run continues. ``ctx`` is the read-only observation the
    result was built from; ``archive``, ``pareto_archive``, and ``population``
    read its published views.

    Attributes
    ----------
    x : np.ndarray or None
        Best design variables. Shape ``(dim,)`` for single-objective,
        ``(n_pareto, dim)`` for multi-objective. ``None`` for non-dense
        spaces; read the evaluated genomes by extracting rows from
        ``result.archive``, for example
        ``result.archive.extract(np.arange(len(result.archive))).genomes``.
        Use ``result.problem.space.services`` when dense numeric values are
        needed.
    f : np.ndarray or None
        Best objective values under the default criterion. Shape ``(n_obj,)``
        for single-objective, ``(n_pareto, n_obj)`` for multi-objective.
        ``None`` when the archive has no true answer inside the bounds; building
        such a result emits a ``RuntimeWarning`` and ``x`` is also ``None``. Use
        :meth:`best` or :meth:`front` to select a different criterion.
    feasible : bool
        Whether the solutions in ``x``/``f`` satisfy every constraint within
        its own tolerance. ``True`` for a problem without constraints. When
        ``False``, no evaluated solution inside the bounds is feasible and
        ``x``/``f`` hold the solutions with the minimum ``cv``; when there is no
        true answer inside the bounds, ``x`` and ``f`` are ``None``.
    fe : int
        Rows charged to the optimization's problem at the publication the
        result was built from, including the rows of step 0; equal to
        ``ctx.fe``.
    gen : int
        Total number of generations completed.
    history : History or None
        Execution history recorded during the run.
    ctx : OptimizationState
        Read-only observation the result was built from; its ``archive`` is
        the main archive and its collection attributes are read-only views.
    entropy : int or tuple of int
        Root entropy of the run's stream table.
    seed : int, tuple of int, numpy.ndarray, or None
        Immutable value of the seed the run was given.
    derivation_version : int
        Version of the stream derivation used by the run.
    explicit_seeds : Mapping
        Read-only mapping from component position text to its explicit seed.
    """

    x: np.ndarray | None
    f: np.ndarray | None
    fe: int
    gen: int
    ctx: OptimizationState
    history: History | None = None
    feasible: bool = field(init=False, default=False)

    def _has_answer(self) -> bool:
        """Return whether the archive holds an in-bounds row to report."""
        if len(self.ctx.archive) == 0:
            return False
        return bool(_population._in_bounds_rows(self.ctx.archive).any())

    def _with_default_view(self, cause: BaseException | None = None) -> Result:
        """Set ``x``/``f`` to the default-criterion view and return the result."""
        if not self._has_answer():
            self.x = None
            self.f = None
            self.feasible = False
            pareto = self.ctx.pareto_archive
            if len(pareto):
                empty_pareto = pareto.extract(np.empty(0, dtype=np.intp))
                empty_pareto._clear_aliases()
                self.ctx = self.ctx._with_pareto_archive(empty_pareto)
            message = (
                "the optimization has no true answer: result.x and result.f are "
                "None, feasible is False, and the Pareto archive is empty"
            )
            if cause is not None:
                message += (
                    f"; the first skipped evaluation failed with "
                    f"{type(cause).__name__}: {cause}"
                )
            _warn_outside_package(message, RuntimeWarning)
            return self
        if self.problem.n_obj == 1:
            self.x, self.f = self._best_answer()
        else:
            self.x, self.f = self._front_answer()
        self.feasible = bool(self._feasible_archive_rows().any())
        return self

    def best(
        self, criterion: Comparator | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None] | None:
        """Return the best solution under *criterion*.

        Parameters
        ----------
        criterion : Comparator, optional
            Comparison criterion. When omitted, the default criterion is used:
            a solution is feasible when every per-constraint violation is zero
            after its own tolerance, feasible solutions rank before infeasible
            ones, and feasible solutions are ranked by Pareto dominance. When
            no solution is feasible, the default criterion uses the first row
            with the minimum ``cv`` for a single-objective problem and the
            non-dominated rows among the minimum ``cv`` rows for a
            multi-objective problem. A supplied criterion ranks in the direction
            of this result's problem and keeps its own constraint rule: the rows
            with the smallest rule tier are ranked by the criterion.

        Returns
        -------
        tuple of (np.ndarray or None, np.ndarray)
            Design variables with shape ``(dim,)`` and objective values with
            shape ``(n_obj,)``. The design variables are ``None`` for a
            non-dense search space.

        Raises
        ------
        ValidationError
            If *criterion* is not a :class:`~saealib.comparator.Comparator`.

        Notes
        -----
        Returns ``None`` when the main archive has no true answer inside the
        bounds; :meth:`Result.pareto_archive` is then empty.
        """
        if not self._has_answer():
            return None
        return self._best_answer(criterion)

    def _best_answer(
        self, criterion: Comparator | None = None
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """Return the best solution for an archive with a true answer."""
        is_default = criterion is None
        criterion = self._resolve_criterion(criterion)
        with self._ranking_in_problem_direction(criterion):
            return self._best_row(criterion, is_default)

    def _best_row(
        self, criterion: Comparator, is_default: bool
    ) -> tuple[np.ndarray | None, np.ndarray]:
        f, _ = self._archive_values()
        inside = self._in_bounds_indices()
        if is_default:
            pool = self._selection_pool()
            if self.problem.n_obj == 1:
                scores = f[pool] @ np.asarray(self.problem.direction, dtype=float)
                index = int(pool[int(np.argmax(scores))])
            else:
                index = int(self._first_front(criterion, f, pool)[0])
        else:
            archive = self.ctx.archive.extract(inside)
            rule = getattr(criterion, "constraint_rule", None)
            if rule is not None:
                from saealib.comparator.constraint_rule import _rule_binding
                from saealib.component._bindings import _binding_of

                with (
                    _rule_binding(
                        rule,
                        criterion.direction,
                        int(self.problem.n_obj),
                        self.problem,
                    )
                    if _binding_of(rule) is None
                    else contextlib.nullcontext()
                ):
                    order = criterion.sort_population(archive)
            else:
                order = criterion.sort_population(archive)
            index = int(inside[int(order[0])])
        return self._archive_row(index)

    def front(
        self, criterion: Comparator | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return the non-dominated solutions under *criterion*.

        Parameters
        ----------
        criterion : Comparator, optional
            Comparison criterion. When omitted, the default criterion is used:
            a solution is feasible when every per-constraint violation is zero
            after its own tolerance, and the feasible solutions are filtered by
            Pareto dominance with the criterion's own sorter. When no solution
            is feasible, the default criterion returns the first row with the
            minimum ``cv`` for a single-objective problem and the non-dominated
            rows among the minimum ``cv`` rows for a multi-objective problem.
            A supplied criterion works in the direction of this result's problem
            and keeps its own constraint rule: the rows with the smallest rule
            tier are filtered by the criterion.

        Returns
        -------
        tuple of (np.ndarray or None, np.ndarray)
            Design variables with shape ``(n_front, dim)`` and objective values
            with shape ``(n_front, n_obj)``. The design variables are ``None``
            for a non-dense search space.

        Raises
        ------
        ValidationError
            If *criterion* is not a :class:`~saealib.comparator.Comparator`.

        Notes
        -----
        Returns ``(None, None)`` when the main archive has no true answer
        inside the bounds.
        """
        if not self._has_answer():
            return None, None
        return self._front_answer(criterion)

    def _front_answer(
        self, criterion: Comparator | None = None
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """Return the non-dominated solutions for an archive with a true answer."""
        is_default = criterion is None
        criterion = self._resolve_criterion(criterion)
        with self._ranking_in_problem_direction(criterion):
            return self._front_rows(criterion, is_default)

    def _front_rows(
        self, criterion: Comparator, is_default: bool
    ) -> tuple[np.ndarray | None, np.ndarray]:
        f, _ = self._archive_values()
        if is_default:
            pool = self._selection_pool()
            indices = self._first_front(criterion, f, pool)
        else:
            inside = self._in_bounds_indices()
            ranking = criterion._ranking(
                self.ctx.archive.extract(inside), problem=self.problem
            )
            tier_array = np.asarray(ranking.tier)
            minimum = np.min(tier_array)
            pool = np.flatnonzero(tier_array == minimum)
            indices = inside[
                self._first_front(
                    criterion,
                    f,
                    pool,
                    values=np.asarray(ranking.values, dtype=float),
                    ranking=ranking,
                )
            ]
        return self._archive_rows(indices)

    def _resolve_criterion(self, criterion: Comparator | None) -> Comparator:
        from saealib.comparator import (
            Comparator,
            Pareto,
        )

        if criterion is None:
            return Pareto()
        if not isinstance(criterion, Comparator):
            raise ValidationError(
                "criterion must be a comparator.Comparator instance or None."
            )
        return criterion

    def _ranking_in_problem_direction(
        self, criterion: Comparator
    ) -> AbstractContextManager[None]:
        from saealib.component._direction import _passing

        return _passing(criterion, self.problem.direction)

    def _archive_values(self) -> tuple[np.ndarray, np.ndarray]:
        archive = self.ctx.archive
        if len(archive) == 0:
            raise ValidationError(
                "Cannot select solutions from a result whose archive is empty."
            )
        f = np.asarray(archive.get_array("f"), dtype=float)
        cv = np.asarray(archive.get_array("cv"), dtype=float)
        return f, cv

    def _in_bounds_indices(self) -> np.ndarray:
        """Return the archive rows a solution may be selected from."""
        return _in_bounds_indices(self.ctx.archive)

    def _feasible_archive_rows(self) -> np.ndarray:
        return _feasible_in_bounds_rows(self.ctx.archive, self.problem)

    def _selection_pool(self) -> np.ndarray:
        return _selection_indices(self.ctx.archive, self.problem)

    def _first_front(
        self,
        criterion: Comparator,
        f: np.ndarray,
        pool: np.ndarray,
        *,
        values: np.ndarray | None = None,
        ranking: Any = None,
    ) -> np.ndarray:
        return _first_front_indices(
            self.ctx.archive,
            criterion,
            f,
            pool,
            values=values,
            ranking=ranking,
        )

    def _archive_row(self, index: int) -> tuple[np.ndarray | None, np.ndarray]:
        x, f = self._archive_rows(np.asarray([index], dtype=int))
        return (None if x is None else x[0], f[0])

    def _archive_rows(
        self, indices: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray]:
        archive = self.ctx.archive
        f = np.array(archive.get_array("f")[indices], dtype=float, copy=True)
        try:
            x = np.array(archive.get_array("x")[indices], dtype=float, copy=True)
        except AttributeError:
            x = None
        return x, f

    @property
    def problem(self):
        """Return the problem referenced by the optimization state."""
        return self.ctx.problem

    @property
    def archive(self):
        """Return the archive referenced by the optimization state."""
        return self.ctx.archive

    @property
    def pareto_archive(self):
        """Return the Pareto archive referenced by the optimization state."""
        return self.ctx.pareto_archive

    @property
    def population(self):
        """Return the population referenced by the optimization state.

        The ``objective_source`` column tells true from predicted rows.
        """
        return self.ctx.population

    @property
    def entropy(self) -> Any:
        """Return the root entropy of the run's stream table."""
        return self.ctx.entropy

    @property
    def seed(self) -> Any:
        """Return an immutable view of the seed the run was given."""
        return self.ctx.seed

    @property
    def derivation_version(self) -> int:
        """Return the version of the stream derivation used by the run."""
        return self.ctx.derivation_version

    @property
    def explicit_seeds(self) -> Mapping[str, Any]:
        """Return a read-only mapping of component positions to explicit seeds."""
        return self.ctx.explicit_seeds

    def history_series(
        self,
        value: str | Callable[[Mapping[str, Any]], float],
        *,
        x: str = "fe",
        table: str | None = None,
        **value_kwargs: Any,
    ) -> HistorySeries:
        """Return one scalar value per recorded history generation.

        Parameters
        ----------
        value : str or callable
            Registered value name, or a callable mapping one history record to
            a scalar. A callable also requires *table*.
        x : {"fe", "gen", "decision_count"}, optional
            Column supplying the independent coordinate.
        table : str, optional
            History table whose records feed a callable *value*.
        **value_kwargs
            Arguments required by the registered value: ``reference_point``
            for ``"hypervolume"``, ``reference_front`` for ``"gd"``,
            ``"gd_plus"``, ``"igd"``, ``"igd_plus"`` and ``"spread"``.

        Returns
        -------
        HistorySeries
            The series and the display names of its two coordinates.

        Raises
        ------
        ValidationError
            If *x* or *value* is unknown, the table the value needs was not
            recorded, or a reference argument has the wrong shape.

        Notes
        -----
        A reference is supplied in the objective space of the problem, the same
        orientation as :attr:`Result.f`. Front and reference are both converted
        to minimize-space before an indicator runs, and neither is normalized,
        so an indicator value keeps raw objective units.

        Indicators read the ``front`` table, a per-generation snapshot of the
        Pareto archive holding objective values alone, with no constraint
        violation column. The archive decides feasibility from the problem's
        constraints, so it admits a solution only when every per-constraint
        violation is zero. While it holds no such solution, constrained
        dominance reduces the front to the lowest-cv solutions and an indicator
        over that generation describes an infeasible front; ``front_size``
        collapsing to a single point is the visible sign.

        ``"best"`` and ``"feasible_ratio"`` use the same constraint-based
        decision, so relaxing the comparator during an epsilon-constrained run
        changes neither; ``min_cv`` describes the population's raw violation.
        Both ``"feasible_ratio"`` and ``"min_cv"`` cover only the population
        rows whose ``objective_source`` marks a true evaluation, and are NaN
        when no row of the population is truly evaluated.
        """
        if x not in _HISTORY_X:
            valid = ", ".join(f'"{name}"' for name in _HISTORY_X_NAMES)
            raise ValidationError(f"x must be one of: {valid}.")
        if self.history is None:
            raise ValidationError(
                "history_series requires execution history, but the result has none. "
                "Record it by passing record=[...] to minimize() or "
                "create_runtime()."
            )

        if isinstance(value, str):
            from saealib._series_values import _HISTORY_VALUES, _builtin_values

            try:
                spec = _HISTORY_VALUES[value]
            except KeyError as exc:
                valid = ", ".join(_HISTORY_VALUES)
                raise ValidationError(
                    f"Unknown history value {value!r}. Choose one of: {valid}."
                ) from exc
            if not self.history.is_enabled(spec.table):
                raise ValidationError(
                    f'history_series value "{value}" requires the '
                    f'"{spec.table}" history table. '
                    "Enable it with record=[...] passed to minimize() "
                    "or create_runtime(), then rerun the optimization."
                )
            y = _builtin_values(self, value, spec, value_kwargs)
            y_name = value
        elif callable(value):
            if table is None:
                raise ValidationError(
                    "A callable history value requires table=... so its "
                    "records can be selected."
                )
            if not self.history.is_enabled(table):
                raise ValidationError(
                    f'history_series callable value requires the "{table}" '
                    "history table. Enable it with "
                    "record=[...] passed to minimize() or "
                    "create_runtime(), then rerun the optimization."
                )
            records = list(self.history.records(table))
            try:
                y = [float(value(record)) for record in records]
                x_values = [float(record[x]) for record in records]
            except KeyError as exc:
                raise ValidationError(
                    f'history table {table!r} is missing the "{x}" column.'
                ) from exc
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValidationError(
                    "A callable history value must return a scalar number."
                ) from exc
            return HistorySeries(
                x=np.asarray(x_values, dtype=float),
                y=np.asarray(y, dtype=float),
                x_name=_HISTORY_X_NAMES[x],
                y_name=getattr(value, "__name__", "callable"),
            )
        else:
            raise ValidationError("value must be a registered name or callable.")

        x_values = self.history.get(spec.table, x)
        return HistorySeries(
            x=np.asarray(x_values, dtype=float).copy(),
            y=np.asarray(y, dtype=float),
            x_name=_HISTORY_X_NAMES[x],
            y_name=y_name,
        )


def _result_from_observation(
    observation: Any,
    history: History | None = None,
    *,
    cause: BaseException | None = None,
) -> Result:
    """Build a result from an observation and an optional history.

    Parameters
    ----------
    observation : saealib.execution.observation.OptimizationState
        Observation a run published. Its ``archive`` is the main archive, so
        every row it holds is truly evaluated; its collections are read-only
        views.
    history : History, optional
        History of the optimization. An observation does not carry one, so it
        is passed separately and stays ``None`` when the run recorded none.

    Returns
    -------
    Result
        ``ctx`` is ``observation``, ``fe``/``gen`` are its counters, and
        ``x``/``f`` are the default-criterion view: the best row for a
        single-objective problem, the non-dominated set for a multi-objective
        one.

    Raises
    ------
    ValidationError
        If the archive of *observation* is empty.
    """
    result = Result(
        x=None,
        f=np.empty((0,), dtype=float),
        fe=int(observation.fe),
        gen=int(observation.gen),
        history=history,
        ctx=observation,
    )
    return result._with_default_view(cause)


Result.history_series = _wrap_keyword_member_check(
    Result.history_series, scope="history", owner="Result.history_series"
)
