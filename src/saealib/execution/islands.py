"""Optimization component that runs several optimizations as islands."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

import numpy as np

from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.component.roles import roles_of
from saealib.component.tree import build_tree
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import ValidationError
from saealib.execution._violation_values import (
    hand_over_personal_bests,
    handover_columns,
)
from saealib.execution.commit import (
    ReplaceInPopulation,
    position_problems,
    refuses_injected_rows,
    same_evaluated_problem,
)
from saealib.execution.observation import OptimizationState
from saealib.execution.optimizer import (
    OPTIMIZATION_ROLE,
    Optimizer,
)
from saealib.execution.step_status import (
    StepStatus,
)
from saealib.population._population import _rows_with_value
from saealib.problem import Problem
from saealib.registry import register
from saealib.strategy import Proposal

__all__ = ["Islands"]


def _is_optimization(component: Any) -> bool:
    return any(role is OPTIMIZATION_ROLE for role in roles_of(type(component)))


@register("execution.Islands")
class Islands(Optimizer):
    """Run several optimizations as islands and migrate rows between them.

    Each island advances with its own ``step_once()`` in island order, one
    generation per island in a round. Migration selects the best rows of a
    source by that island's comparator and overwrites the worst rows of a
    target by its own comparator with rows carrying the source candidate IDs.
    When the target already holds the same point, its row is kept and the
    source ID is recorded as an alias of it.
    Values move only between islands whose problems produce the same raw
    evaluated row values: the same objective function, evaluation adapter,
    constraints, direction, kind of space, number of variables, and number of
    objectives. Bounds may differ when either problem
    was derived with other bounds; a moved row may then lie outside the target
    island's range.

    The component has no strategy, initializer, or comparator of its own and
    publishes empty collections. Its own ``termination`` condition stops the
    root before the islands finish, and once every island has finished the root
    finishes with ``children_finished``. Its islands are the optimizations in
    ``islands``; hand candidates to one of them, since what this component
    itself receives reaches no island.

    Parameters
    ----------
    optimizers : iterable of Optimizer, optional
        Configured optimizations, one per island.
    topology : {"ring", "fully_connected"} or array-like, optional
        Directed migration topology. An array-like value is an explicit
        adjacency matrix, where a true entry ``[source, target]`` enables
        migration in that direction.
    migration_interval : int, optional
        Migration period in generations. Non-positive values disable migration.
    migration_size : int, optional
        Number of individuals sent along each enabled edge.
    adjacency : array-like, optional
        Explicit adjacency matrix, as an alternative to ``topology``.

    Attributes
    ----------
    islands : tuple of Optimizer
        The islands; read the result of each from its ``observation``.
    migration_events : list of (int, int)
        Source and target of every migration of the run, in order.

    Notes
    -----
    Migration is checked after every single advance of an island.  The events of
    an island's generation show its population as that generation left it, also
    when rows move into it later in the same round; its ``observation`` shows
    the rows that arrived.  A column of the target that the source does
    not have returns to its declared default.  A true evaluation row that
    moves enters the target's main archive, and its Pareto archive only when
    the row lies inside the target's bounds; a predicted row stays in the
    population.  A round proposes no candidates, so ``apply_results`` is not
    called.
    """

    _required_children: ClassVar[tuple[str, ...]] = ()
    _assumptions: ClassVar[dict[str, bool]] = {
        "population.accepts_injected_rows": False,
        "archive.accepts_injected_rows": False,
    }

    def __init__(
        self,
        optimizers: Iterable[Optimizer] = (),
        topology: str | Iterable[Iterable[object]] = "ring",
        migration_interval: int = 1,
        migration_size: int = 1,
        *,
        adjacency: Iterable[Iterable[object]] | None = None,
        problem: Problem | None = None,
    ) -> None:
        islands = tuple(optimizers)
        for index, island in enumerate(islands):
            if not _is_optimization(island):
                raise ValidationError(
                    f"island {index} must carry the optimization role, not "
                    f"{_component_name(island)}"
                )
        if isinstance(migration_interval, (bool, np.bool_)) or not isinstance(
            migration_interval, (int, np.integer)
        ):
            raise ValidationError("migration_interval must be an integer")
        if (
            isinstance(migration_size, (bool, np.bool_))
            or not isinstance(migration_size, (int, np.integer))
            or migration_size <= 0
        ):
            raise ValidationError("migration_size must be a positive integer")
        if adjacency is not None and not (
            isinstance(topology, str) and topology == "ring"
        ):
            raise ValidationError("specify either topology or adjacency, not both")
        topology_value = adjacency if adjacency is not None else topology
        super().__init__(problem, strategy=None, initializer=None, termination=None)
        self.islands = islands
        self.migration_interval = int(migration_interval)
        self.migration_size = int(migration_size)
        self._adjacency = self._validate_topology(topology_value)
        self.topology: Any = (
            topology_value
            if isinstance(topology_value, str)
            else self._adjacency.tolist()
        )
        self.migration_events: list[tuple[int, int]] = []
        self._last_migrations: dict[tuple[int, int], int] = {}

    @property
    def _registry_spec(self) -> dict[str, Any]:
        """Return a serializable spec holding the islands and migration settings."""
        from saealib.registry import _find_registered_name

        return {
            "type": _find_registered_name(type(self)) or type(self).__name__,
            "params": {
                "optimizers": list(self.islands),
                "topology": self.topology,
                "migration_interval": self.migration_interval,
                "migration_size": self.migration_size,
            },
        }

    def _validate_topology(
        self, topology: str | Iterable[Iterable[object]]
    ) -> np.ndarray:
        n_islands = len(self.islands)
        if isinstance(topology, str):
            if topology not in {"ring", "fully_connected"}:
                raise ValidationError(f"invalid island topology: {topology!r}")
            if topology == "ring":
                adjacency = np.zeros((n_islands, n_islands), dtype=bool)
                if n_islands > 1:
                    adjacency[
                        np.arange(n_islands),
                        (np.arange(n_islands) + 1) % n_islands,
                    ] = True
                return adjacency
            adjacency = np.ones((n_islands, n_islands), dtype=bool)
            np.fill_diagonal(adjacency, False)
            return adjacency
        try:
            adjacency = np.asarray(topology)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "explicit topology must be a square adjacency matrix"
            ) from exc
        if adjacency.ndim != 2 or adjacency.shape != (n_islands, n_islands):
            raise ValidationError(
                "explicit topology shape must match the number of optimizers"
            )
        if adjacency.dtype.kind not in "biuf":
            raise ValidationError(
                "explicit topology must contain numeric or boolean values"
            )
        if not np.all(np.isfinite(adjacency)):
            raise ValidationError("explicit topology cannot contain non-finite values")
        return adjacency.astype(bool, copy=True)

    def initialize(
        self,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        *,
        limit: int | None,
    ) -> Proposal:
        """Advance every island to its initial population without migration."""
        del archive, pareto_archive, limit
        self.migration_events = []
        self._last_migrations = {}
        for island in self.islands:
            island.step_once()
        return Proposal(candidates=population.empty_like())

    def propose(
        self,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        *,
        limit: int | None,
    ) -> Proposal:
        """Advance each live island once and check migration after each advance."""
        del archive, pareto_archive, limit
        for island in self.islands:
            if island.observation.finish_reason is not None:
                continue
            status = island.step_once()
            if self.migration_interval > 0 and status is StepStatus.ADVANCED:
                self._migrate_ready()
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        pareto_archive: Any,
    ) -> Any:
        """Consume nothing and keep the population; the islands own their results."""
        del results, archive, pareto_archive
        return population

    def should_stop(self, observation: OptimizationState) -> bool:
        """Return whether the islands' own stop condition holds.

        An islands root with no islands has nothing left to advance.  Otherwise
        its termination condition decides, and the runtime ends it with
        ``children_finished`` once every island has finished.
        """
        if not self.islands:
            return True
        return super().should_stop(observation)

    def check_problem(
        self, problem: Any, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Return the diagnostics of the islands and their migration."""
        from saealib.execution._optimization_parts import (
            _explicit_problem,
            _optimization_parts,
        )
        from saealib.execution.preparation._components import _max_fe_diagnostics

        diagnostics: list[Diagnostic] = list(
            super().check_problem(problem, population_size)
        )
        tree = build_tree(self)
        problems = position_problems(tree, problem)
        parts = _optimization_parts(tree)

        def check_islands(islands: Iterable[Any]) -> None:
            for island in islands:
                if _explicit_problem(island) is not None:
                    continue
                position = tree.position_of(island)
                part = parts.get(position)
                if part is None:
                    continue
                from saealib.component._access import declaration_problem

                with declaration_problem(problems[position]):
                    diagnostics.extend(_max_fe_diagnostics(part, problems[position]))
                if isinstance(island, Islands):
                    check_islands(island.islands)

        check_islands(self.islands)
        if self.migration_interval <= 0:
            return tuple(diagnostics)
        edges = [
            (int(source), int(target))
            for source, target in np.argwhere(self._adjacency)
        ]
        for index in sorted({target for _, target in edges}):
            island = self.islands[index]
            island_position = tree.position_of(island)
            inner_refusal = refuses_injected_rows(island)
            if inner_refusal is not None:
                refusal_path = type(island_position)(
                    *island_position.parts, *inner_refusal.parts
                )
                component = tree[refusal_path]
                message = (
                    f"{_component_name(component)} at {refusal_path} declares "
                    "population.accepts_injected_rows=False or "
                    "accepts_population_change=False, so the optimization "
                    f"at {island_position} cannot take rows from outside"
                )
                diagnostics.append(
                    Diagnostic(
                        severity=Severity.ERROR,
                        code="optimization_takes_no_rows",
                        message=message,
                        path=refusal_path,
                    )
                )
        for source, target in edges:
            left_position = tree.position_of(self.islands[source])
            right_position = tree.position_of(self.islands[target])
            left = problems[left_position]
            right = problems[right_position]
            if same_evaluated_problem(left, right):
                continue
            message = (
                f"migration edge ({source}, {target}) joins islands whose "
                "problems differ in their objective function, evaluation "
                "adapter, constraints, direction, space, dimension, or number "
                "of objectives"
            )
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="island_problem_mismatch",
                    message=message,
                    path=right_position,
                )
            )
        return tuple(diagnostics)

    def _migrate_ready(self) -> None:
        """Collect every ready edge without overwriting earlier picks, then apply."""
        observations = [island.observation for island in self.islands]
        live = [observation.finish_reason is None for observation in observations]
        migrations: list[tuple[int, ReplaceInPopulation]] = []
        used_ids_by_target: dict[int, set[int]] = {}
        events = list(self.migration_events)
        last = dict(self._last_migrations)
        for source, target in np.argwhere(self._adjacency):
            source_index, target_index = int(source), int(target)
            if not live[source_index] or not live[target_index]:
                continue
            generation = min(
                observations[source_index].gen, observations[target_index].gen
            )
            generation -= generation % self.migration_interval
            edge = (source_index, target_index)
            if generation > last.get(edge, 0):
                source_population = self._handed_over_population(source_index)
                target_population = self._handed_over_population(target_index)
                target_ids = np.asarray(
                    target_population.get_array("id"), dtype=np.int64
                )
                used = used_ids_by_target.setdefault(target_index, set())
                ranked_target = self.islands[target_index].comparator.sort_population(
                    target_population
                )
                available = np.array(
                    [idx for idx in ranked_target if int(target_ids[idx]) not in used],
                    dtype=np.intp,
                )
                valued = _rows_with_value(source_population)
                count = min(
                    self.migration_size,
                    int(np.count_nonzero(valued)),
                    len(available),
                )
                if count:
                    ranked = self.islands[source_index].comparator.sort_population(
                        source_population
                    )
                    best = ranked[valued[ranked]][:count]
                    worst = available[-count:]
                    rows = source_population.extract(best)
                    ids = target_ids[worst].copy()
                    used.update(int(cid) for cid in ids)
                    migrations.append(
                        (target_index, ReplaceInPopulation(ids=ids, rows=rows))
                    )
                last[edge] = generation
                events.append(edge)
        self._last_migrations = last
        self.migration_events = events
        for target_index, command in migrations:
            self.islands[target_index].request(command)

    def _handed_over_population(self, index: int) -> Any:
        """Return an island's rows, those without a value as their personal best."""
        population = _copy_population(self.islands[index].observation.population)
        hand_over_personal_bests(population, handover_columns(population.schema))
        return population


def _copy_population(population: Any) -> Any:
    """Return a detached copy of a published population view."""
    return population.extract(np.arange(len(population), dtype=np.intp))


_publish_public_module("saealib", [Islands])
