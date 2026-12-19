"""Optimization component that runs several optimizations as islands."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

import numpy as np

from saealib.component.tree import build_tree
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import ValidationError
from saealib.execution._optimization_parts import (
    _carries_optimization_role,
    _optimization_parts,
    _position_problems,
)
from saealib.execution.commit import (
    _refuses_injected_rows,
    _same_evaluated_problem,
)
from saealib.execution.driving import (
    Optimizer,
    Proposal,
    StepStatus,
    _optimizer_runtime,
)
from saealib.execution.observation import OptimizationState
from saealib.population.population import (
    OBJECTIVE_SOURCE_COLUMN,
    UNKNOWN_SOURCE_CODE,
)

__all__ = ["Islands"]


class Islands(Optimizer):
    """Run several optimizations as islands and migrate rows between them.

    Each island advances with its own ``step_once()`` in island order, one
    generation per island in a round. Migration selects the best rows of a
    source by that island's comparator and overwrites the worst rows of a
    target by its own comparator, keeping the target rows' candidate IDs.
    Values move only between islands whose problems produce the same evaluated
    row values: the same objective function, evaluation adapter, constraints,
    constraint aggregation and handler, direction, kind of space, number of
    variables, and number of objectives. Bounds may differ when either problem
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
    the rows that arrived.  The target keeps its values in the columns the
    source does not have, and its archives do not change.  A round proposes no
    candidates, so ``apply_results`` is not called.
    """

    _required_children: ClassVar[tuple[str, ...]] = ()
    _assumptions: ClassVar[dict[str, bool]] = {
        "population.accepts_injected_rows": False,
    }

    def __init__(
        self,
        optimizers: Iterable[Optimizer] = (),
        topology: str | Iterable[Iterable[object]] = "ring",
        migration_interval: int = 1,
        migration_size: int = 1,
        *,
        adjacency: Iterable[Iterable[object]] | None = None,
    ) -> None:
        islands = tuple(optimizers)
        for index, island in enumerate(islands):
            if not _carries_optimization_role(island):
                raise ValidationError(
                    f"island {index} must carry the optimization role, not "
                    f"{type(island).__name__}"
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
        super().__init__(strategy=None, initializer=None, termination=None)
        self.islands = islands
        self.migration_interval = int(migration_interval)
        self.migration_size = int(migration_size)
        self._adjacency = self._validate_topology(topology_value)
        self.migration_events: list[tuple[int, int]] = []
        self._last_migrations: dict[tuple[int, int], int] = {}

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
        progress: Any,
        limit: int | None,
    ) -> Proposal:
        """Advance every island to its initial population without migration."""
        del archive, pareto_archive, progress, limit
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
        progress: Any,
        limit: int | None,
    ) -> Proposal:
        """Advance each live island once and check migration after each advance."""
        del archive, pareto_archive, progress, limit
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
        *,
        progress: Any,
    ) -> None:
        """Consume nothing; the islands keep their own results."""
        del results, population, archive, pareto_archive, progress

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
        """Return the diagnostics of migration between the islands."""
        diagnostics: list[Diagnostic] = list(
            super().check_problem(problem, population_size)
        )
        if self.migration_interval <= 0:
            return tuple(diagnostics)
        tree = build_tree(self)
        parts = _optimization_parts(tree)
        problems = _position_problems(tree, problem)
        edges = [
            (int(source), int(target))
            for source, target in np.argwhere(self._adjacency)
        ]
        for index in sorted({target for _, target in edges}):
            island_position = tree.position_of(self.islands[index])
            refusal = _refuses_injected_rows(parts[island_position])
            if refusal is not None:
                component = tree[refusal]
                message = (
                    f"{type(component).__name__} at {refusal} declares "
                    "population.accepts_injected_rows=False, so the optimization "
                    f"at {island_position} cannot take rows from outside"
                )
                diagnostics.append(
                    Diagnostic(
                        severity=Severity.ERROR,
                        code="optimization_takes_no_rows",
                        message=message,
                        path=refusal,
                    )
                )
        for source, target in edges:
            left_position = tree.position_of(self.islands[source])
            right_position = tree.position_of(self.islands[target])
            left = problems[left_position]
            right = problems[right_position]
            if _same_evaluated_problem(left, right):
                continue
            message = (
                f"migration edge ({source}, {target}) joins islands whose "
                "problems differ in their objective function, evaluation "
                "adapter, constraints, constraint aggregation, constraint "
                "handler, direction, space, dimension, or number of objectives"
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
        """Collect every ready edge, then write all migrations."""
        observations = [island.observation for island in self.islands]
        live = [observation.finish_reason is None for observation in observations]
        migrations: list[tuple[int, np.ndarray, dict[str, np.ndarray], Any]] = []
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
                source_population = _copy_population(
                    observations[source_index].population
                )
                target_population = _copy_population(
                    observations[target_index].population
                )
                count = min(
                    self.migration_size,
                    len(source_population),
                    len(target_population),
                )
                if count:
                    best = self.islands[source_index].comparator.sort_population(
                        source_population
                    )[:count]
                    worst = self.islands[target_index].comparator.sort_population(
                        target_population
                    )[-count:]
                    values = _migration_values(
                        edge, source_population, target_population, best
                    )
                    genome = source_population.genomes.take(best)
                    migrations.append((target_index, worst.copy(), values, genome))
                last[edge] = generation
                events.append(edge)
        self._last_migrations = last
        self.migration_events = events
        for target_index, worst, values, genome in migrations:
            _state_of(self.islands[target_index])._place_rows(
                worst, values, genome=genome
            )


def _state_of(island: Any) -> Any:
    """Return what the run keeps for one island."""
    return _optimizer_runtime(island)._optimization_for_component(island)


def _copy_population(population: Any) -> Any:
    """Return a detached copy of a published population view."""
    return population.extract(np.arange(len(population), dtype=np.intp))


def _migration_values(
    edge: tuple[int, int], source: Any, target: Any, indices: np.ndarray
) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {}
    for name, target_attr in target.schema.items():
        if name in {"id", "x"}:
            continue
        if name not in source.schema:
            if name == OBJECTIVE_SOURCE_COLUMN:
                values[name] = np.full(
                    (len(indices), *target_attr.shape),
                    UNKNOWN_SOURCE_CODE,
                    dtype=target_attr.dtype,
                )
            continue
        source_values = source.get_array(name)[indices]
        expected_shape = (len(indices), *target_attr.shape)
        if source_values.shape != expected_shape:
            raise ValidationError(
                f"migration {edge}: column {name!r} shape {source_values.shape!r} "
                f"does not match target schema shape {expected_shape!r}"
            )
        values[name] = np.asarray(source_values, dtype=target_attr.dtype).copy()
    return values
