"""Particle Swarm Optimization module."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from saealib.algorithms.base import (
    Algorithm,
    _driver_bounds,
)
from saealib.comparators import Comparator
from saealib.component.parameters import runtime_parameters
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ValidationError
from saealib.population import Archive, Population, PopulationAttribute
from saealib.problem import Problem, ProblemView
from saealib.registry import register
from saealib.space.representation import RepresentationSpec

if TYPE_CHECKING:
    from saealib.feedback import FeedbackResult


def _particle_columns(problem: Problem) -> list[PopulationAttribute]:
    """Return the columns that hold one particle's state."""
    return [
        PopulationAttribute("velocity", np.float64, (problem.dim,), 0.0),
        PopulationAttribute("pbest_x", np.float64, (problem.dim,), np.nan),
        PopulationAttribute("pbest_f", np.float64, (problem.n_obj,), np.nan),
        PopulationAttribute("pbest_cv", np.float64, (), np.nan),
        PopulationAttribute("pbest_g", np.float64, (problem.n_constraints,), np.nan),
        PopulationAttribute("pbest_source", np.uint8, (), 255),
    ]


def _origin_codes(rows: Population, column: str) -> np.ndarray:
    """Return one row's objective source codes, defaulting to true."""
    if column in rows.schema:
        return np.asarray(rows.get_array(column), dtype=np.uint8).copy()
    return np.zeros(len(rows), dtype=np.uint8)


def _pbest_state(rows: Population) -> tuple[Any, ...]:
    names = ("pbest_x", "pbest_f", "pbest_cv", "pbest_g")
    return (
        *(rows.get_array(name).copy() for name in names),
        _origin_codes(rows, "pbest_source"),
    )


def _initialised_pbest(
    current: tuple[Any, ...], pbest: tuple[Any, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the personal bests, the unset ones taken from particles with a value."""
    uninit = np.isnan(pbest[1]).any(axis=-1) & ~np.isnan(current[1]).any(axis=-1)
    result = [np.array(array, copy=True) for array in pbest]
    for target, value in zip(result, current, strict=True):
        target[uninit] = value[uninit]
    return result[0], result[1], result[2], result[3], result[4]


def _moved_positions(
    v: np.ndarray,
    x: np.ndarray,
    pbest_x: np.ndarray,
    leader: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    *,
    w: float,
    c1: float,
    c2: float,
    v_max: float | None,
    repair: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the next velocities of the swarm and its repaired positions.

    The velocity is clamped when ``v_max`` is set, and the clamped value is kept
    even when the repair moves the position further.  Positions are repaired
    through the algorithm's shared candidate repair.
    """
    v_new = w * v + c1 * r1 * (pbest_x - x) + c2 * r2 * (leader - x)
    if v_max is not None:
        v_new = np.clip(v_new, -v_max, v_max)
    x_new = x + v_new
    x_new = repair(x_new)
    return v_new, x_new


def _updated_pbest(
    new: tuple[np.ndarray, np.ndarray, np.ndarray],
    pbest: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    comparator: Comparator,
    *,
    template: Population,
    g_new: np.ndarray,
    source_new: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the personal bests after comparing all new rows at once."""
    x_new, f_new, cv_new = new
    pbest_x, pbest_f, pbest_cv, pbest_g, pbest_source = pbest
    uninit = np.any(np.isnan(pbest_f), axis=1)
    valid_new = ~np.any(np.isnan(f_new), axis=1)
    initialize = valid_new & uninit
    pairs = (
        (pbest_x, x_new),
        (pbest_f, f_new),
        (pbest_cv, cv_new),
        (pbest_g, g_new),
        (pbest_source, source_new),
    )
    for target, value in pairs:
        target[initialize] = value[initialize]
    candidates = np.flatnonzero(valid_new & ~uninit)
    if not len(candidates):
        return pbest_x, pbest_f, pbest_cv, pbest_g, pbest_source
    m = len(candidates)
    data = {
        "x": np.concatenate([x_new[candidates], pbest_x[candidates]]),
        "f": np.concatenate([f_new[candidates], pbest_f[candidates]]),
        "g": np.concatenate([g_new[candidates], pbest_g[candidates]]),
        "cv": np.concatenate([cv_new[candidates], pbest_cv[candidates]]),
    }
    pair = template.empty_like(capacity=2 * m)
    if "id" in pair.schema:
        source_ids = template.get_array("id")
        ids = np.empty(2 * m, dtype=np.int64)
        for position, i in enumerate(candidates):
            current_id = max(int(source_ids[i]) if i < len(source_ids) else 0, 0)
            ids[position] = current_id
            ids[m + position] = current_id
        data["id"] = ids
    pair._extend_internal(data, preserve_ids=True, allow_duplicate_ids=True)
    updates = [
        i
        for position, i in enumerate(candidates)
        if comparator.compare_population(pair, position, m + position) == -1
    ]
    if updates:
        chosen = np.asarray(updates, dtype=np.intp)
        for target, value in pairs:
            target[chosen] = value[chosen]
    return pbest_x, pbest_f, pbest_cv, pbest_g, pbest_source


def _pso_problem_refusal(problem: Problem | ProblemView) -> str | None:
    """Return why a driven swarm cannot optimise ``problem``, or ``None``."""
    if problem.n_obj != 1:
        return (
            f"a driven PSO optimises one objective, and the problem has {problem.n_obj}"
        )
    if problem.integer_mask.any() or problem.categorical_mask.any():
        return (
            "a driven PSO moves continuous particle positions, and the "
            "problem has integer or categorical variables"
        )
    return None


@register()
@runtime_parameters("w")
class PSO(Algorithm):
    """
    Particle Swarm Optimization (PSO) for single-objective problems.

    The global best (leader) is selected from the personal bests of all
    particles using ``ctx.comparator``, so the ranking adapts automatically
    to any single-objective Comparator.

    A particle that got no value still moves. It keeps its personal best, and
    its row holds NaN in ``f`` and ``g`` and an infinite ``cv``. A subclass that
    overrides :meth:`tell` receives only generations in which the feedback
    builder returns a row for every particle.

    Multi-objective PSO (MOPSO) requires a dedicated subclass with a
    separate Pareto archive for leader selection.

    Attributes
    ----------
    w : float
        Inertia weight.
    c1 : float
        Cognitive coefficient (personal best attraction).
    c2 : float
        Social coefficient (global best attraction).
    v_max : float or None
        Maximum velocity magnitude per dimension. ``None`` disables clamping.

    References
    ----------
    :cite:`kennedy1995pso`: Kennedy, J., & Eberhart, R. (1995). Particle
    swarm optimization. *Proceedings of the IEEE International Conference
    on Neural Networks (ICNN)*, 4, 1942-1948.

    :cite:`shi1998inertia`: Shi, Y., & Eberhart, R. (1998). A modified
    particle swarm optimizer. *Proceedings of the IEEE International
    Conference on Evolutionary Computation (ICEC)*, 69-73. (Introduces
    the inertia weight ``w`` used here.)
    """

    _derived_cv_columns: ClassVar[dict[str, tuple[str, str, str, str]]] = {
        "pbest_cv": ("pbest_g", "pbest_x", "pbest_f", "pbest_source")
    }

    _handover_columns: ClassVar[dict[str, str]] = {
        "x": "pbest_x",
        "f": "pbest_f",
        "g": "pbest_g",
        "cv": "pbest_cv",
        "objective_source": "pbest_source",
    }

    def __init__(
        self,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        v_max: float | None = None,
    ):
        """
        Initialize PSO.

        Parameters
        ----------
        w : float, optional
            Inertia weight. Defaults to 0.7.
        c1 : float, optional
            Cognitive coefficient. Defaults to 1.5.
        c2 : float, optional
            Social coefficient. Defaults to 1.5.
        v_max : float or None, optional
            Maximum velocity per dimension. Defaults to ``None`` (no clamping).
        """
        super().__init__()
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.v_max = v_max

    _requires_full_population = True
    _takes_rows_without_value = True
    _representation_requirement = RepresentationSpec(kind="vector")

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the particle-state columns the driven collections carry."""
        return _particle_columns(problem)

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Refuse a bound problem the swarm does not drive before entry."""
        del population_size
        refusal = _pso_problem_refusal(problem)
        if refusal is not None:
            return (
                Diagnostic(
                    severity=Severity.ERROR,
                    code="component_protocol_mismatch",
                    message=refusal,
                    path=ContractPath(components=("algorithm",)),
                    resolutions=(
                        "Use a single-objective continuous problem for a driven PSO.",
                    ),
                ),
            )
        _driver_bounds(cast(Any, problem))
        return ()

    def ask(
        self,
        population: Population,
        archive: Archive,
        *,
        n_offspring: int | None,
        comparator: Comparator,
    ) -> Population:
        """Return one moved particle per row of the working population.

        Particles without a value hold NaN in ``f`` and an infinite ``cv``, so
        an override ranks rows with ``comparator``; ``np.argmin`` of ``f`` would
        return such a row.
        """
        del archive, n_offspring
        popsize = len(population)
        x, f, g, cv = (
            population.get_array(name).copy() for name in ("x", "f", "g", "cv")
        )
        v = population.get_array("velocity").copy()
        pbest_x, pbest_f, pbest_cv, pbest_g, pbest_source = _initialised_pbest(
            (x, f, cv, g, _origin_codes(population, "objective_source")),
            _pbest_state(population),
        )
        leader = self._leader(
            population, pbest_x, pbest_f, pbest_cv, pbest_g, comparator
        )
        unset = np.isnan(pbest_f).any(axis=1, keepdims=True)
        attraction = np.where(unset, x, pbest_x)

        r1 = self.rng.uniform(0.0, 1.0, size=(popsize, self.problem.dim))
        r2 = self.rng.uniform(0.0, 1.0, size=(popsize, self.problem.dim))

        v_new, x_new = _moved_positions(
            v,
            x,
            attraction,
            x if leader is None else leader,
            r1,
            r2,
            w=self.w,
            c1=self.c1,
            c2=self.c2,
            v_max=self.v_max,
            repair=self.repair_candidate,
        )

        candidates = population.empty_like(capacity=popsize)
        data = {
            "x": x_new,
            "f": np.full((popsize, self.problem.n_obj), np.nan),
            "g": np.zeros((popsize, self.problem.n_constraints)),
            "cv": np.zeros(popsize),
            "velocity": v_new,
            "pbest_x": pbest_x,
            "pbest_f": pbest_f,
            "pbest_cv": pbest_cv,
            "pbest_g": pbest_g,
        }
        if "pbest_source" in candidates.schema:
            data["pbest_source"] = pbest_source
        candidates.extend(data)
        return candidates

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: FeedbackResult,
        *,
        comparator: Comparator,
    ) -> None:
        """Write the next particle state in particle order into the population.

        A particle without a value takes its new position and velocity and keeps
        its personal best.
        """
        del feedback
        ids = np.asarray(offspring.get_array("id"), dtype=np.int64)
        if len(offspring) != len(population):
            raise ValidationError(
                "a driven particle swarm updates every particle, so a generation "
                f"covers the {len(population)} particles of the swarm and the "
                f"feedback covers {len(offspring)} rows"
            )
        if np.any(ids < 0) or np.unique(ids).size != ids.size:
            raise ValidationError(
                "a driven particle swarm restores the particle order from the "
                "candidate ids, so the offspring ids must be assigned and unique"
            )
        particles = offspring.extract(np.argsort(ids))
        new = cast(
            tuple[np.ndarray, np.ndarray, np.ndarray],
            tuple(particles.get_array(name) for name in ("x", "f", "cv")),
        )
        pbest_x, pbest_f, pbest_cv, pbest_g, pbest_source = _updated_pbest(
            new,
            _pbest_state(particles),
            comparator,
            template=population,
            g_new=particles.get_array("g"),
            source_new=_origin_codes(particles, "objective_source"),
        )
        updated = {
            "pbest_x": pbest_x,
            "pbest_f": pbest_f,
            "pbest_cv": pbest_cv,
            "pbest_g": pbest_g,
        }
        if "pbest_source" in particles.schema:
            updated["pbest_source"] = pbest_source
        particles.update_rows(np.arange(len(particles)), updated)
        population.clear()
        population._extend_internal(particles, preserve_ids=True)

    def _leader(
        self,
        population: Population,
        pbest_x: np.ndarray,
        pbest_f: np.ndarray,
        pbest_cv: np.ndarray,
        pbest_g: np.ndarray,
        comparator: Comparator,
    ) -> np.ndarray | None:
        """Return the position of the best personal best, or ``None`` if none is set.

        The ranking population carries the particle ids, so ranking one
        generation's personal bests consumes no candidate ids.
        """
        known = np.flatnonzero(~np.isnan(pbest_f).any(axis=1))
        if not len(known):
            return None
        ranking = population.empty_like(capacity=len(known))
        ranking._extend_internal(
            {
                "x": pbest_x[known],
                "f": pbest_f[known],
                "g": pbest_g[known],
                "cv": pbest_cv[known],
                "id": population.get_array("id")[known],
            },
            preserve_ids=True,
        )
        sorted_idx = comparator.sort_population(ranking)
        return pbest_x[known[sorted_idx[0]]]
