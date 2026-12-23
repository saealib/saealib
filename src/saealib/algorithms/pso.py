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
    """Return the four columns that hold one particle's state."""
    return [
        PopulationAttribute(
            name="velocity", dtype=np.float64, shape=(problem.dim,), default=0.0
        ),
        PopulationAttribute(
            name="pbest_x", dtype=np.float64, shape=(problem.dim,), default=np.nan
        ),
        PopulationAttribute(
            name="pbest_f", dtype=np.float64, shape=(problem.n_obj,), default=np.nan
        ),
        PopulationAttribute(
            name="pbest_cv", dtype=np.float64, shape=(), default=np.nan
        ),
        PopulationAttribute(
            name="pbest_g",
            dtype=np.float64,
            shape=(problem.n_constraints,),
            default=np.nan,
        ),
        PopulationAttribute(
            name="pbest_source",
            dtype=np.uint8,
            shape=(),
            default=255,
        ),
    ]


def _origin_codes(rows: Population, column: str) -> np.ndarray:
    """Return one row's objective source codes, defaulting to true."""
    from saealib.feedback import OBJECTIVE_SOURCE_CODES, TRUE

    if column in rows.schema:
        return np.asarray(rows.get_array(column), dtype=np.uint8).copy()
    return np.full(len(rows), OBJECTIVE_SOURCE_CODES[TRUE], dtype=np.uint8)


def _initialised_pbest(
    x: np.ndarray,
    f: np.ndarray,
    cv: np.ndarray,
    g: np.ndarray,
    source: np.ndarray,
    pbest_x: np.ndarray,
    pbest_f: np.ndarray,
    pbest_cv: np.ndarray,
    pbest_g: np.ndarray,
    pbest_source: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the personal bests with unevaluated particles taken from the swarm."""
    uninit = np.isnan(pbest_f).any(axis=-1)
    pbest_x = pbest_x.copy()
    pbest_f = pbest_f.copy()
    pbest_cv = pbest_cv.copy()
    pbest_g = pbest_g.copy()
    pbest_source = pbest_source.copy()
    pbest_x[uninit] = x[uninit]
    pbest_f[uninit] = f[uninit]
    pbest_cv[uninit] = cv[uninit]
    pbest_g[uninit] = g[uninit]
    pbest_source[uninit] = source[uninit]
    return pbest_x, pbest_f, pbest_cv, pbest_g, pbest_source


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
    x_new: np.ndarray,
    f_new: np.ndarray,
    cv_new: np.ndarray,
    pbest_x: np.ndarray,
    pbest_f: np.ndarray,
    pbest_cv: np.ndarray,
    pbest_g: np.ndarray,
    comparator: Comparator,
    *,
    template: Population,
    g_new: np.ndarray,
    source_new: np.ndarray,
    pbest_source: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the personal bests after comparing all new rows at once."""
    uninit = np.any(np.isnan(pbest_f), axis=1)
    valid_new = ~np.any(np.isnan(f_new), axis=1)
    initialize = valid_new & uninit
    pbest_x[initialize] = x_new[initialize]
    pbest_f[initialize] = f_new[initialize]
    pbest_cv[initialize] = cv_new[initialize]
    pbest_g[initialize] = g_new[initialize]
    pbest_source[initialize] = source_new[initialize]
    candidates = np.flatnonzero(valid_new & ~uninit)
    if len(candidates) == 0:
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
            current_id = int(source_ids[i]) if i < len(source_ids) else 0
            if current_id < 0:
                current_id = 0
            ids[position] = current_id
            ids[m + position] = current_id
        data["id"] = ids
    pair._extend_internal(data, preserve_ids=True, allow_duplicate_ids=True)
    updates: list[int] = []
    for position, i in enumerate(candidates):
        if comparator.compare_population(pair, position, m + position) == -1:
            updates.append(i)
    if updates:
        chosen = np.asarray(updates, dtype=np.intp)
        pbest_x[chosen] = x_new[chosen]
        pbest_f[chosen] = f_new[chosen]
        pbest_cv[chosen] = cv_new[chosen]
        pbest_g[chosen] = g_new[chosen]
        pbest_source[chosen] = source_new[chosen]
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

    # PSO's tell operation updates particle state row-for-row.  A
    # pre-selection strategy may evaluate only a subset, but shrinking the
    # particle population to that subset would silently change the algorithm's
    # state dimension.  The canonical tell view therefore retains the full
    # proposal for this built-in algorithm.
    tell_requires_full_proposal = True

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
        """Return one moved particle per row of the working population."""
        del archive, n_offspring
        _ = _driver_bounds(self.problem)
        popsize = len(population)
        x = population.get_array("x").copy()
        f = population.get_array("f").copy()
        g = population.get_array("g").copy()
        cv = population.get_array("cv").copy()
        v = population.get_array("velocity").copy()
        pbest_x = population.get_array("pbest_x").copy()
        pbest_f = population.get_array("pbest_f").copy()
        pbest_cv = population.get_array("pbest_cv").copy()
        pbest_g = population.get_array("pbest_g").copy()
        pbest_source = _origin_codes(population, "pbest_source")
        source = _origin_codes(population, "objective_source")

        pbest_x, pbest_f, pbest_cv, pbest_g, pbest_source = _initialised_pbest(
            x,
            f,
            cv,
            g,
            source,
            pbest_x,
            pbest_f,
            pbest_cv,
            pbest_g,
            pbest_source,
        )
        leader = self._leader(
            population, pbest_x, pbest_f, pbest_cv, pbest_g, comparator
        )

        r1 = self.rng.uniform(0.0, 1.0, size=(popsize, self.problem.dim))
        r2 = self.rng.uniform(0.0, 1.0, size=(popsize, self.problem.dim))

        v_new, x_new = _moved_positions(
            v,
            x,
            pbest_x,
            leader,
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
        """Write the next particle state in particle order into the population."""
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
        pbest_x, pbest_f, pbest_cv, pbest_g, pbest_source = _updated_pbest(
            particles.get_array("x"),
            particles.get_array("f"),
            particles.get_array("cv"),
            particles.get_array("pbest_x").copy(),
            particles.get_array("pbest_f").copy(),
            particles.get_array("pbest_cv").copy(),
            particles.get_array("pbest_g").copy(),
            comparator,
            template=population,
            g_new=particles.get_array("g"),
            source_new=_origin_codes(particles, "objective_source"),
            pbest_source=_origin_codes(particles, "pbest_source"),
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
    ) -> np.ndarray:
        """Return the position of the best personal best of the swarm.

        The ranking population carries the particle ids, so ranking one
        generation's personal bests consumes no candidate ids.
        """
        popsize = len(pbest_x)
        ranking = population.empty_like(capacity=popsize)
        ranking._extend_internal(
            {
                "x": pbest_x,
                "f": pbest_f,
                "g": pbest_g,
                "cv": pbest_cv,
                "id": population.get_array("id"),
            },
            preserve_ids=True,
        )
        sorted_idx = comparator.sort_population(ranking)
        return pbest_x[sorted_idx[0]]
