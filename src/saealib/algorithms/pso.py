"""Particle Swarm Optimization module."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from saealib.algorithms.base import (
    AskTellAlgorithm,
    ProposalRequest,
    _AlgorithmComponent,
    _ColumnDeclarer,
    _driver_bounds,
    algorithm_context,
)
from saealib.callback import PostAskEvent
from saealib.comparators import Comparator
from saealib.component.parameters import runtime_parameters
from saealib.core.contracts import (
    ComponentContract,
    FeedbackBatch,
    FeedbackRequirement,
    ProposalBatch,
    ProposalRelations,
    ServiceRequirement,
)
from saealib.core.state import POPULATIONS_MAIN, StatePatch, StateView
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, Population, PopulationAttribute
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem import Problem, ProblemView
from saealib.registry import register
from saealib.space import BoundsService
from saealib.space.representation import RepresentationSpec

if TYPE_CHECKING:
    from saealib.policies.feedback import FeedbackResult


class _LeaderContext(Protocol):
    """Capabilities required to construct and rank PSO personal bests."""

    @property
    def population(self) -> Population: ...

    @property
    def problem(self) -> Problem: ...

    @property
    def comparator(self) -> Comparator: ...

    @property
    def dim(self) -> int: ...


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
    ]


def _initialised_pbest(
    x: np.ndarray,
    f: np.ndarray,
    cv: np.ndarray,
    pbest_x: np.ndarray,
    pbest_f: np.ndarray,
    pbest_cv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the personal bests with unevaluated particles taken from the swarm."""
    uninit = np.isnan(pbest_f).any(axis=-1)
    pbest_x = pbest_x.copy()
    pbest_f = pbest_f.copy()
    pbest_cv = pbest_cv.copy()
    pbest_x[uninit] = x[uninit]
    pbest_f[uninit] = f[uninit]
    pbest_cv[uninit] = cv[uninit]
    return pbest_x, pbest_f, pbest_cv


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
    problem: Problem,
    bounds: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the next velocities of the swarm and its repaired positions.

    The velocity is clamped when ``v_max`` is set, and the clamped value is kept
    even when the repair moves the position further.  Positions are repaired in
    row order through the problem's constraint handler.
    """
    v_new = w * v + c1 * r1 * (pbest_x - x) + c2 * r2 * (leader - x)
    if v_max is not None:
        v_new = np.clip(v_new, -v_max, v_max)
    x_new = x + v_new
    lb, ub = bounds
    handler = problem.handler
    constraints = problem.constraints
    for i in range(len(x_new)):
        x_new[i] = handler.repair(x_new[i], constraints, lb, ub)
    return v_new, x_new


def _updated_pbest(
    x_new: np.ndarray,
    f_new: np.ndarray,
    cv_new: np.ndarray,
    pbest_x: np.ndarray,
    pbest_f: np.ndarray,
    pbest_cv: np.ndarray,
    comparator: Comparator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the personal bests after comparing each evaluated particle."""
    for i in range(len(x_new)):
        if np.any(np.isnan(f_new[i])):
            continue
        if (
            np.any(np.isnan(pbest_f[i]))
            or comparator.compare(f_new[i], cv_new[i], pbest_f[i], pbest_cv[i]) == -1
        ):
            pbest_x[i] = x_new[i]
            pbest_f[i] = f_new[i]
            pbest_cv[i] = cv_new[i]
    return pbest_x, pbest_f, pbest_cv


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
class PSO(AskTellAlgorithm):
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

    def contract(self) -> ComponentContract:
        """Return the PSO contract with comparator-backed feedback."""
        family = super().contract()
        feedback = family.ports["feedback_consumer"]
        offspring = replace(
            feedback.inputs[0],
            required_services=(ServiceRequirement(name="ComparisonService"),),
        )
        return replace(
            family,
            ports={
                **family.ports,
                "feedback_consumer": replace(feedback, inputs=(offspring,)),
            },
        )

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """
        Return the PSO-specific columns required by the Population.

        Parameters
        ----------
        problem : Problem
            The Problem object being referenced.

        Returns
        -------
        list[PopulationAttribute]
            velocity, pbest_x, pbest_f, and pbest_cv attributes.
        """
        return _particle_columns(problem)

    @property
    def ask_notation(self) -> list[str]:
        """LaTeX notation lines for PSO.ask(): velocity update and position update."""
        return [
            r"$v \leftarrow w v + c_1 r_1 (p_{best} - x) + c_2 r_2 (g_{best} - x)$",
            r"$x \leftarrow x + v$",
        ]

    @property
    def tell_notation(self) -> list[str]:
        """LaTeX notation lines for PSO.tell(): pbest update."""
        return [
            r"$p_{best,i} \leftarrow x_i$ if $f(x_i) \prec f(p_{best,i})$",
            r"$P \leftarrow \mathcal{Q}$",
        ]

    def ask(
        self,
        request: ProposalRequest,
        state: StateView,
    ) -> ProposalBatch:
        """
        Update particle velocities and positions.

        Parameters
        ----------
        request : ProposalRequest
            Request-specific offspring count; PSO uses its population size.
        state : StateView
            Read-only algorithm state view.

        Returns
        -------
        ProposalBatch
            Candidates with updated ``x`` and ``velocity``.
        """
        del request
        ctx = algorithm_context(state)
        pop = ctx.population
        popsize = len(pop)
        bounds_srv = cast(BoundsService, ctx.compiled_service("BoundsService"))
        lb, ub = bounds_srv.bounds

        x = pop.get_array("x").copy()
        f = pop.get_array("f").copy()
        cv = pop.get_array("cv").copy()
        v = pop.get_array("velocity").copy()
        pbest_x = pop.get_array("pbest_x").copy()
        pbest_f = pop.get_array("pbest_f").copy()
        pbest_cv = pop.get_array("pbest_cv").copy()

        # Initialize pbest for particles that have not yet been evaluated.
        # pbest_f has shape (popsize, n_obj); NaN in any objective means uninitialised.
        pbest_x, pbest_f, pbest_cv = _initialised_pbest(
            x, f, cv, pbest_x, pbest_f, pbest_cv
        )

        leader = self._select_leader(ctx, pbest_x, pbest_f, pbest_cv)

        r1 = ctx.rng.uniform(0.0, 1.0, size=(popsize, ctx.dim))
        r2 = ctx.rng.uniform(0.0, 1.0, size=(popsize, ctx.dim))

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
            problem=ctx.problem,
            bounds=(lb, ub),
        )

        cand_pop = pop.empty_like(capacity=popsize)
        cand_pop.extend(
            {
                "x": x_new,
                "f": np.full((popsize, ctx.n_obj), np.nan),
                "g": np.zeros((popsize, ctx.problem.n_constraints)),
                "cv": np.zeros(popsize),
                "velocity": v_new,
                "pbest_x": pbest_x,
                "pbest_f": pbest_f,
                "pbest_cv": pbest_cv,
            }
        )

        state.dispatch(PostAskEvent(ctx=ctx, candidates=x_new))

        return ProposalBatch.from_allocator(
            ctx.proposal_id_allocator,
            candidates=cand_pop,
            relations=ProposalRelations(row_count=len(cand_pop)),
            requirements=FeedbackRequirement(quantities=()),
        )

    def tell(
        self,
        feedback: FeedbackBatch,
        state: StateView,
    ) -> StatePatch:
        """
        Update the population and personal bests from evaluated offspring.

        Parameters
        ----------
        feedback : FeedbackBatch
            Feedback delivered for the current proposal.
        state : StateView
            Read-only algorithm state view.
        """
        del feedback
        ctx = algorithm_context(state)
        offspring = ctx.offspring
        if offspring is None:
            raise ConfigurationError("PSO.tell() requires an offspring population")
        x_new = offspring.get_array("x")
        f_new = offspring.get_array("f")
        g_new = offspring.get_array("g")
        cv_new = offspring.get_array("cv")
        v_new = offspring.get_array("velocity")
        pbest_x = offspring.get_array("pbest_x").copy()
        pbest_f = offspring.get_array("pbest_f").copy()
        pbest_cv = offspring.get_array("pbest_cv").copy()
        has_id = "id" in offspring.schema
        if has_id:
            id_new = offspring.get_array("id")

        population = ctx.population
        pbest_x, pbest_f, pbest_cv = _updated_pbest(
            x_new, f_new, cv_new, pbest_x, pbest_f, pbest_cv, ctx.comparator
        )

        new_pop_data = {
            "x": x_new,
            "f": f_new,
            "g": g_new,
            "cv": cv_new,
            "velocity": v_new,
            "pbest_x": pbest_x,
            "pbest_f": pbest_f,
            "pbest_cv": pbest_cv,
        }
        if has_id:
            new_pop_data["id"] = id_new
        if OBJECTIVE_SOURCE_COLUMN in offspring.schema:
            new_pop_data[OBJECTIVE_SOURCE_COLUMN] = offspring.get_array(
                OBJECTIVE_SOURCE_COLUMN
            )

        population.clear()
        population._extend_internal(new_pop_data, preserve_ids=True)
        return StatePatch(writes={POPULATIONS_MAIN: population})

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _select_leader(
        self,
        ctx: _LeaderContext,
        pbest_x: np.ndarray,
        pbest_f: np.ndarray,
        pbest_cv: np.ndarray,
    ) -> np.ndarray:
        """
        Select the global-best leader from the personal bests.

        The personal bests are sorted by ``ctx.comparator`` and the
        top-ranked particle's position is returned as the leader.

        Parameters
        ----------
        ctx : _LeaderContext
            Optimization context.
        pbest_x : np.ndarray
            Personal best positions, shape (popsize, dim).
        pbest_f : np.ndarray
            Personal best objective values, shape (popsize, n_obj).
        pbest_cv : np.ndarray
            Personal best constraint violations, shape (popsize,).

        Returns
        -------
        np.ndarray
            Leader position, shape (dim,).
        """
        popsize = len(pbest_x)
        pbest_pop = ctx.population.empty_like(capacity=popsize)
        pbest_pop.extend(
            {
                "x": pbest_x,
                "f": pbest_f,
                "g": np.zeros((popsize, ctx.problem.n_constraints)),
                "cv": pbest_cv,
                "velocity": np.zeros((popsize, ctx.dim)),
                "pbest_x": pbest_x,
                "pbest_f": pbest_f,
                "pbest_cv": pbest_cv,
            }
        )
        sorted_idx = ctx.comparator.sort_population(pbest_pop)
        return pbest_x[sorted_idx[0]]

    def _for_driver(self) -> _PSOComponent:
        """Return this swarm's settings as a driven-run algorithm component."""
        return _PSOComponent(
            w=self.w,
            c1=self.c1,
            c2=self.c2,
            v_max=self.v_max,
        )


@runtime_parameters("w")
class _PSOComponent(_AlgorithmComponent, _ColumnDeclarer):
    """The built-in particle swarm as a driven-run algorithm component.

    Holds one configuration's coefficients.  ``ask`` moves every particle from
    the positions of the working population and ``tell`` writes the next
    particle state in particle order, so the component updates from a proposal
    whose rows all arrived.
    """

    _requires_full_population = True
    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(
        self,
        *,
        w: float,
        c1: float,
        c2: float,
        v_max: float | None,
    ) -> None:
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.v_max = v_max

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
        popsize = len(population)
        x = population.get_array("x").copy()
        f = population.get_array("f").copy()
        cv = population.get_array("cv").copy()
        v = population.get_array("velocity").copy()
        pbest_x = population.get_array("pbest_x").copy()
        pbest_f = population.get_array("pbest_f").copy()
        pbest_cv = population.get_array("pbest_cv").copy()

        pbest_x, pbest_f, pbest_cv = _initialised_pbest(
            x, f, cv, pbest_x, pbest_f, pbest_cv
        )
        leader = self._leader(population, pbest_x, pbest_f, pbest_cv, comparator)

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
            problem=self.problem,
            bounds=_driver_bounds(self.problem).bounds,
        )

        candidates = population.empty_like(capacity=popsize)
        candidates.extend(
            {
                "x": x_new,
                "f": np.full((popsize, self.problem.n_obj), np.nan),
                "g": np.zeros((popsize, self.problem.n_constraints)),
                "cv": np.zeros(popsize),
                "velocity": v_new,
                "pbest_x": pbest_x,
                "pbest_f": pbest_f,
                "pbest_cv": pbest_cv,
            }
        )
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
        pbest_x, pbest_f, pbest_cv = _updated_pbest(
            particles.get_array("x"),
            particles.get_array("f"),
            particles.get_array("cv"),
            particles.get_array("pbest_x").copy(),
            particles.get_array("pbest_f").copy(),
            particles.get_array("pbest_cv").copy(),
            comparator,
        )
        particles.update_rows(
            np.arange(len(particles)),
            {"pbest_x": pbest_x, "pbest_f": pbest_f, "pbest_cv": pbest_cv},
        )
        population.clear()
        population._extend_internal(particles, preserve_ids=True)

    def _leader(
        self,
        population: Population,
        pbest_x: np.ndarray,
        pbest_f: np.ndarray,
        pbest_cv: np.ndarray,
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
                "g": np.zeros((popsize, self.problem.n_constraints)),
                "cv": pbest_cv,
                "id": population.get_array("id"),
            },
            preserve_ids=True,
        )
        sorted_idx = comparator.sort_population(ranking)
        return pbest_x[sorted_idx[0]]
