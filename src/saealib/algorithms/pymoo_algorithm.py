"""Adapter exposing an already-constructed pymoo Algorithm as saealib's Algorithm."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

import numpy as np

from saealib._external import (
    _deepcopy_or_none,
    _external_settings,
    _pristine_copy_diagnostic,
)
from saealib.algorithms.base import (
    AskTellAlgorithm,
    ProposalRequest,
    _AlgorithmComponent,
    _ColumnDeclarer,
    _driver_bounds,
    algorithm_context,
)
from saealib.callback import PostAskEvent
from saealib.component.bindings import _binding_of
from saealib.core.contracts import (
    REPEATED_ALLOWED,
    AssumptionSet,
    ComponentContract,
    ExecutionContract,
    FeedbackBatch,
    FeedbackRequirement,
    ProposalBatch,
    ProposalRelations,
)
from saealib.core.state import (
    POPULATIONS_MAIN,
    RUNTIME_CANDIDATE_ID_ALLOCATOR,
    StatePatch,
    StateView,
)
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError
from saealib.identity import IDAllocator
from saealib.population import Archive, Population, PopulationAttribute
from saealib.population.population import (
    OBJECTIVE_SOURCE_COLUMN,
    UNKNOWN_SOURCE_CODE,
)
from saealib.problem.constraint import EqualityConstraint
from saealib.problem.problem import Problem
from saealib.problem.view import ProblemView
from saealib.space import BoundsService
from saealib.space.representation import RepresentationSpec
from saealib.surrogate.training_set import _require_own_for_driver

if TYPE_CHECKING:
    from pymoo.core.problem import Problem as PymooCoreProblem

    from saealib.comparators import Comparator
    from saealib.policies.feedback import FeedbackResult
    from saealib.problem import Problem


class _PymooPopulationLike(Protocol):
    def get(self, *args: object, **kwargs: object) -> object:
        """Read one or more fields (e.g. "X", "F", "G", "H", "CV")."""
        ...

    def set(self, *args: object, **kwargs: object) -> object:
        """Write one or more fields (e.g. "X", "F", "G", "H")."""
        ...

    def __len__(self) -> int: ...


class _PymooContext(Protocol):
    """Capabilities used by the pymoo adapter's synchronization helpers."""

    @property
    def problem(self) -> Problem: ...

    @property
    def population(self) -> Population: ...

    @property
    def offspring(self) -> Population | None: ...

    @property
    def rng(self) -> np.random.Generator: ...

    @property
    def candidate_id_allocator(self) -> IDAllocator: ...

    @property
    def proposal_id_allocator(self) -> IDAllocator: ...

    def compiled_service(self, name: str) -> object: ...


class _PymooAlgorithmLike(Protocol):
    @property
    def pop(self) -> _PymooPopulationLike | None:
        """Internal population; None before setup(). Read-only from here."""
        ...

    def setup(self, problem: PymooCoreProblem, **kwargs: object) -> object:
        """Bind the algorithm to a problem and initialize its internal state."""
        ...

    def ask(self) -> _PymooPopulationLike | None:
        """Return the next infill population, or None if exhausted."""
        ...

    def tell(self, *args: object, **kwargs: object) -> object:
        """Advance internal state given evaluated infills."""
        ...


class PymooAlgorithm(AskTellAlgorithm):
    """
    Adapter wrapping a pymoo Algorithm (e.g. ``NSGA2()``) as saealib's ``Algorithm``.

    Lets researchers who already have a pymoo algorithm reuse it unchanged
    inside saealib's ask-tell loop and surrogate-assisted strategies.

    Parameters
    ----------
    pymoo_algorithm : pymoo.core.algorithm.Algorithm
        An already-constructed pymoo algorithm instance (not yet ``setup()``).
    allow_partial_tell : bool, optional
        ``PreSelectionStrategy`` truncates offspring before ``tell()``, so
        ``tell()`` may receive only a subset of what ``ask()`` produced. By
        default this raises :class:`~saealib.exceptions.ConfigurationError`,
        since index-coupled pymoo algorithms (e.g. differential evolution)
        would silently misalign parents and offspring under a subset. Set
        ``True`` to opt in and pass the subset through anyway. Default: False.

    Notes
    -----
    Tested with pymoo 0.6.2 within the supported ``>=0.6.2,<0.7`` range.
    No wrapped pymoo engine or pymoo operator can be written to a component spec.

    **Engine mode.** The wrapped pymoo algorithm owns its own population and
    internal state (survival mechanics, index-coupled operators, adaptive
    parameters). ``ctx.population`` is a *mirror*, refreshed from the pymoo
    algorithm's own ``.pop`` at the end of every :meth:`tell`, not the source
    of truth. This is the only way to reuse a pymoo algorithm's own
    tested logic unchanged, but it comes with real limitations:

    - **No checkpoint/resume.** ``OptimizationState.save()`` only
      serializes saealib's own arrays; the wrapped pymoo algorithm's
      internal state is not captured.
    - **``n_offspring`` is ignored.** The offspring count is fixed by the
      wrapped algorithm's own configuration (e.g. its ``pop_size``);
      strategies that request a larger candidate pool for pre-selection
      cannot enlarge it here.
    - **Constrained problems combined with surrogate-only generations are
      unsupported.** When a candidate never receives a true evaluation,
      saealib leaves its ``g``/``cv`` at schema defaults (``0.0``, looking
      falsely feasible) — this is an existing, library-wide limitation
      (:class:`~saealib.surrogate.prediction.SurrogatePrediction` has no
      ``cv`` field), not something specific to this adapter, but it means
      ``PymooAlgorithm``'s constraint handling should not be trusted under
      ``SurrogateOnlyLoopStage``/IB's untrue tail.

    Initialization is handled by mirroring saealib's already-evaluated
    initial population into the pymoo algorithm's own initial ``ask()``
    result before calling ``tell()`` on it, so the initial design-of-
    experiments is not duplicated or discarded.

    A ``pymoo_idx`` column tracks each candidate's position in the pymoo
    infill population, so that :meth:`tell` can recover the correct mapping
    even after ``SortByScoreStage``/``TopKSelectionStage`` reorder or
    truncate ``state.offspring`` between ``ask`` and ``tell``.

    Supported: synchronous flows, and asynchronous flows that pass
    ``allow_partial_tell=True``.  Extensible toward: asynchronous flows with
    complete feedback.

    An instance that has already run is rebuilt from a copy taken when it was
    constructed whenever it is put back into a run: the wrapped algorithm is
    replaced by a fresh copy of that construction-time engine, and its
    initialization flag and infill population are reset.  An instance that has
    never run is inserted as it is, so a ``pop_size`` changed after
    construction is honored on its first insertion; a later re-insertion
    returns to the construction-time setting.  If the construction-time copy
    was unavailable (for example because the wrapped object cannot be copied),
    the first insertion still runs and a re-insertion is rejected at the
    commit point.
    """

    def __init__(
        self,
        pymoo_algorithm: _PymooAlgorithmLike,
        *,
        allow_partial_tell: bool = False,
    ) -> None:
        super().__init__()
        self.pymoo_algorithm = pymoo_algorithm
        self.allow_partial_tell = allow_partial_tell
        self._pristine = _deepcopy_or_none(pymoo_algorithm)
        self._used = False
        self._initialized = False
        self._ieq_idx: np.ndarray = np.empty(0, dtype=np.int64)
        self._eq_idx: np.ndarray = np.empty(0, dtype=np.int64)
        self._infills: _PymooPopulationLike | None = None

    def contract(self) -> ComponentContract:
        """Return the family contract with optional partial-feedback capability."""
        from saealib._preparation_vocabulary import PARTIAL_ALLOWED

        family = super().contract()
        family = replace(
            family,
            assumptions=AssumptionSet({"state.checkpointable": False}),
            state=replace(
                family.state,
                reads=(*family.state.reads, RUNTIME_CANDIDATE_ID_ALLOCATOR),
                writes=(*family.state.writes, RUNTIME_CANDIDATE_ID_ALLOCATOR),
            ),
        )
        if not self.allow_partial_tell:
            return family
        feedback = family.lifecycle.feedback
        assert feedback is not None
        return replace(
            family,
            lifecycle=replace(
                family.lifecycle,
                feedback=replace(
                    feedback,
                    completion=PARTIAL_ALLOWED,
                    multiplicity=REPEATED_ALLOWED,
                ),
            ),
            execution=ExecutionContract(
                required_runtime_capabilities=("partial_feedback",),
            ),
        )

    _candidate_id_attr = "saealib_candidate_id"

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Add a ``pymoo_idx`` column tracking position in the pymoo infill pop."""
        return [PopulationAttribute("pymoo_idx", np.int64, (), default=-1)]

    def _replacement_transition(self) -> Any:
        """Return a transition that restores the construction-time engine."""
        from saealib.transition import Transition

        def restore(tctx: Any) -> Any:
            del tctx
            if getattr(self, "_used", False):
                self._rebuild_from_pristine()
            yield from ()

        return Transition.from_function(restore)

    def check_problem(
        self, problem: Problem, population_size: int
    ) -> tuple[Diagnostic, ...]:
        """Check the engine a re-insertion would use before it is published."""
        used = getattr(self, "_used", False)
        pristine = getattr(self, "_pristine", None)
        if used and pristine is None:
            return (
                _pristine_copy_diagnostic(
                    f"{type(self).__name__} cannot restore its "
                    "construction-time engine because no copy was available "
                    "when it was constructed.",
                    (
                        "Construct the algorithm so its wrapped engine can be "
                        "copied, or insert a fresh instance.",
                    ),
                ),
            )
        engine = pristine if used else self.pymoo_algorithm
        return _population_size_diagnostics(self, problem, engine, population_size)

    def _rebuild_from_pristine(self) -> None:
        pristine = getattr(self, "_pristine", None)
        if pristine is None:
            raise ConfigurationError(
                f"{type(self).__name__} cannot restore its construction-time "
                "engine because no copy was available when it was constructed."
            )
        self.pymoo_algorithm = copy.deepcopy(pristine)
        self._initialized = False
        self._infills = None

    @property
    def ask_notation(self) -> list[str]:
        """LaTeX notation line for ask(): delegate to the wrapped pymoo algorithm."""
        return [r"$\mathcal{Q} \leftarrow \text{pymoo\_algorithm.ask()}$"]

    @property
    def tell_notation(self) -> list[str]:
        """LaTeX notation lines for tell(): delegate, then mirror the population."""
        return [
            r"$\text{pymoo\_algorithm.tell}(\mathcal{Q})$",
            r"$P \leftarrow \text{pymoo\_algorithm.pop}$",
        ]

    def _build_pymoo_problem(self, ctx: _PymooContext) -> PymooCoreProblem:
        bounds_srv = cast(BoundsService, ctx.compiled_service("BoundsService"))
        pymoo_problem, self._ieq_idx, self._eq_idx = _build_pymoo_problem(
            ctx.problem, bounds_srv.bounds
        )
        return pymoo_problem

    def _assign_objectives(
        self,
        pymoo_pop: _PymooPopulationLike,
        offspring: Population,
        problem: Problem,
        scatter_order: np.ndarray | None = None,
    ) -> None:
        _assign_objectives(
            pymoo_pop,
            offspring,
            problem,
            self._ieq_idx,
            self._eq_idx,
            scatter_order=scatter_order,
        )

    def _ensure_initialized(self, ctx: _PymooContext) -> None:
        if self._initialized:
            return
        bounds_srv = cast(BoundsService, ctx.compiled_service("BoundsService"))
        self._ieq_idx, self._eq_idx = _initialize_engine(
            self.pymoo_algorithm,
            ctx.population,
            ctx.problem,
            bounds_srv.bounds,
            ctx.rng,
        )
        self._initialized = True

    def ask(
        self,
        request: ProposalRequest,
        state: StateView,
    ) -> ProposalBatch:
        """
        Generate offspring via the wrapped pymoo algorithm's own ``ask()``.

        Parameters
        ----------
        ctx : ExecutionContext
            Current optimization context.
        provider : Dispatchable
            Component provider.
        n_offspring : int or None, optional
            Ignored; the offspring count is fixed by the wrapped pymoo
            algorithm's own configuration.

        Returns
        -------
        Population
            Candidates with ``x`` and ``pymoo_idx`` set.
        """
        del request
        self._used = True
        ctx = algorithm_context(state)
        self._ensure_initialized(ctx)
        infills = _ask_engine_infills(self.pymoo_algorithm)
        self._infills = infills
        x = _repair_candidates(ctx.problem, np.asarray(infills.get("X"), dtype=float))

        state.dispatch(PostAskEvent(ctx=ctx, candidates=x))

        population = ctx.population
        cand = population.empty_like(capacity=len(x))
        data = {"x": x, "pymoo_idx": np.arange(len(x), dtype=np.int64)}
        if "id" in population.schema:
            candidate_ids = ctx.candidate_id_allocator.allocate(len(x))
            self._set_pymoo_candidate_ids(infills, candidate_ids)
            data["id"] = candidate_ids
        cand._extend_internal(data, preserve_ids=True)
        return ProposalBatch.from_allocator(
            ctx.proposal_id_allocator,
            candidates=cand,
            relations=ProposalRelations(row_count=len(cand)),
            requirements=FeedbackRequirement(quantities=()),
        )

    def tell(
        self,
        feedback: FeedbackBatch,
        state: StateView,
    ) -> StatePatch:
        """
        Update the wrapped pymoo algorithm, then mirror its population into ``ctx``.

        Parameters
        ----------
        ctx : ExecutionContext
            Current optimization context.
        provider : Dispatchable
            Component provider.
        offspring : Population
            Offspring population, possibly reordered or truncated relative
            to what :meth:`ask` produced.
        """
        del feedback
        ctx = algorithm_context(state)
        offspring = ctx.offspring
        if offspring is None:
            raise ConfigurationError(
                "PymooAlgorithm.tell() requires an offspring population"
            )
        assert self._infills is not None
        idx = _validate_idx(offspring.get_array("pymoo_idx"), len(self._infills))
        infills = _tell_targets(
            self._infills,
            offspring,
            ctx.problem,
            self._ieq_idx,
            self._eq_idx,
            idx,
            allow_partial_tell=self.allow_partial_tell,
        )
        if "id" in offspring.schema:
            if _candidate_ids(self._infills) is None:
                raise ConfigurationError("pymoo infill candidate provenance is missing")
            _scatter_candidate_ids(self._infills, offspring, idx)

        self.pymoo_algorithm.tell(infills=infills)
        self._sync_population(ctx)
        return StatePatch(writes={POPULATIONS_MAIN: ctx.population})

    @classmethod
    def _set_pymoo_candidate_ids(
        cls, pymoo_pop: _PymooPopulationLike, candidate_ids: np.ndarray
    ) -> None:
        _set_candidate_ids(pymoo_pop, candidate_ids, cls._candidate_id_attr)

    @classmethod
    def _pymoo_candidate_ids(cls, pymoo_pop: _PymooPopulationLike) -> np.ndarray | None:
        return _candidate_ids(pymoo_pop, cls._candidate_id_attr)

    def _sync_population(self, ctx: _PymooContext) -> None:
        _mirror_engine_population(
            ctx.population,
            ctx.offspring,
            self.pymoo_algorithm.pop,
            ctx.problem,
            self._ieq_idx,
            self._eq_idx,
        )

    def _for_driver(self) -> _PymooComponent:
        """Return this adapter as a driven-run component."""
        _require_own_for_driver(self)
        return _PymooComponent(
            pymoo_algorithm=self.pymoo_algorithm,
            allow_partial_tell=self.allow_partial_tell,
        )


def _build_pymoo_problem(
    problem: Problem | ProblemView, bounds: tuple[np.ndarray, np.ndarray]
) -> tuple[PymooCoreProblem, np.ndarray, np.ndarray]:
    """Build the pymoo problem and classify its constraint indices."""
    from pymoo.core.problem import Problem as PymooProblem

    class _MetadataProblem(PymooProblem):
        def _evaluate(self, x: Any, out: Any, *args: Any, **kwargs: Any) -> None:
            pass

    eq_mask = np.array(
        [isinstance(c, EqualityConstraint) for c in problem.constraints],
        dtype=bool,
    )
    ieq_idx = np.where(~eq_mask)[0]
    eq_idx = np.where(eq_mask)[0]
    lb, ub = bounds
    pymoo_problem = _MetadataProblem(
        n_var=problem.dim,
        n_obj=problem.n_obj,
        n_ieq_constr=len(ieq_idx),
        n_eq_constr=len(eq_idx),
        xl=np.asarray(lb, dtype=float),
        xu=np.asarray(ub, dtype=float),
    )
    return pymoo_problem, ieq_idx, eq_idx


def _validate_idx(idx: Any, size: int, *, rows: int | None = None) -> np.ndarray:
    """Validate a pymoo infill index array and return it as int64."""
    values = np.asarray(idx, dtype=np.int64)
    if (
        values.ndim != 1
        or (rows is not None and len(values) != rows)
        or np.any(values < 0)
        or np.any(values >= size)
    ):
        raise ConfigurationError("pymoo_idx is outside the infill population")
    if len(np.unique(values)) != len(values):
        raise ConfigurationError("pymoo_idx contains duplicate positions")
    return values


def _assign_objectives(
    pymoo_pop: _PymooPopulationLike,
    offspring: Population,
    problem: Problem,
    ieq_idx: np.ndarray,
    eq_idx: np.ndarray,
    scatter_order: np.ndarray | None = None,
) -> None:
    """Write sign-converted F and scatter G/H by original ask position."""
    f = offspring.get_array("f")
    g = offspring.get_array("g")
    if scatter_order is not None:
        scatter_order = _validate_idx(scatter_order, len(pymoo_pop), rows=len(f))
        n = len(pymoo_pop)
        try:
            f_full = np.array(pymoo_pop.get("F"), dtype=float, copy=True)
            if f_full.shape != (n, f.shape[1]):
                f_full = np.zeros((n, f.shape[1]), dtype=float)
        except (AttributeError, KeyError, TypeError, ValueError):
            f_full = np.zeros((n, f.shape[1]), dtype=float)
        f_full[scatter_order] = f
        f = f_full
        if g.shape[1] > 0:
            g_full = np.zeros((n, g.shape[1]), dtype=float)
            try:
                old_g = np.asarray(pymoo_pop.get("G"), dtype=float)
                if old_g.shape == g_full.shape:
                    g_full[:] = old_g
            except (AttributeError, KeyError, TypeError, ValueError):
                pass
            try:
                old_h = np.asarray(pymoo_pop.get("H"), dtype=float)
                if old_h.shape == (n, len(eq_idx)):
                    g_full[:, eq_idx] = old_h
            except (AttributeError, KeyError, TypeError, ValueError):
                pass
            g_full[scatter_order] = g
            g = g_full
    pymoo_pop.set("F", -problem.direction * f)
    if len(ieq_idx) > 0:
        pymoo_pop.set("G", g[:, ieq_idx])
    if len(eq_idx) > 0:
        pymoo_pop.set("H", g[:, eq_idx])


def _ask_engine_infills(
    pymoo_algorithm: _PymooAlgorithmLike,
) -> _PymooPopulationLike:
    """Return the engine's next infills, refusing an exhausted engine."""
    infills = pymoo_algorithm.ask()
    if infills is None:
        raise ConfigurationError(
            "The wrapped pymoo algorithm's ask() returned None (has_next() is "
            "False). Check its termination/pop_size configuration."
        )
    return infills


def _repair_candidates(problem: Problem, x: np.ndarray) -> np.ndarray:
    """Repair candidate rows with the handler and problem repair."""
    handler = problem.handler
    constraints = problem.constraints
    lb, ub = problem.lb, problem.ub
    for i in range(len(x)):
        x[i] = handler.repair(x[i], constraints, lb, ub)
        x[i] = problem.repair(x[i])
    return x


def _tell_targets(
    pymoo_pop: _PymooPopulationLike,
    offspring: Population,
    problem: Problem,
    ieq_idx: np.ndarray,
    eq_idx: np.ndarray,
    idx: np.ndarray,
    *,
    allow_partial_tell: bool,
) -> _PymooPopulationLike:
    """Assign objectives for a full or partial tell and return its targets."""
    if len(idx) == len(pymoo_pop):
        _assign_objectives(
            pymoo_pop,
            offspring,
            problem,
            ieq_idx,
            eq_idx,
            scatter_order=idx,
        )
        return pymoo_pop
    if not allow_partial_tell:
        raise ConfigurationError(
            f"PymooAlgorithm.tell() received {len(idx)} of "
            f"{len(pymoo_pop)} candidates ask() produced. This happens "
            "with PreSelectionStrategy's top-k truncation; index-coupled "
            "pymoo algorithms (e.g. differential evolution) would silently "
            "misalign parents and offspring under a partial tell. Pass "
            "allow_partial_tell=True to opt in anyway, or use "
            "DirectStrategy/IndividualBasedStrategy instead."
        )
    infills = pymoo_pop[idx]  # type: ignore  # pymoo Population is ndarray-subscriptable; not worth modeling numpy's full __getitem__ overload set in the Protocol
    _assign_objectives(infills, offspring, problem, ieq_idx, eq_idx)
    return infills


def _initialize_engine(
    pymoo_algorithm: _PymooAlgorithmLike,
    population: Population,
    problem: Problem,
    bounds: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Set up the pymoo engine from the already-evaluated initial population."""
    from pymoo.core.termination import NoTermination

    pymoo_problem, ieq_idx, eq_idx = _build_pymoo_problem(problem, bounds)
    pymoo_algorithm.setup(
        pymoo_problem,
        termination=NoTermination(),
        seed=int(rng.integers(0, 2**31 - 1)),
        verbose=False,
    )
    init = pymoo_algorithm.ask()
    if init is None or len(init) != len(population):
        got = 0 if init is None else len(init)
        raise ConfigurationError(
            f"pymoo algorithm's initial population size ({got}, from its own "
            f"pop_size) must equal saealib's initial population size "
            f"({len(population)}, from Initializer/Optimizer.set_popsize). "
            "Set both to the same value."
        )
    init.set("X", population.get_array("x"))
    if "id" in population.schema:
        _set_candidate_ids(init, population.get_array("id"))
    _assign_objectives(init, population, problem, ieq_idx, eq_idx)
    pymoo_algorithm.tell(infills=init)
    return ieq_idx, eq_idx


def _set_candidate_ids(
    pymoo_pop: _PymooPopulationLike,
    candidate_ids: np.ndarray,
    attr: str = "saealib_candidate_id",
) -> None:
    """Write candidate ids onto a pymoo population after checking their shape."""
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    if candidate_ids.ndim != 1 or len(candidate_ids) != len(pymoo_pop):
        raise ConfigurationError("pymoo candidate provenance has invalid shape")
    pymoo_pop.set(attr, candidate_ids)


def _scatter_candidate_ids(
    pymoo_pop: _PymooPopulationLike,
    offspring: Population,
    idx: np.ndarray,
) -> None:
    """Write offspring ids to their original ask positions on a pymoo population."""
    existing = _candidate_ids(pymoo_pop)
    full_ids = (
        np.empty(len(pymoo_pop), dtype=np.int64)
        if existing is None
        else existing.copy()
    )
    full_ids[idx] = offspring.get_array("id")
    _set_candidate_ids(pymoo_pop, full_ids)


def _candidate_ids(
    pymoo_pop: _PymooPopulationLike, attr: str = "saealib_candidate_id"
) -> np.ndarray | None:
    """Return the candidate ids stored on a pymoo population, if valid."""
    try:
        values = pymoo_pop.get(attr)
    except (AttributeError, KeyError, TypeError):
        return None
    if values is None:
        return None
    raw_values = np.asarray(values).reshape(-1)
    if raw_values.dtype == object and any(value is None for value in raw_values):
        return None
    try:
        values = raw_values.astype(np.int64, copy=False)
    except (TypeError, ValueError):
        return None
    if len(values) != len(pymoo_pop) or np.any(values < 0):
        return None
    if len(np.unique(values)) != len(values):
        raise ConfigurationError("pymoo survivor candidate IDs are not unique")
    return values


def _mirror_engine_population(
    population: Population,
    offspring: Population | None,
    engine_pop: _PymooPopulationLike | None,
    problem: Problem,
    ieq_idx: np.ndarray,
    eq_idx: np.ndarray,
) -> None:
    """Replace the saealib population with the engine's surviving rows."""
    assert engine_pop is not None
    if len(engine_pop) != len(population):
        raise ConfigurationError(
            f"Wrapped pymoo algorithm's internal population size ({len(engine_pop)}) "
            f"no longer matches saealib's population size ({len(population)}). "
            "This can happen with archive-growing pymoo algorithms that are not "
            "supported by this adapter."
        )
    n = len(engine_pop)
    x = np.asarray(engine_pop.get("X"), dtype=float)
    f = -problem.direction * np.asarray(engine_pop.get("F"), dtype=float)
    g = np.zeros((n, problem.n_constraints), dtype=float)
    if len(ieq_idx) > 0:
        g[:, ieq_idx] = np.asarray(engine_pop.get("G"), dtype=float)
    if len(eq_idx) > 0:
        g[:, eq_idx] = np.asarray(engine_pop.get("H"), dtype=float)
    cv = np.asarray(engine_pop.get("CV"), dtype=float).reshape(n)
    survivor_ids = _candidate_ids(engine_pop)
    new_pop_data = {
        "x": x,
        "f": f,
        "g": g,
        "cv": cv,
        "pymoo_idx": np.full(n, -1, dtype=np.int64),
    }
    if "id" in population.schema:
        if survivor_ids is None:
            raise ConfigurationError(
                "pymoo survivor candidate provenance is missing; "
                "survival must preserve saealib_candidate_id"
            )
        new_pop_data["id"] = survivor_ids
    if OBJECTIVE_SOURCE_COLUMN in population.schema:
        new_pop_data[OBJECTIVE_SOURCE_COLUMN] = _survivor_objective_sources(
            n, survivor_ids, population, offspring
        )
    population.clear()
    population._extend_internal(new_pop_data, preserve_ids=True)


class _PymooComponent(_AlgorithmComponent, _ColumnDeclarer):
    """The pymoo adapter as a driven-run algorithm component.

    Tested with pymoo 0.6.2 within the supported ``>=0.6.2,<0.7`` range.
    The component keeps a private working copy of the passed engine and copies
    it before ``ask`` and ``tell`` mutate it; reinsertion drops the working
    copy, so the next use starts from the engine passed to the component. On
    binding, the first engine setup draws one seed from the component's
    position stream.

    An engine that cannot be deep-copied is refused at construction, at
    preparation and as a replacement. A population size that differs from the
    running population is refused before the first seed draw and engine setup,
    and before a replacement is published. Injected population rows are refused
    at acceptance, and portable checkpointing is refused at construction and
    replacement. No wrapped pymoo engine or pymoo operator can be written to a
    component spec.
    """

    _allows_concurrent_asks = False
    _representation_requirement = RepresentationSpec(kind="vector")
    _assumptions: ClassVar[dict[str, bool]] = {
        "state.checkpointable": False,
        "population.accepts_injected_rows": False,
    }

    def __init__(
        self,
        *,
        pymoo_algorithm: Any,
        allow_partial_tell: bool,
    ) -> None:
        self.pymoo_algorithm = pymoo_algorithm
        self.allow_partial_tell = bool(allow_partial_tell)
        self._requires_complete_batch = not self.allow_partial_tell
        self._working_engine: Any = None
        self._initialized = False
        self._ieq_idx: np.ndarray = np.empty(0, dtype=np.int64)
        self._eq_idx: np.ndarray = np.empty(0, dtype=np.int64)
        self._infills: Any = None

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the column tracking position in the pymoo infill population."""
        del problem
        return [PopulationAttribute("pymoo_idx", np.int64, (), default=-1)]

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Check the problem, the template copy, and the size before entry."""
        _driver_bounds(cast(Any, problem))
        if _deepcopy_or_none(self.pymoo_algorithm) is None:
            return (
                _pristine_copy_diagnostic(
                    f"{type(self).__name__} cannot deep-copy its wrapped engine, "
                    "so the adapter cannot keep a private working copy.",
                    ("Construct the adapter with an engine that can be copied.",),
                ),
            )
        return _population_size_diagnostics(
            self, problem, self.pymoo_algorithm, population_size
        )

    def _restore_construction_state(self) -> None:
        """Drop the working copy and reset every attribute the first ask sets."""
        self._working_engine = None
        self._initialized = False
        self._ieq_idx = np.empty(0, dtype=np.int64)
        self._eq_idx = np.empty(0, dtype=np.int64)
        self._infills = None

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "pymoo_algorithm":
            return None
        return _external_settings(value), None

    def ask(
        self,
        population: Population,
        archive: Archive,
        *,
        n_offspring: int | None,
        comparator: Comparator,
    ) -> Population:
        """Return the wrapped engine's next infill candidates."""
        del archive, n_offspring, comparator
        problem = self.problem
        source = (
            self._working_engine
            if self._working_engine is not None
            else self.pymoo_algorithm
        )
        if not self._initialized:
            size = _population_size(problem, source)
            if size is not None and size != len(population):
                raise _population_size_mismatch_error(self, size, len(population))
        self._working_engine = copy.deepcopy(source)
        engine = self._working_engine
        if not self._initialized:
            self._ieq_idx, self._eq_idx = _initialize_engine(
                engine,
                population,
                problem,
                _driver_bounds(problem).bounds,
                self.rng,
            )
            self._initialized = True
        infills = _ask_engine_infills(engine)
        self._infills = infills
        x = _repair_candidates(problem, np.asarray(infills.get("X"), dtype=float))
        candidates = population.empty_like(capacity=len(x))
        candidates.extend({"x": x, "pymoo_idx": np.arange(len(x), dtype=np.int64)})
        return candidates

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: FeedbackResult,
        *,
        comparator: Comparator,
    ) -> None:
        """Update the engine with the evaluated candidates and mirror its survivors."""
        del feedback, comparator
        self._working_engine, self._infills = copy.deepcopy(
            (self._working_engine, self._infills)
        )
        engine = self._working_engine
        pending = self._infills
        if pending is None:
            raise ConfigurationError("PymooAlgorithm.tell() called before ask()")
        problem = self.problem
        idx = _validate_idx(offspring.get_array("pymoo_idx"), len(pending))
        infills = _tell_targets(
            pending,
            offspring,
            problem,
            self._ieq_idx,
            self._eq_idx,
            idx,
            allow_partial_tell=self.allow_partial_tell,
        )
        if "id" in offspring.schema:
            if infills is pending:
                _scatter_candidate_ids(pending, offspring, idx)
            else:
                _set_candidate_ids(infills, offspring.get_array("id"))
        engine.tell(infills=infills)
        _mirror_engine_population(
            population,
            offspring,
            engine.pop,
            problem,
            self._ieq_idx,
            self._eq_idx,
        )


def _survivor_objective_sources(
    n: int,
    survivor_ids: np.ndarray | None,
    population: Population,
    offspring: Population | None,
) -> np.ndarray:
    """Look up each survivor's objective source code by candidate ID."""
    sources = np.full(n, UNKNOWN_SOURCE_CODE, dtype=np.uint8)
    if survivor_ids is None or "id" not in population.schema:
        return sources
    known: dict[int, int] = {}
    for rows in (population, offspring):
        if (
            rows is None
            or "id" not in rows.schema
            or OBJECTIVE_SOURCE_COLUMN not in rows.schema
        ):
            continue
        known.update(
            zip(
                rows.get_array("id").tolist(),
                rows.get_array(OBJECTIVE_SOURCE_COLUMN).tolist(),
                strict=True,
            )
        )
    for row, candidate_id in enumerate(survivor_ids.tolist()):
        sources[row] = known.get(candidate_id, UNKNOWN_SOURCE_CODE)
    return sources


def _engine_population_size(engine: object) -> int | None:
    value = getattr(engine, "pop_size", None)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    return None


def _population_size(problem: Problem | ProblemView, engine: object) -> int | None:
    size = _engine_population_size(engine)
    if size is not None:
        return size
    return _simulated_population_size(problem, engine)


def _population_size_diagnostics(
    component: object,
    problem: Problem | ProblemView,
    engine: object,
    population_size: int | None,
) -> tuple[Diagnostic, ...]:
    size = _population_size(problem, engine)
    if size is None:
        return (
            Diagnostic(
                severity=Severity.WARNING,
                code="pymoo_pop_size_unverified",
                message=(
                    f"{type(component).__name__} declares no population size and "
                    "its first population could not be determined, so the "
                    "running population size cannot be checked."
                ),
                path=ContractPath(components=("algorithm",)),
            ),
        )
    if population_size is None or size == population_size:
        return ()
    return (
        Diagnostic(
            severity=Severity.ERROR,
            code="pymoo_pop_size_mismatch",
            message=(
                f"{type(component).__name__}'s initial population size ({size}) "
                f"does not match the running population size ({population_size})."
            ),
            path=ContractPath(components=("algorithm",)),
            resolutions=(
                "Set the wrapped algorithm's pop_size to the running population size.",
            ),
        ),
    )


def _simulated_population_size(
    problem: Problem | ProblemView, engine: object
) -> int | None:
    """Return the first population size of a copied engine, if it can run."""
    try:
        from pymoo.core.termination import NoTermination

        pymoo_problem, _, _ = _build_pymoo_problem(problem, (problem.lb, problem.ub))
        copy_engine: Any = copy.deepcopy(engine)
        copy_engine.setup(
            pymoo_problem,
            termination=NoTermination(),
            seed=0,
            verbose=False,
        )
        population = copy_engine.ask()
    except Exception:
        return None
    return 0 if population is None else len(population)


def _population_size_mismatch_error(
    component: Any, size: int, population_size: int
) -> ConfigurationError:
    message = (
        f"pymoo algorithm's initial population size ({size}, from its first "
        f"population) must equal saealib's initial population size "
        f"({population_size}, from Initializer/Optimizer.set_popsize). "
        "Set both to the same value."
    )
    binding = _binding_of(component)
    assert binding is not None
    position = binding.position
    assert position is not None
    diagnostic = Diagnostic(
        severity=Severity.ERROR,
        code="pymoo_pop_size_mismatch",
        message=message,
        path=position,
        resolutions=("Set both to the same value.",),
    )
    return ConfigurationError(
        message, code="pymoo_pop_size_mismatch", diagnostics=(diagnostic,)
    )
