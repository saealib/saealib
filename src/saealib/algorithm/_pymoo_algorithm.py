"""Adapter exposing an already-constructed pymoo Algorithm as saealib's Algorithm."""

from __future__ import annotations

import copy
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

import numpy as np

from saealib._component_names import _component_name
from saealib._external import (
    _deepcopy_or_none,
    _external_settings,
    _pristine_copy_diagnostic,
)
from saealib._public_module import _publish_public_module
from saealib.algorithm.base import (
    Algorithm,
    _copy_population_rows,
    _driver_bounds,
)
from saealib.component._bindings import _binding_of
from saealib.component._direction import _passing
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError
from saealib.population import Archive, Population, PopulationAttribute
from saealib.population._population import (
    CONSTRAINT_SOURCE_COLUMN,
    OBJECTIVE_SOURCE_COLUMN,
    UNKNOWN_SOURCE_CODE,
    _in_bounds_rows,
)
from saealib.problem._problem import Problem
from saealib.problem._view import ProblemView
from saealib.space._representation import RepresentationSpec

if TYPE_CHECKING:
    from pymoo.core.problem import Problem as PymooCoreProblem

    from saealib.comparator import Comparator
    from saealib.feedback import FeedbackResult
    from saealib.problem import Problem


class _PymooPopulationLike(Protocol):
    def get(self, *args: object, **kwargs: object) -> object:
        """Read one or more fields (e.g. "X", "F", "G", "H", "CV")."""
        ...

    def set(self, *args: object, **kwargs: object) -> object:
        """Write one or more fields (e.g. "X", "F", "G", "H")."""
        ...

    def __len__(self) -> int: ...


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


class Pymoo(Algorithm):
    """The pymoo adapter as a driven-run algorithm component.

    Tested with pymoo 0.6.2 within the supported ``>=0.6.2,<0.7`` range.
    The component keeps a private working copy of the passed engine and copies
    it before ``ask`` and ``tell`` mutate it; reinsertion drops the working
    copy, so the next use starts from the engine passed to the component. A
    seed configured on the wrapped engine applies only when that engine is used
    directly outside saealib; on the first ask, the setup of the working copy
    receives one integer seed drawn from the component's position stream. The
    passed engine is not modified.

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
        pymoo_algorithm: _PymooAlgorithmLike,
        *,
        allow_partial_tell: bool = False,
    ) -> None:
        self.pymoo_algorithm = pymoo_algorithm
        self.allow_partial_tell = bool(allow_partial_tell)
        self._requires_complete_batch = not self.allow_partial_tell
        self._working_engine: Any = None
        self._initialized = False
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
                    f"{_component_name(self)} cannot deep-copy its wrapped engine, "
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
        del n_offspring
        problem = self.problem
        source = (
            self._working_engine
            if self._working_engine is not None
            else self.pymoo_algorithm
        )
        if not self._initialized:
            size = _population_size(problem, source)
            if size is not None and size != len(population):
                raise _population_size_mismatch_error(self, size, population, archive)
        self._working_engine = copy.deepcopy(source)
        engine = self._working_engine
        if not self._initialized:
            _initialize_engine(
                engine,
                population,
                archive,
                problem,
                _driver_bounds(problem).bounds,
                self.rng,
                comparator,
            )
            self._initialized = True
        infills = _ask_engine_infills(engine)
        self._infills = infills
        x = np.asarray(infills.get("X"), dtype=float)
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
    ) -> Population:
        """Update the engine with the evaluated candidates and mirror its survivors."""
        del feedback
        self._working_engine, self._infills = copy.deepcopy(
            (self._working_engine, self._infills)
        )
        engine = self._working_engine
        pending = self._infills
        if pending is None:
            raise ConfigurationError("algorithm.Pymoo.tell() called before ask()")
        problem = self.problem
        idx = _validate_idx(offspring.get_array("pymoo_idx"), len(pending))
        infills = _tell_targets(
            pending,
            offspring,
            problem,
            idx,
            comparator=comparator,
            allow_partial_tell=self.allow_partial_tell,
        )
        if "id" in offspring.schema:
            if infills is pending:
                _scatter_candidate_ids(pending, offspring, idx)
            else:
                _set_candidate_ids(infills, offspring.get_array("id"))
        engine.tell(infills=infills)
        next_population = _copy_population_rows(population)
        _mirror_engine_population(next_population, offspring, engine.pop, problem)
        return next_population


def _build_pymoo_problem(
    problem: Problem | ProblemView, bounds: tuple[np.ndarray, np.ndarray]
) -> PymooCoreProblem:
    """Build a pymoo problem with one inequality channel for the aggregated cv."""
    from saealib._pymoo_problem import _MetadataProblem

    lb, ub = bounds
    return _MetadataProblem(
        n_var=problem.dim,
        n_obj=problem.n_obj,
        n_ieq_constr=1 if problem.n_constraints else 0,
        n_eq_constr=0,
        xl=np.asarray(lb, dtype=float),
        xu=np.asarray(ub, dtype=float),
    )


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


def _pymoo_rule_supported(rule: Any) -> bool:
    """Return whether a pymoo run accepts ``rule``."""
    from saealib.comparator.constraint_rule import (
        FeasibilityFirst,
        Penalty,
    )

    return type(rule) in (FeasibilityFirst, Penalty)


def _pymoo_rule_error(rule: Any) -> ConfigurationError:
    """Return the refusal of a constraint rule pymoo cannot rank with."""
    name = _component_name(rule) if rule is not None else "None"
    return ConfigurationError(
        "algorithm.Pymoo supports only comparator.constraint_rule.FeasibilityFirst "
        "and comparator.constraint_rule.Penalty constraint rules "
        f"(with comparator.constraint_rule.FeasibilityFirst's eps_cv), not {name}"
    )


def _rule_values_and_tier(
    collection: Any,
    problem: Problem,
    comparator: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the comparator rule's tier and values for ``collection``."""
    standalone = comparator is None
    if comparator is None:
        from saealib.comparator import default_comparator

        comparator = default_comparator(problem.n_obj)
    rule = getattr(comparator, "constraint_rule", None)
    if not _pymoo_rule_supported(rule):
        raise _pymoo_rule_error(rule)
    with _passing(comparator, problem.direction) if standalone else nullcontext():
        tier, values = comparator._rule_result(collection)
    values = np.asarray(values, dtype=float)
    if values.shape[1] != problem.n_obj:
        raise ConfigurationError(
            f"{_component_name(rule)}.apply() returned {values.shape[1]} value "
            f"column(s) for a pymoo problem with {problem.n_obj} objective(s)"
        )
    return np.asarray(tier, dtype=float), values


def _assign_objectives(
    pymoo_pop: _PymooPopulationLike,
    collection: Population,
    problem: Problem,
    comparator: Any = None,
    scatter_order: np.ndarray | None = None,
) -> None:
    """Write F = rule values and G = rule tier to a pymoo population."""
    tier, values = _rule_values_and_tier(collection, problem, comparator)
    direction = np.asarray(problem.direction, dtype=float)
    f_values = -direction * values
    g_values = tier.reshape(-1, 1)
    raw_f = np.asarray(collection.get_array("f"), dtype=float)
    raw_g = (
        np.asarray(collection.get_array("g"), dtype=float)
        if "g" in collection.schema
        else np.zeros((len(collection), problem.n_constraints), dtype=float)
    )
    raw_cv = np.asarray(collection.get_array("cv"), dtype=float)
    if scatter_order is not None:
        positions = _validate_idx(scatter_order, len(pymoo_pop), rows=len(f_values))
        n = len(pymoo_pop)
        f_full = np.zeros((n, f_values.shape[1]), dtype=float)
        f_full[positions] = f_values
        f_values = f_full
        raw_f_full = np.zeros((n, raw_f.shape[1]), dtype=float)
        raw_f_full[positions] = raw_f
        raw_f = raw_f_full
        raw_g_full = np.zeros((n, raw_g.shape[1]), dtype=float)
        raw_g_full[positions] = raw_g
        raw_g = raw_g_full
        raw_cv_full = np.zeros(n, dtype=float)
        raw_cv_full[positions] = raw_cv
        raw_cv = raw_cv_full
        if problem.n_constraints:
            g_full = np.zeros((n, 1), dtype=float)
            g_full[positions] = g_values
            g_values = g_full
    pymoo_pop.set("F", f_values)
    if problem.n_constraints:
        pymoo_pop.set("G", g_values)
    pymoo_pop.set("saealib_raw_f", raw_f)
    pymoo_pop.set("saealib_raw_g", raw_g)
    pymoo_pop.set("saealib_raw_cv", raw_cv)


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


def _tell_targets(
    pymoo_pop: _PymooPopulationLike,
    offspring: Population,
    problem: Problem,
    idx: np.ndarray,
    *,
    comparator: Any,
    allow_partial_tell: bool,
) -> _PymooPopulationLike:
    """Assign variables and objectives for a full or partial tell."""
    x = np.asarray(offspring.get_array("x"), dtype=float)
    if len(idx) == len(pymoo_pop):
        target_x = np.array(pymoo_pop.get("X"), dtype=float, copy=True)
        target_x[idx] = x
        pymoo_pop.set("X", target_x)
        _assign_objectives(pymoo_pop, offspring, problem, comparator, scatter_order=idx)
        return pymoo_pop
    if not allow_partial_tell:
        raise ConfigurationError(
            f"algorithm.Pymoo.tell() received {len(idx)} of "
            f"{len(pymoo_pop)} candidates ask() produced. This happens "
            "with strategy.PreSelection's top-k truncation; index-coupled "
            "pymoo algorithms (e.g. differential evolution) would silently "
            "misalign parents and offspring under a partial tell. Pass "
            "allow_partial_tell=True to opt in anyway, or use "
            "strategy.Direct or strategy.IndividualBased instead."
        )
    infills = pymoo_pop[idx]  # type: ignore  # pymoo Population is ndarray-subscriptable; not worth modeling numpy's full __getitem__ overload set in the Protocol
    infills.set("X", x)
    _assign_objectives(infills, offspring, problem, comparator)
    return infills


def _initialize_engine(
    pymoo_algorithm: _PymooAlgorithmLike,
    population: Population,
    archive: Archive,
    problem: Problem,
    bounds: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
    comparator: Any = None,
) -> None:
    """Set up the pymoo engine from the already-evaluated initial population."""
    from pymoo.core.termination import NoTermination

    pymoo_problem = _build_pymoo_problem(problem, bounds)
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
            f"({len(population)}, from the initializer's n_init_population). "
            + _size_remedy(got, len(population), archive)
        )
    init.set("X", population.get_array("x"))
    if "id" in population.schema:
        _set_candidate_ids(init, population.get_array("id"))
    _assign_objectives(init, population, problem, comparator)
    pymoo_algorithm.tell(infills=init)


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


def _survivor_column(
    n: int,
    survivor_ids: np.ndarray | None,
    population: Population,
    offspring: Population | None,
    name: str,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Look up one raw value column of each pymoo survivor by candidate ID."""
    if survivor_ids is None or "id" not in population.schema:
        raise ConfigurationError(
            "pymoo survivor candidate provenance is missing; "
            "survival must preserve saealib_candidate_id"
        )
    known: dict[int, np.ndarray] = {}
    for rows in (population, offspring):
        if rows is None or "id" not in rows.schema or name not in rows.schema:
            continue
        known.update(
            zip(
                rows.get_array("id").tolist(),
                np.asarray(rows.get_array(name)).tolist(),
                strict=True,
            )
        )
    missing = [int(cid) for cid in survivor_ids if int(cid) not in known]
    if missing:
        raise ConfigurationError(
            f"pymoo survivor candidate {missing[0]} is missing its {name!r} "
            "values from the current population and offspring"
        )
    values = [known[int(cid)] for cid in survivor_ids]
    return np.asarray(values, dtype=float).reshape((n, *shape))


def _engine_raw_column(
    engine_pop: _PymooPopulationLike, name: str, shape: tuple[int, ...]
) -> np.ndarray | None:
    """Return one raw column saved on a pymoo population when valid."""
    try:
        value = engine_pop.get(name)
        array = np.asarray(value, dtype=float)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if array.shape != shape:
        return None
    return array


def _mirror_engine_population(
    population: Population,
    offspring: Population | None,
    engine_pop: _PymooPopulationLike | None,
    problem: Problem,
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
    survivor_ids = _candidate_ids(engine_pop) if "id" in population.schema else None
    if "id" in population.schema and survivor_ids is None:
        raise ConfigurationError(
            "pymoo survivor candidate provenance is missing; "
            "survival must preserve saealib_candidate_id"
        )
    if survivor_ids is not None:
        f = _survivor_column(
            n, survivor_ids, population, offspring, "f", (problem.n_obj,)
        )
        g = _survivor_column(
            n,
            survivor_ids,
            population,
            offspring,
            "g",
            (problem.n_constraints,),
        )
        cv = _survivor_column(n, survivor_ids, population, offspring, "cv", ())
    else:
        f = _engine_raw_column(engine_pop, "saealib_raw_f", (n, problem.n_obj))
        if f is None:
            f = -problem.direction * np.asarray(engine_pop.get("F"), dtype=float)
        g = _engine_raw_column(engine_pop, "saealib_raw_g", (n, problem.n_constraints))
        if g is None:
            g = np.zeros((n, problem.n_constraints), dtype=float)
        cv = _engine_raw_column(engine_pop, "saealib_raw_cv", (n,))
        if cv is None:
            cv = np.asarray(engine_pop.get("CV"), dtype=float).reshape(n)
    new_pop_data = {
        "x": x,
        "f": f,
        "g": g,
        "cv": cv,
        "pymoo_idx": np.full(n, -1, dtype=np.int64),
    }
    if survivor_ids is not None:
        new_pop_data["id"] = survivor_ids
    if OBJECTIVE_SOURCE_COLUMN in population.schema:
        new_pop_data[OBJECTIVE_SOURCE_COLUMN] = _survivor_sources(
            OBJECTIVE_SOURCE_COLUMN, n, survivor_ids, population, offspring
        )
    if CONSTRAINT_SOURCE_COLUMN in population.schema:
        new_pop_data[CONSTRAINT_SOURCE_COLUMN] = _survivor_sources(
            CONSTRAINT_SOURCE_COLUMN, n, survivor_ids, population, offspring
        )
    population.clear()
    population._extend_internal(new_pop_data, preserve_ids=True)


def _survivor_sources(
    column: str,
    n: int,
    survivor_ids: np.ndarray | None,
    population: Population,
    offspring: Population | None,
) -> np.ndarray:
    """Look up each survivor's source code in ``column`` by candidate ID."""
    sources = np.full(n, UNKNOWN_SOURCE_CODE, dtype=np.uint8)
    if survivor_ids is None or "id" not in population.schema:
        return sources
    known: dict[int, int] = {}
    for rows in (population, offspring):
        if rows is None or "id" not in rows.schema or column not in rows.schema:
            continue
        known.update(
            zip(
                rows.get_array("id").tolist(),
                rows.get_array(column).tolist(),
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
                    f"{_component_name(component)} declares no population size and "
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
                f"{_component_name(component)}'s initial population size ({size}) "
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

        pymoo_problem = _build_pymoo_problem(problem, (problem.lb, problem.ub))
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


def _size_remedy(size: int, population_size: int, archive: Archive) -> str:
    """Return how to make the first population and the engine agree in size."""
    outside = int(np.count_nonzero(~_in_bounds_rows(archive)))
    if not outside or size <= population_size:
        return "Set both to the same value."
    return (
        f"{outside} rows outside the bounds were left out of the population. "
        f"Provide at least {size} initial rows inside the bounds, or set both "
        f"pop_size and n_init_population to {population_size}."
    )


def _population_size_mismatch_error(
    component: Any, size: int, population: Population, archive: Archive
) -> ConfigurationError:
    population_size = len(population)
    remedy = _size_remedy(size, population_size, archive)
    message = (
        f"pymoo algorithm's initial population size ({size}, from its first "
        f"population) must equal saealib's initial population size "
        f"({population_size}, from the initializer's n_init_population). "
        f"{remedy}"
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
        resolutions=(remedy,),
    )
    return ConfigurationError(
        message, code="pymoo_pop_size_mismatch", diagnostics=(diagnostic,)
    )


_publish_public_module("saealib.algorithm", [Pymoo])
