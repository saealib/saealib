"""Differential evolution algorithm."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from saealib._argument_checks import _finite_min, _positive_int
from saealib._component_names import _component_name
from saealib.algorithm.base import (
    Algorithm,
    _copy_population_rows,
    _driver_bounds,
)
from saealib.algorithm.de._base import Base as DifferentialBase
from saealib.algorithm.de._base import _checked_donor_requirements
from saealib.algorithm.de._control import Control
from saealib.algorithm.de._helpers import (
    _checked_component,
    _default_replacement,
    _default_survivor_selection,
    _supports_child_rate,
)
from saealib.algorithm.de._replacement import (
    OneToOneReplacement,
    Replacement,
    _comparison_cache,
    _recorded_strict_outcome,
)
from saealib.component.parameters import updates
from saealib.component.roles import roles_of
from saealib.crossover._crossover import Crossover
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.problem._view import ProblemView
from saealib.space._representation import RepresentationSpec

if TYPE_CHECKING:
    from saealib.comparator import Comparator
    from saealib.feedback import FeedbackResult
    from saealib.survivor_selection import SurvivorSelection

_DEFAULT_F = 0.5
_DEFAULT_RATE = 0.9
_TARGET_COLUMN = "target_idx"
_F_COLUMN = "F"
_CR_COLUMN = "CR"


def _checked_population_size(value: int | None) -> int | None:
    return None if value is None else _positive_int("population_size", value)


def _crossover_with_rates(
    crossover: Crossover,
    parents_batch: np.ndarray,
    rates: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    method = getattr(crossover, "_crossover_batch_with_rate", None)
    if callable(method):
        return cast(
            np.ndarray,
            method(parents_batch, rates, bounds, rng=rng),
        )
    method = getattr(crossover, "crossover_batch_with_rate", None)
    if callable(method):
        return cast(
            np.ndarray,
            method(parents_batch, rates, bounds, rng=rng),
        )
    raise ConfigurationError(
        f"{_component_name(crossover)} cannot take per-child crossover rates, so it "
        "cannot be used with a differential-evolution control"
    )


def _role_names(component: object) -> frozenset[str]:
    return frozenset(role.name for role in roles_of(type(component)))


def _checked_mutant_repair(component: object, *, owner: str) -> object:
    roles = _role_names(component)
    if "mutant_repair" not in roles and "repair" not in roles:
        raise ConfigurationError(
            f"{_component_name(component)} cannot take the 'mutant_repair' position "
            f"of {owner}: it does not carry the 'mutant_repair' or 'repair' role"
        )
    return component


def _checked_array(name: str, value: object, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValidationError(f"{name} must have shape {shape}; got {array.shape}")
    return np.array(array, dtype=float, copy=True)


def _checked_ranking(comparator: object, ranking: object, count: int) -> np.ndarray:
    raw = np.asarray(ranking)
    if raw.ndim != 1 or raw.dtype.kind not in "iu":
        raise ValidationError(
            f"{_component_name(comparator)}.rank_population() must return a "
            "one-dimensional integer permutation of the population row indices"
        )
    order = raw.astype(np.intp, copy=False)
    if order.shape != (count,) or not np.array_equal(np.sort(order), np.arange(count)):
        raise ValidationError(
            f"{_component_name(comparator)}.rank_population() must return a "
            "permutation of the population row indices"
        )
    return order


def _checked_survivor_indices(
    selector: object,
    selected: object,
    target_size: int,
    pool_size: int,
) -> np.ndarray:
    raw = np.asarray(selected)
    if raw.ndim != 1 or raw.dtype.kind not in "iu":
        raise ValidationError(
            f"{_component_name(selector)}.select() must return a one-dimensional "
            "integer array of survivor row indices"
        )
    indices = raw.astype(np.intp, copy=False)
    if indices.shape != (target_size,):
        raise ValidationError(
            f"{_component_name(selector)} returned {len(indices)} survivor(s) "
            f"for {target_size} asked"
        )
    if len(indices):
        if indices.min() < 0 or indices.max() >= pool_size:
            raise ValidationError(
                f"{_component_name(selector)}.select() returned survivor indices "
                f"outside [0, {pool_size})"
            )
        if len(np.unique(indices)) != len(indices):
            raise ValidationError(
                f"{_component_name(selector)}.select() returned duplicate "
                "survivor indices"
            )
    return indices


def _match_unique_coordinates(
    owner: str,
    x: np.ndarray,
    pending_x: np.ndarray,
) -> np.ndarray:
    chosen: list[int] = []
    for row in range(len(x)):
        matches = [
            index
            for index in range(len(pending_x))
            if np.array_equal(x[row], pending_x[index], equal_nan=True)
        ]
        if not matches:
            raise ValidationError(
                f"{owner} could not match an offspring row without its trial "
                "metadata columns"
            )
        if len(matches) > 1:
            raise ValidationError(
                f"{owner} cannot recover a unique trial for an offspring row "
                "without metadata: several pending children share the same "
                "coordinates"
            )
        chosen.append(matches[0])
    if len(set(chosen)) != len(chosen):
        raise ValidationError(
            f"{owner} cannot match offspring rows without metadata because "
            "several rows resolve to the same pending child"
        )
    return np.asarray(chosen, dtype=np.intp)


def _minimum_message(
    owner: str,
    base: object,
    n_differences: int,
    required: int,
    available: int,
) -> str:
    return (
        f"{owner} needs at least {required} population rows for "
        f"{_component_name(base)} with n_differences={n_differences}, and only "
        f"{available} row(s) are available"
    )


def _multi_objective_replacement_diagnostic(
    owner: str,
    n_obj: int,
    replacement: object,
) -> Diagnostic | None:
    if n_obj <= 1 or not isinstance(replacement, OneToOneReplacement):
        return None
    return Diagnostic(
        severity=Severity.ERROR,
        code="component_protocol_mismatch",
        message=(
            f"{owner} cannot combine OneToOneReplacement with a multi-objective "
            f"problem ({n_obj} objectives): a non-dominated child would replace "
            "its parent without a strict improvement; use DominanceReplacement "
            "(as GDE3 does) or GDE3 for multi-objective problems"
        ),
        path=ContractPath(components=("algorithm",)),
        resolutions=(
            "Set replacement=DominanceReplacement() on DE or EnsembleDE, or use "
            "GDE3 for multi-objective problems.",
        ),
    )


class DE(Algorithm):
    """Differential evolution with replaceable base, crossover, and selection parts.

    A generation generates one trial child per target row.  Each child is a
    donor vector from ``base`` with scale ``F``, optionally repaired by
    ``mutant_repair`` before ``crossover`` combines it with the target, and
    evaluated.  ``replacement`` compares each evaluated child with its target
    and puts a winning child in the target's position; a non-domination policy
    may add extra children.  When the resulting population is larger than the
    target size, ``survivor_selection`` trims it.

    Parameters
    ----------
    base : saealib.algorithm.de.Base
        Donor policy that chooses the base vector and difference rows.
    n_differences : int
        Positive number of difference pairs in the donor.
    crossover : saealib.crossover.Crossover
        Crossover component that combines a target and its donor and returns
        one child.
    F : float or None, optional
        Fixed non-negative scale factor.  ``None`` uses ``0.5`` when no
        ``control`` is given; it must be omitted with a ``control``.
    control : saealib.algorithm.de.Control or None, optional
        Adaptive parameter controller supplying per-child ``F`` and ``CR``.
    replacement : saealib.algorithm.de.Replacement, optional
        Parent-child replacement policy.  Default is
        :class:`~saealib.algorithm.de.OneToOneReplacement`.
    survivor_selection : saealib.survivor_selection.SurvivorSelection, optional
        Trimming selector applied when replacement leaves more rows than the
        target population size.  Default is
        :class:`~saealib.survivor_selection.Truncation`.
    mutant_repair : saealib.algorithm.de.MutantRepair or saealib.repair.Repair \
            or None, optional
        Local repair applied to donor vectors before crossover.  A repair part
        without a parent uses the optimizer problem's constraints.
    replaced_archive : float, optional
        Non-negative fraction of the target population kept as parents replaced
        by strictly better accepted children in the archive available to donor
        policies.  Default is ``0``.
    population_size : int or None, optional
        Optional positive runtime population size.  It sets the number of
        children requested and the survivor count; it cannot exceed the current
        population size.  ``None`` follows the current population size.

    Notes
    -----
    Categorical variables are refused when the problem is checked.  Integer
    variables are varied as continuous values and rounded, clipped to bounds at
    the outer ``ask()`` exit.  The random stream is the component's run stream.

    References
    ----------
    Storn, R., & Price, K. (1997). Differential evolution - a simple and
    efficient heuristic for global optimization over continuous spaces.
    *Journal of Global Optimization*, 11, 341-359.
    """

    _child_roles: ClassVar[Mapping[str, str]] = {
        "base": "base",
        "crossover": "crossover",
        "control": "control",
        "replacement": "replacement",
        "survivor_selection": "survivor_selection",
    }
    _optional_children: ClassVar[tuple[str, ...]] = ("control", "mutant_repair")
    _representation_requirement = RepresentationSpec(kind="vector")
    _allows_concurrent_asks = False
    _requires_complete_batch = True
    _offspring_limited_by_population = True

    def __init__(
        self,
        base: DifferentialBase,
        n_differences: int,
        crossover: Crossover,
        *,
        F: float | None = None,  # noqa: N803
        control: Control | None = None,
        replacement: Replacement | None = None,
        survivor_selection: SurvivorSelection | None = None,
        mutant_repair: object = None,
        replaced_archive: float = 0,
        population_size: int | None = None,
    ) -> None:
        super().__init__()
        owner = _component_name(self)
        self.base = cast(
            DifferentialBase, _checked_component(base, "base", owner=owner)
        )
        self.n_differences = _positive_int("n_differences", n_differences)
        self.crossover = cast(
            Crossover, _checked_component(crossover, "crossover", owner=owner)
        )
        if (
            getattr(self.crossover, "n_parents", 2) != 2
            or getattr(self.crossover, "n_children", 2) != 1
        ):
            raise ConfigurationError(
                f"{owner} needs a crossover with n_parents=2 and n_children=1, and "
                f"{_component_name(self.crossover)} has n_parents="
                f"{getattr(self.crossover, 'n_parents', None)!r}, n_children="
                f"{getattr(self.crossover, 'n_children', None)!r}"
            )
        checked_control = (
            None
            if control is None
            else cast(Control, _checked_component(control, "control", owner=owner))
        )
        checked_f = None if F is None else _finite_min("F", F, 0.0)
        if checked_control is not None:
            if F is not None:
                raise ConfigurationError(
                    f"{owner} cannot take both F and control: the control supplies "
                    "the scale factor for each child"
                )
            if getattr(self.crossover, "rate", None) is not None:
                raise ConfigurationError(
                    f"{owner} cannot take both a fixed crossover rate and control: "
                    f"{_component_name(self.crossover)} sets rate, and the control "
                    "supplies the crossover rate for each child"
                )
            if not _supports_child_rate(self.crossover):
                raise ConfigurationError(
                    f"{owner} needs a crossover that accepts a per-child rate when "
                    f"control is set, and {_component_name(self.crossover)} does not"
                )
        self.control = checked_control
        self.F = (
            None
            if checked_control is not None
            else (_DEFAULT_F if checked_f is None else checked_f)
        )
        self.replacement = cast(
            Replacement,
            _checked_component(
                replacement if replacement is not None else _default_replacement(),
                "replacement",
                owner=owner,
            ),
        )
        self.survivor_selection = cast(
            Any,
            _checked_component(
                survivor_selection
                if survivor_selection is not None
                else _default_survivor_selection(),
                "survivor_selection",
                owner=owner,
            ),
        )
        self.mutant_repair = (
            None
            if mutant_repair is None
            else _checked_mutant_repair(mutant_repair, owner=owner)
        )
        self.replaced_archive = _finite_min("replaced_archive", replaced_archive, 0.0)
        self.population_size = _checked_population_size(population_size)
        self._archive_x = np.empty((0, 0), dtype=float)
        self._pending_targets: np.ndarray | None = None
        self._pending_F: np.ndarray | None = None
        self._pending_CR: np.ndarray | None = None
        self._pending_x: np.ndarray | None = None
        self._partial_offset = 0
        minimum = self._validate_graph()
        if self.population_size is not None and self.population_size < minimum:
            raise ConfigurationError(
                _minimum_message(
                    owner,
                    self.base,
                    self.n_differences,
                    minimum,
                    self.population_size,
                )
            )

    def _validate_specific_graph(self, owner: str) -> None:
        del owner

    def _validate_graph(self) -> int:
        owner = _component_name(self)
        base = cast(
            DifferentialBase,
            _checked_component(getattr(self, "base", None), "base", owner=owner),
        )
        pairs = _positive_int("n_differences", getattr(self, "n_differences", 0))
        crossover = cast(
            Crossover,
            _checked_component(
                getattr(self, "crossover", None), "crossover", owner=owner
            ),
        )
        if (
            getattr(crossover, "n_parents", 2) != 2
            or getattr(crossover, "n_children", 2) != 1
        ):
            raise ConfigurationError(
                f"{owner} needs a crossover with n_parents=2 and n_children=1, and "
                f"{_component_name(crossover)} has n_parents="
                f"{getattr(crossover, 'n_parents', None)!r}, n_children="
                f"{getattr(crossover, 'n_children', None)!r}"
            )
        control_raw = getattr(self, "control", None)
        control = (
            None
            if control_raw is None
            else cast(Control, _checked_component(control_raw, "control", owner=owner))
        )
        fixed_raw = getattr(self, "F", None)
        if fixed_raw is not None:
            _finite_min("F", fixed_raw, 0.0)
        if control is not None:
            if fixed_raw is not None:
                raise ConfigurationError(
                    f"{owner} cannot take both F and control: the control supplies "
                    "the scale factor for each child"
                )
            if getattr(crossover, "rate", None) is not None:
                raise ConfigurationError(
                    f"{owner} cannot take both a fixed crossover rate and control: "
                    f"{_component_name(crossover)} sets rate, and the control "
                    "supplies the crossover rate for each child"
                )
            if not _supports_child_rate(crossover):
                raise ConfigurationError(
                    f"{owner} needs a crossover that accepts a per-child rate when "
                    f"control is set, and {_component_name(crossover)} does not"
                )
        _checked_component(
            getattr(self, "replacement", None), "replacement", owner=owner
        )
        _checked_component(
            getattr(self, "survivor_selection", None),
            "survivor_selection",
            owner=owner,
        )
        mutant = getattr(self, "mutant_repair", None)
        if mutant is not None:
            _checked_mutant_repair(mutant, owner=owner)
        archive = _finite_min(
            "replaced_archive", getattr(self, "replaced_archive", 0.0), 0.0
        )
        _checked_population_size(getattr(self, "population_size", None))
        self._validate_specific_graph(owner)
        return _checked_donor_requirements(
            base,
            pairs,
            owner=owner,
            replaced_archive=archive,
        )

    def _target_rows(self, current: int, target: int) -> np.ndarray:
        if target >= current:
            return np.arange(current, dtype=np.int64)
        offset = int(self._partial_offset) % current
        rows = (offset + np.arange(target, dtype=np.int64)) % current
        self._partial_offset = (offset + target) % current
        return rows.astype(np.int64, copy=False)

    @updates("population_size")
    def _change_population_size(self, population_size: int | None) -> None:
        self.population_size = _checked_population_size(population_size)

    @updates("F")
    def _change_f(self, F: float | None) -> None:  # noqa: N803
        checked = None if F is None else _finite_min("F", F, 0.0)
        if self.control is not None:
            if checked is not None:
                raise ConfigurationError(
                    f"{_component_name(self)} cannot take both F and control: the "
                    "control supplies the scale factor for each child"
                )
            self.F = None
            return
        self.F = _DEFAULT_F if checked is None else checked

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the per-child trial columns carried through evaluation."""
        del problem
        return [
            PopulationAttribute(_TARGET_COLUMN, np.int64, (), -1),
            PopulationAttribute(_F_COLUMN, np.float64, (), np.nan),
            PopulationAttribute(_CR_COLUMN, np.float64, (), np.nan),
        ]

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Refuse categorical variables, population growth, and invalid bounds."""
        diagnostics: list[Diagnostic] = []
        owner = _component_name(self)
        minimum = self._validate_graph()
        requested = self.population_size
        if requested is None and population_size is not None:
            requested = population_size
        if requested is not None and requested < minimum:
            base = getattr(self, "base", None)
            pairs = getattr(self, "n_differences", 0)
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="component_protocol_mismatch",
                    message=_minimum_message(
                        owner, base, int(pairs), minimum, int(requested)
                    ),
                    path=ContractPath(components=("algorithm",)),
                    resolutions=(
                        f"Use a population of at least {minimum} rows, or choose a "
                        "donor policy and n_differences that need fewer rows.",
                    ),
                )
            )
        multi_objective = _multi_objective_replacement_diagnostic(
            owner, int(problem.n_obj), getattr(self, "replacement", None)
        )
        if multi_objective is not None:
            diagnostics.append(multi_objective)
        if problem.categorical_mask.any():
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="component_protocol_mismatch",
                    message=(
                        f"{_component_name(self)} varies continuous and integer "
                        "variables, and the problem has categorical variables"
                    ),
                    path=ContractPath(components=("algorithm",)),
                    resolutions=(
                        "Use a continuous or integer problem for "
                        f"{_component_name(self)}, or use an algorithm that handles "
                        "categorical variables.",
                    ),
                )
            )
        if (
            population_size is not None
            and self.population_size is not None
            and self.population_size > population_size
        ):
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="component_protocol_mismatch",
                    message=(
                        f"{_component_name(self)} cannot grow population_size from "
                        f"{population_size} to {self.population_size}: differential "
                        "evolution proposes at most one child per current row"
                    ),
                    path=ContractPath(components=("algorithm",)),
                    resolutions=(
                        "Set population_size to at most the current population size.",
                    ),
                )
            )
        _driver_bounds(cast(Any, problem))
        return tuple(diagnostics)

    def _requested_count(self, n_offspring: int | None, current: int) -> int:
        if n_offspring is not None:
            target = _positive_int("n_offspring", n_offspring)
        elif self.population_size is not None:
            target = self.population_size
        else:
            target = current
        if target > current:
            raise ValidationError(
                f"{_component_name(self)} cannot propose {target} children for a "
                f"population of {current} row(s): population_size and n_offspring "
                "cannot exceed the current population size"
            )
        return target

    def _archive_view(self, dim: int) -> np.ndarray:
        archive = np.asarray(self._archive_x, dtype=float)
        if archive.ndim != 2:
            raise ValidationError(
                "the replaced archive must be a two-dimensional array"
            )
        if archive.shape[1] != dim:
            if archive.size == 0:
                return np.empty((0, dim), dtype=float)
            raise ValidationError(
                f"the replaced archive has dimension {archive.shape[1]}, expected {dim}"
            )
        return archive.copy()

    def _sample_parameters(
        self,
        population: Population,
        target_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        count = len(target_indices)
        if self.control is not None:
            sampled = self.control.sample(population, target_indices, rng=self.rng)
            if not isinstance(sampled, tuple) or len(sampled) != 2:
                raise ValidationError(
                    f"{_component_name(self.control)}.sample() must return an (F, CR) "
                    "pair"
                )
            raw_f, raw_cr = sampled
            f_values = _checked_array(_F_COLUMN, raw_f, (count,))
            cr_values = _checked_array(_CR_COLUMN, raw_cr, (count,))
            if not np.all(np.isfinite(f_values)) or np.any(f_values < 0.0):
                raise ValidationError("sampled F must be finite and non-negative")
            if (
                not np.all(np.isfinite(cr_values))
                or np.any(cr_values < 0.0)
                or np.any(cr_values > 1.0)
            ):
                raise ValidationError("sampled CR must be finite and in [0, 1]")
            return f_values, cr_values
        fixed_f = _DEFAULT_F if self.F is None else float(self.F)
        f_values = np.full(count, fixed_f, dtype=float)
        rate = getattr(self.crossover, "rate", None)
        effective_rate = _DEFAULT_RATE if rate is None else float(rate)
        cr_values = np.full(count, effective_rate, dtype=float)
        return f_values, cr_values

    def _repair_mutants(
        self,
        mutants: np.ndarray,
        parent_rows: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray],
    ) -> np.ndarray:
        repair: Any = self.mutant_repair
        if repair is None:
            return mutants
        lb, ub = (np.asarray(value, dtype=float) for value in bounds)
        roles = _role_names(repair)
        repaired = np.empty_like(mutants)
        constraints = tuple(getattr(self.problem, "constraints", None) or ())
        for row in range(len(mutants)):
            candidate = mutants[row]
            if "mutant_repair" in roles:
                repaired[row] = np.asarray(
                    repair.repair(  # type: ignore[attr-defined]
                        candidate,
                        parent=parent_rows[row],
                        lb=lb,
                        ub=ub,
                    ),
                    dtype=float,
                )
            else:
                repaired[row] = np.asarray(
                    repair.repair(  # type: ignore[attr-defined]
                        candidate,
                        constraints=constraints,
                        lb=lb,
                        ub=ub,
                    ),
                    dtype=float,
                )
        return repaired

    def ask(
        self,
        population: Population,
        archive: Archive,
        *,
        n_offspring: int | None,
        comparator: Comparator,
    ) -> Population:
        """Return one trial child for each target row."""
        del archive
        if self.problem.categorical_mask.any():
            raise ConfigurationError(
                f"{_component_name(self)} cannot vary categorical variables"
            )
        current = len(population)
        target = self._requested_count(n_offspring, current)
        minimum = self._validate_graph()
        if current < minimum:
            raise ValidationError(
                _minimum_message(
                    _component_name(self),
                    self.base,
                    self.n_differences,
                    minimum,
                    current,
                )
            )
        future = current if self.population_size is None else self.population_size
        if future < minimum:
            raise ValidationError(
                _minimum_message(
                    _component_name(self),
                    self.base,
                    self.n_differences,
                    minimum,
                    future,
                )
            )
        if target == 0:
            return population.empty_like(capacity=0)
        dim = self.problem.dim
        x = np.array(population.get_array("x"), dtype=float, copy=True)
        target_indices = self._target_rows(current, target)
        bounds = _driver_bounds(self.problem).bounds
        direction = np.asarray(self.problem.direction, dtype=float)
        ranking_pop = _copy_population_rows(population)
        ranking = _checked_ranking(
            comparator,
            comparator.rank_population(ranking_pop, direction=direction),
            current,
        )
        f_values, cr_values = self._sample_parameters(population, target_indices)
        mutants = np.asarray(
            self.base.donor(
                x,
                target_indices,
                f_values,
                ranking=ranking,
                archive=self._archive_view(dim),
                n_differences=self.n_differences,
                rng=self.rng,
            ),
            dtype=float,
        )
        if mutants.shape != (target, dim):
            raise ValidationError(
                f"{_component_name(self.base)}.donor() returned shape "
                f"{mutants.shape}; expected ({target}, {dim})"
            )
        mutants = self._repair_mutants(mutants, x[target_indices], bounds)
        parents_batch = np.stack([x[target_indices], mutants], axis=1)
        lb, ub = (np.asarray(value, dtype=float) for value in bounds)
        if self.control is not None:
            children = _crossover_with_rates(
                self.crossover,
                parents_batch,
                cr_values,
                (lb, ub),
                self.rng,
            )
        else:
            children = self.crossover.crossover_batch(
                parents_batch, (lb, ub), rng=self.rng
            )
        children = np.asarray(children, dtype=float)
        if children.shape != (target, 1, dim):
            raise ValidationError(
                f"{_component_name(self.crossover)} returned shape {children.shape}; "
                f"expected ({target}, 1, {dim})"
            )
        child_x = children[:, 0, :]
        candidates = population.empty_like(capacity=target)
        candidates.extend(
            {
                "x": child_x,
                _TARGET_COLUMN: target_indices,
                _F_COLUMN: f_values,
                _CR_COLUMN: cr_values,
            }
        )
        self._pending_targets = target_indices.copy()
        self._pending_F = f_values.copy()
        self._pending_CR = cr_values.copy()
        self._pending_x = child_x.copy()
        return candidates

    def _offspring_metadata(
        self,
        population: Population,
        offspring: Population,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        count = len(offspring)
        from_columns = _TARGET_COLUMN in offspring.schema
        if from_columns and count:
            raw_targets = np.asarray(
                offspring.get_array(_TARGET_COLUMN), dtype=np.int64
            )
            sentinel_parameters = True
            if _F_COLUMN in offspring.schema:
                sentinel_parameters = sentinel_parameters and bool(
                    np.all(
                        np.isnan(
                            np.asarray(offspring.get_array(_F_COLUMN), dtype=float)
                        )
                    )
                )
            if _CR_COLUMN in offspring.schema:
                sentinel_parameters = sentinel_parameters and bool(
                    np.all(
                        np.isnan(
                            np.asarray(offspring.get_array(_CR_COLUMN), dtype=float)
                        )
                    )
                )
            if (
                np.all(raw_targets == -1)
                and sentinel_parameters
                and self._pending_targets is not None
            ):
                from_columns = False
        if from_columns:
            targets = np.asarray(offspring.get_array(_TARGET_COLUMN), dtype=np.int64)
            if _F_COLUMN in offspring.schema:
                f_values = np.asarray(offspring.get_array(_F_COLUMN), dtype=float)
            elif self.control is None:
                assert self.F is not None
                f_values = np.full(count, float(self.F), dtype=float)
            else:
                raise ValidationError(
                    f"{_component_name(self)} needs the {_F_COLUMN!r} column on "
                    "offspring when a control is set"
                )
            if _CR_COLUMN in offspring.schema:
                cr_values = np.asarray(offspring.get_array(_CR_COLUMN), dtype=float)
            elif self.control is None:
                rate = getattr(self.crossover, "rate", None)
                cr_values = np.full(
                    count,
                    _DEFAULT_RATE if rate is None else float(rate),
                    dtype=float,
                )
            else:
                raise ValidationError(
                    f"{_component_name(self)} needs the {_CR_COLUMN!r} column on "
                    "offspring when a control is set"
                )
        else:
            pending_targets = self._pending_targets
            pending_x = self._pending_x
            if (
                pending_targets is None
                or pending_x is None
                or self._pending_F is None
                or self._pending_CR is None
            ):
                raise ValidationError(
                    f"{_component_name(self)} needs the {_TARGET_COLUMN!r} column on "
                    "offspring rows to match them with their targets"
                )
            x = np.asarray(offspring.get_array("x"), dtype=float)
            chosen = _match_unique_coordinates(_component_name(self), x, pending_x)
            targets = np.asarray(pending_targets[chosen], dtype=np.int64)
            f_values = np.asarray(self._pending_F[chosen], dtype=float)
            cr_values = np.asarray(self._pending_CR[chosen], dtype=float)
        if targets.shape != (count,):
            raise ValidationError(
                f"{_TARGET_COLUMN} must hold one target index per offspring row"
            )
        if f_values.shape != (count,) or cr_values.shape != (count,):
            raise ValidationError("F and CR must hold one value per offspring row")
        if self.control is not None:
            if not np.all(np.isfinite(f_values)) or np.any(f_values < 0.0):
                raise ValidationError(
                    "offspring F values must be finite and non-negative"
                )
            if (
                not np.all(np.isfinite(cr_values))
                or np.any(cr_values < 0.0)
                or np.any(cr_values > 1.0)
            ):
                raise ValidationError(
                    "offspring CR values must be finite and in [0, 1]"
                )
        if count:
            if targets.min() < 0 or targets.max() >= len(population):
                raise ValidationError(
                    f"offspring target indices must lie in [0, {len(population)})"
                )
            if len(np.unique(targets)) != len(targets):
                raise ValidationError(
                    "offspring rows must not name the same target twice"
                )
        return targets.astype(np.intp), f_values, cr_values

    def _update_archive(
        self,
        population: Population,
        replacement_result: Population,
        target_size: int,
        *,
        offspring: Population | None = None,
        parent_indices: np.ndarray | None = None,
        comparator: Comparator | None = None,
    ) -> None:
        if not len(population):
            return
        dim = population.get_array("x").shape[1]
        capacity = int(np.floor(float(self.replaced_archive) * target_size))
        if self.replaced_archive <= 0.0 or capacity <= 0:
            self._archive_x = np.empty((0, dim), dtype=float)
            return
        archive = self._archive_view(dim)
        removed: list[int] = []
        if "id" in population.schema and "id" in replacement_result.schema:
            old_ids = np.asarray(population.get_array("id"), dtype=np.int64)
            new_ids = {
                int(value)
                for value in np.asarray(
                    replacement_result.get_array("id"), dtype=np.int64
                )
                if int(value) >= 0
            }
            if len(old_ids) and np.any(old_ids >= 0):
                removed = [
                    row
                    for row, value in enumerate(old_ids)
                    if int(value) >= 0 and int(value) not in new_ids
                ]
        if not removed and len(replacement_result) >= len(population):
            for row in range(len(population)):
                if not _rows_equal(population, row, replacement_result, row):
                    removed.append(row)
        improved = set(removed)
        if (
            removed
            and offspring is not None
            and parent_indices is not None
            and comparator is not None
        ):
            from saealib.algorithm.de._replacement import (
                _compare_rows,
                _direction_of,
            )

            targets = np.asarray(parent_indices, dtype=np.intp)
            accepted = self._accepted_mask(offspring, replacement_result)
            direction = _direction_of(self, comparator)
            improved = set()
            for target in removed:
                for child_row in np.flatnonzero(targets == int(target)):
                    if not accepted[child_row]:
                        continue
                    recorded = _recorded_strict_outcome(
                        offspring,
                        int(child_row),
                        population,
                        int(target),
                    )
                    if recorded is None:
                        sign = _compare_rows(
                            offspring,
                            int(child_row),
                            population,
                            int(target),
                            comparator,
                            direction,
                        )
                        recorded = sign < 0
                    if recorded:
                        improved.add(int(target))
                        break
        added = np.array(
            population.get_array("x")[sorted(improved)],
            dtype=float,
            copy=True,
        )
        if len(added):
            archive = np.vstack([archive, added])
        while len(archive) > capacity:
            drop = int(self.rng.integers(0, len(archive)))
            archive = np.delete(archive, drop, axis=0)
        self._archive_x = archive

    def _accepted_mask(
        self, offspring: Population, next_population: Population
    ) -> np.ndarray:
        count = len(offspring)
        if "id" in offspring.schema and "id" in next_population.schema:
            ids = np.asarray(offspring.get_array("id"), dtype=np.int64)
            present = {
                int(value)
                for value in np.asarray(next_population.get_array("id"), dtype=np.int64)
                if int(value) >= 0
            }
            if len(ids) and np.all(ids >= 0) and present:
                return np.asarray([int(value) in present for value in ids], dtype=bool)
        accepted = np.zeros(count, dtype=bool)
        used: set[int] = set()
        for row in range(count):
            for other in range(len(next_population)):
                if other in used:
                    continue
                if _rows_equal(offspring, row, next_population, other):
                    accepted[row] = True
                    used.add(other)
                    break
        return accepted

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: FeedbackResult,
        *,
        comparator: Comparator,
    ) -> Population:
        """Return the next population after replacement and survivor selection."""
        with _comparison_cache():
            return self._tell_uncached(
                population,
                offspring,
                feedback,
                comparator=comparator,
            )

    def _tell_uncached(
        self,
        population: Population,
        offspring: Population,
        feedback: FeedbackResult,
        *,
        comparator: Comparator,
    ) -> Population:
        del feedback
        if not len(offspring):
            return _copy_population_rows(population)
        targets, f_values, cr_values = self._offspring_metadata(population, offspring)
        replacement = self.replacement.replace(
            population,
            offspring,
            parent_indices=targets,
            comparator=comparator,
        )
        if not isinstance(replacement, Population):
            raise ValidationError(
                f"{_component_name(self.replacement)}.replace() must return a "
                "Population"
            )
        if set(replacement.schema) != set(population.schema):
            raise ValidationError(
                f"{_component_name(self.replacement)}.replace() must keep the "
                "population schema"
            )
        target_size = (
            self.population_size
            if self.population_size is not None
            else len(population)
        )
        if target_size > len(population):
            raise ValidationError(
                f"{_component_name(self)} cannot grow from {len(population)} to "
                f"{target_size}: population_size cannot exceed the current row count"
            )
        self._update_archive(
            population,
            replacement,
            target_size,
            offspring=offspring,
            parent_indices=targets,
            comparator=comparator,
        )
        if len(replacement) > target_size:
            selected = self.survivor_selection.select(
                replacement,
                target_size,
                rng=None,
                first_child=None,
                comparator=comparator,
            )
            indices = _checked_survivor_indices(
                self.survivor_selection,
                selected,
                target_size,
                len(replacement),
            )
            next_population = replacement.extract(indices)
        else:
            next_population = replacement
        if self.control is not None:
            accepted = self._accepted_mask(offspring, next_population)
            self.control.learn(
                population,
                offspring,
                parent_indices=targets,
                F=f_values,
                CR=cr_values,
                accepted=accepted,
                comparator=comparator,
            )
        return next_population


def _rows_equal(
    first: Population, first_row: int, second: Population, second_row: int
) -> bool:
    if set(first.schema) != set(second.schema):
        return False
    for name in first.schema:
        if name == "id":
            continue
        left = np.asarray(first.get_array(name)[first_row])
        right = np.asarray(second.get_array(name)[second_row])
        if left.shape != right.shape:
            return False
        if left.dtype.hasobject or right.dtype.hasobject:
            if not np.all(left == right):
                return False
        elif left.dtype.kind in "fc" or right.dtype.kind in "fc":
            if not np.array_equal(left, right, equal_nan=True):
                return False
        elif not np.array_equal(left, right):
            return False
    return True


__all__ = ["DE"]
