"""Ensemble differential evolution over several DE variants."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from saealib._argument_checks import _finite_min
from saealib._component_names import _component_name
from saealib.algorithm._de import (
    _CR_COLUMN,
    _DEFAULT_RATE,
    _F_COLUMN,
    _TARGET_COLUMN,
    DE,
    _checked_array,
    _checked_mutant_repair,
    _checked_population_size,
    _checked_ranking,
    _checked_survivor_indices,
    _crossover_with_rates,
    _match_unique_coordinates,
    _multi_objective_replacement_diagnostic,
)
from saealib.algorithm.base import (
    _copy_population_rows,
    _driver_bounds,
)
from saealib.algorithm.de._allocation import Allocation
from saealib.algorithm.de._helpers import (
    _checked_component,
    _default_replacement,
    _default_survivor_selection,
)
from saealib.algorithm.de._replacement import Replacement, _comparison_cache
from saealib.algorithm.de._variant import Variant, _checked_variant_configuration
from saealib.component.parameters import updates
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
    from saealib.survivor_selection import SurvivorSelection

_VARIANT_COLUMN = "variant_idx"


@register("algorithm.EnsembleDE")
class EnsembleDE(DE):
    """Differential evolution mixing several trial-generation variants.

    Each generation, ``allocation`` decides which parent rows and variants
    produce children.  Every variant uses its own base policy, difference
    count, crossover, and fixed or adaptive parameter control.  Evaluated
    children are collected through feedback; the best child of each target is
    compared with that target through the shared replacement policy, overflow
    rows pass through survivor selection, and archive, allocation, and
    variant controls learn from the result.

    Parameters
    ----------
    variants : sequence of saealib.algorithm.de.Variant
        Non-empty variants that produce trial children.  The order defines
        the variant index used in selection and allocation.
    allocation : saealib.algorithm.de.Allocation
        Child-allocation policy that assigns parent rows and variants.
    replacement : saealib.algorithm.de.Replacement, optional
        Parent-child replacement policy.  Default is
        :class:`~saealib.algorithm.de.OneToOneReplacement`.
    survivor_selection : saealib.survivor_selection.SurvivorSelection, optional
        Trimming selector applied when replacement leaves more rows than the
        target population size.  Default is
        :class:`~saealib.survivor_selection.Truncation`.
    mutant_repair : saealib.algorithm.de.MutantRepair or saealib.repair.Repair \
            or None, optional
        Local repair applied to donor vectors before crossover.
    replaced_archive : float, optional
        Non-negative fraction of the target population kept as strictly
        replaced parents.  Default is ``0``.
    population_size : int or None, optional
        Optional positive runtime population size.  It sets the number of
        target parents requested and the survivor count, and cannot exceed the
        current population size.  ``None`` follows the current population
        size.

    Notes
    -----
    Categorical variables are refused when the problem is checked.  Candidate
    rows carry ``target_idx``, ``variant_idx``, ``F``, and ``CR`` columns, so
    every returned child keeps its target and variant metadata.  The algorithm
    requires complete feedback batches, and each variant's control learns only
    from the children of that variant.
    """

    _child_roles: ClassVar[Mapping[str, str]] = {
        "allocation": "allocation",
        "replacement": "replacement",
        "survivor_selection": "survivor_selection",
    }
    _optional_children: ClassVar[tuple[str, ...]] = ("mutant_repair",)
    _representation_requirement = RepresentationSpec(kind="vector")
    _allows_concurrent_asks = False
    _requires_complete_batch = True

    def __init__(
        self,
        variants: Sequence[Variant],
        allocation: Allocation,
        *,
        replacement: Replacement | None = None,
        survivor_selection: SurvivorSelection | None = None,
        mutant_repair: object = None,
        replaced_archive: float = 0,
        population_size: int | None = None,
    ) -> None:
        super(DE, self).__init__()
        owner = _component_name(self)
        if isinstance(variants, (str, bytes)) or not isinstance(variants, Sequence):
            raise ConfigurationError(
                f"{owner} needs a non-empty sequence of Variant components"
            )
        checked_variants: list[Variant] = []
        for variant in variants:
            if not isinstance(variant, Variant):
                raise ConfigurationError(
                    f"{owner} needs Variant components in variants, and "
                    f"{_component_name(variant)} is not a Variant"
                )
            checked_variants.append(variant)
        if not checked_variants:
            raise ValidationError(f"{owner} needs at least one variant")
        self.variants = checked_variants
        self.allocation = cast(
            Allocation,
            _checked_component(allocation, "allocation", owner=owner),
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
        self._pending_variants: np.ndarray | None = None
        self._pending_F: np.ndarray | None = None
        self._pending_CR: np.ndarray | None = None
        self._pending_x: np.ndarray | None = None
        self._partial_offset = 0
        minimum = self._validate_graph()
        if self.population_size is not None and self.population_size < minimum:
            raise ConfigurationError(
                f"{owner} needs at least {minimum} population rows for its "
                f"variants, and population_size is {self.population_size}"
            )

    def _validate_graph(self) -> int:
        owner = _component_name(self)
        variants = getattr(self, "variants", None)
        if isinstance(variants, (str, bytes)) or not isinstance(variants, Sequence):
            raise ConfigurationError(
                f"{owner} needs a non-empty sequence of Variant components"
            )
        if not len(variants):
            raise ValidationError(f"{owner} needs at least one variant")
        minimum = 1
        for variant in variants:
            if not isinstance(variant, Variant):
                raise ConfigurationError(
                    f"{owner} needs Variant components in variants, and "
                    f"{_component_name(variant)} is not a Variant"
                )
            _, _, _, _, _, required = _checked_variant_configuration(
                getattr(variant, "base", None),
                getattr(variant, "n_differences", 0),
                getattr(variant, "crossover", None),
                getattr(variant, "F", None),
                getattr(variant, "control", None),
                owner=_component_name(variant),
            )
            minimum = max(minimum, required)
        _checked_component(getattr(self, "allocation", None), "allocation", owner=owner)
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
        _finite_min("replaced_archive", getattr(self, "replaced_archive", 0.0), 0.0)
        _checked_population_size(getattr(self, "population_size", None))
        return minimum

    @updates("population_size")
    def _change_population_size(self, population_size: int | None) -> None:
        self.population_size = _checked_population_size(population_size)

    @updates("F")
    def _change_f(self, F: float | None) -> None:  # noqa: N803
        del F
        raise ConfigurationError(
            f"{_component_name(self)} keeps fixed F on each Variant; change the "
            "variant's F or control instead"
        )

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the per-child trial columns carried through evaluation."""
        del problem
        return [
            PopulationAttribute(_TARGET_COLUMN, np.int64, (), -1),
            PopulationAttribute(_VARIANT_COLUMN, np.int64, (), -1),
            PopulationAttribute(_F_COLUMN, np.float64, (), np.nan),
            PopulationAttribute(_CR_COLUMN, np.float64, (), np.nan),
        ]

    def _variant_parameters(
        self,
        variant: Variant,
        population: Population,
        parent_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        count = len(parent_indices)
        if variant.control is not None:
            sampled = variant.control.sample(population, parent_indices, rng=self.rng)
            if not isinstance(sampled, tuple) or len(sampled) != 2:
                raise ValidationError(
                    f"{_component_name(variant.control)}.sample() must return an "
                    "(F, CR) pair"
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
        fixed_f = 0.5 if variant.F is None else float(variant.F)
        f_values = np.full(count, fixed_f, dtype=float)
        rate = getattr(variant.crossover, "rate", None)
        effective_rate = _DEFAULT_RATE if rate is None else float(rate)
        cr_values = np.full(count, effective_rate, dtype=float)
        return f_values, cr_values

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
            diagnostics.append(
                Diagnostic(
                    severity=Severity.ERROR,
                    code="component_protocol_mismatch",
                    message=(
                        f"{owner} needs at least {minimum} population rows for "
                        f"its variants, and only {int(requested)} row(s) are "
                        "available"
                    ),
                    path=ContractPath(components=("algorithm",)),
                    resolutions=(
                        f"Use a population of at least {minimum} rows, or choose "
                        "variants that need fewer rows.",
                    ),
                )
            )
        learned_count = getattr(self.allocation, "_learned_variant_count", None)
        if callable(learned_count):
            learned = learned_count()
            if learned is not None and learned != len(self.variants):
                diagnostics.append(
                    Diagnostic(
                        severity=Severity.ERROR,
                        code="component_protocol_mismatch",
                        message=(
                            f"{owner} cannot change the number of variants from "
                            f"{learned} to {len(self.variants)} after "
                            f"{_component_name(self.allocation)} learned that "
                            "variant count"
                        ),
                        path=ContractPath(components=("algorithm",)),
                        resolutions=(
                            "Keep the learned variant count and replace the "
                            "variants with the same number of entries, or use a "
                            "fresh allocation for a different count.",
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
                        f"{owner} varies continuous and integer variables, and the "
                        "problem has categorical variables"
                    ),
                    path=ContractPath(components=("algorithm",)),
                    resolutions=(
                        "Use a continuous or integer problem for "
                        f"{owner}, or use an algorithm that handles categorical "
                        "variables.",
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
                        f"{owner} cannot grow population_size from "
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

    def ask(
        self,
        population: Population,
        archive: Archive,
        *,
        n_offspring: int | None,
        comparator: Comparator,
    ) -> Population:
        """Return the allocated trial children of all variants."""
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
                f"{_component_name(self)} needs at least {minimum} population "
                f"rows for its variants, and only {current} row(s) are available"
            )
        future = current if self.population_size is None else self.population_size
        if future < minimum:
            raise ValidationError(
                f"{_component_name(self)} needs at least {minimum} population "
                f"rows for its variants, and {future} row(s) would remain"
            )
        if target == 0:
            return population.empty_like(capacity=0)
        dim = self.problem.dim
        x = np.array(population.get_array("x"), dtype=float, copy=True)
        target_rows = self._target_rows(current, target)
        bounds = _driver_bounds(self.problem).bounds
        direction = np.asarray(self.problem.direction, dtype=float)
        ranking_pop = _copy_population_rows(population)
        ranking = _checked_ranking(
            comparator,
            comparator.rank_population(ranking_pop, direction=direction),
            current,
        )
        allocated = self.allocation.pairs(target, len(self.variants), rng=self.rng)
        if not isinstance(allocated, tuple) or len(allocated) != 2:
            raise ValidationError(
                f"{_component_name(self.allocation)}.pairs() must return parent and "
                "variant index arrays"
            )
        raw_parents, raw_variants = allocated
        parents_array = np.asarray(raw_parents)
        variants_array = np.asarray(raw_variants)
        if (
            parents_array.ndim != 1
            or parents_array.dtype.kind not in "iu"
            or variants_array.ndim != 1
            or variants_array.dtype.kind not in "iu"
        ):
            raise ValidationError(
                f"{_component_name(self.allocation)}.pairs() must return "
                "one-dimensional integer arrays"
            )
        parent_indices = parents_array.astype(np.int64, copy=False)
        variant_indices = variants_array.astype(np.int64, copy=False)
        if parent_indices.shape != variant_indices.shape:
            raise ValidationError(
                f"{_component_name(self.allocation)}.pairs() returned different "
                "numbers of parent and variant indices"
            )
        count = len(parent_indices)
        if count and (np.min(parent_indices) < 0 or np.max(parent_indices) >= target):
            raise ValidationError(f"allocated parent indices must lie in [0, {target})")
        if count and (
            np.min(variant_indices) < 0 or np.max(variant_indices) >= len(self.variants)
        ):
            raise ValidationError(
                f"allocated variant indices must lie in [0, {len(self.variants)})"
            )
        if count == 0:
            return population.empty_like(capacity=0)
        parent_indices = target_rows[parent_indices]
        child_x = np.empty((count, dim), dtype=float)
        f_values = np.empty(count, dtype=float)
        cr_values = np.empty(count, dtype=float)
        lb, ub = (np.asarray(value, dtype=float) for value in bounds)
        for variant_index, variant in enumerate(self.variants):
            rows = np.flatnonzero(variant_indices == variant_index)
            if not len(rows):
                continue
            child_parents = parent_indices[rows]
            variant_f, variant_cr = self._variant_parameters(
                variant, population, child_parents
            )
            mutants = np.asarray(
                variant.base.donor(
                    x,
                    child_parents,
                    variant_f,
                    ranking=ranking,
                    archive=self._archive_view(dim),
                    n_differences=variant.n_differences,
                    rng=self.rng,
                ),
                dtype=float,
            )
            if mutants.shape != (len(rows), dim):
                raise ValidationError(
                    f"{_component_name(variant.base)}.donor() returned shape "
                    f"{mutants.shape}; expected ({len(rows)}, {dim})"
                )
            mutants = self._repair_mutants(mutants, x[child_parents], bounds)
            parents_batch = np.stack([x[child_parents], mutants], axis=1)
            if variant.control is not None:
                children = _crossover_with_rates(
                    variant.crossover,
                    parents_batch,
                    variant_cr,
                    (lb, ub),
                    self.rng,
                )
            else:
                children = variant.crossover.crossover_batch(
                    parents_batch, (lb, ub), rng=self.rng
                )
            children = np.asarray(children, dtype=float)
            if children.shape != (len(rows), 1, dim):
                raise ValidationError(
                    f"{_component_name(variant.crossover)} returned shape "
                    f"{children.shape}; expected ({len(rows)}, 1, {dim})"
                )
            child_x[rows] = children[:, 0, :]
            f_values[rows] = variant_f
            cr_values[rows] = variant_cr
        candidates = population.empty_like(capacity=count)
        candidates.extend(
            {
                "x": child_x,
                _TARGET_COLUMN: parent_indices,
                _VARIANT_COLUMN: variant_indices,
                _F_COLUMN: f_values,
                _CR_COLUMN: cr_values,
            }
        )
        self._pending_targets = parent_indices.copy()
        self._pending_variants = variant_indices.copy()
        self._pending_F = f_values.copy()
        self._pending_CR = cr_values.copy()
        self._pending_x = child_x.copy()
        return candidates

    def _match_pending_rows(self, x: np.ndarray) -> np.ndarray:
        pending_x = self._pending_x
        if (
            pending_x is None
            or self._pending_targets is None
            or self._pending_variants is None
            or self._pending_F is None
            or self._pending_CR is None
        ):
            raise ValidationError(
                f"{_component_name(self)} needs the {_TARGET_COLUMN!r} and "
                f"{_VARIANT_COLUMN!r} columns on offspring rows to match them with "
                "their targets"
            )
        return _match_unique_coordinates(_component_name(self), x, pending_x)

    def _ensemble_metadata(
        self,
        population: Population,
        offspring: Population,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        count = len(offspring)
        x = np.asarray(offspring.get_array("x"), dtype=float)
        chosen: np.ndarray | None = None
        has_columns = (
            _TARGET_COLUMN in offspring.schema and _VARIANT_COLUMN in offspring.schema
        )
        from_columns = False
        if has_columns and count:
            raw_targets = np.asarray(
                offspring.get_array(_TARGET_COLUMN), dtype=np.int64
            )
            raw_variants = np.asarray(
                offspring.get_array(_VARIANT_COLUMN), dtype=np.int64
            )
            sentinel_metadata = bool(
                np.all(raw_targets == -1) and np.all(raw_variants == -1)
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
            from_columns = not (sentinel_metadata and sentinel_parameters)
        if from_columns:
            targets = raw_targets
            variants = raw_variants
            if _F_COLUMN in offspring.schema and _CR_COLUMN in offspring.schema:
                f_values = np.asarray(offspring.get_array(_F_COLUMN), dtype=float)
                cr_values = np.asarray(offspring.get_array(_CR_COLUMN), dtype=float)
            else:
                chosen = self._match_pending_rows(x)
                assert self._pending_F is not None
                assert self._pending_CR is not None
                f_values = np.asarray(self._pending_F[chosen], dtype=float)
                cr_values = np.asarray(self._pending_CR[chosen], dtype=float)
        else:
            chosen = self._match_pending_rows(x)
            assert self._pending_targets is not None
            assert self._pending_variants is not None
            assert self._pending_F is not None
            assert self._pending_CR is not None
            targets = np.asarray(self._pending_targets[chosen], dtype=np.int64)
            variants = np.asarray(self._pending_variants[chosen], dtype=np.int64)
            f_values = np.asarray(self._pending_F[chosen], dtype=float)
            cr_values = np.asarray(self._pending_CR[chosen], dtype=float)
        if targets.shape != (count,) or variants.shape != (count,):
            raise ValidationError(
                f"{_TARGET_COLUMN} and {_VARIANT_COLUMN} must hold one value per "
                "offspring row"
            )
        if f_values.shape != (count,) or cr_values.shape != (count,):
            raise ValidationError("F and CR must hold one value per offspring row")
        if not np.all(np.isfinite(f_values)) or np.any(f_values < 0.0):
            raise ValidationError("offspring F values must be finite and non-negative")
        if (
            not np.all(np.isfinite(cr_values))
            or np.any(cr_values < 0.0)
            or np.any(cr_values > 1.0)
        ):
            raise ValidationError("offspring CR values must be finite and in [0, 1]")
        if count:
            if np.min(targets) < 0 or np.max(targets) >= len(population):
                raise ValidationError(
                    f"offspring target indices must lie in [0, {len(population)})"
                )
            if np.min(variants) < 0 or np.max(variants) >= len(self.variants):
                raise ValidationError(
                    f"offspring variant indices must lie in [0, {len(self.variants)})"
                )
        return (
            targets.astype(np.intp, copy=False),
            variants.astype(np.intp, copy=False),
            f_values,
            cr_values,
        )

    def _best_rows(
        self,
        offspring: Population,
        targets: np.ndarray,
        comparator: Comparator,
    ) -> tuple[np.ndarray, np.ndarray]:
        chosen: list[int] = []
        direction = np.asarray(self.problem.direction, dtype=float)
        for target in np.unique(targets):
            rows = np.flatnonzero(targets == target)
            if len(rows) == 1:
                chosen.append(int(rows[0]))
                continue
            group = offspring.extract(rows)
            order = _checked_ranking(
                comparator,
                comparator.rank_population(group, direction=direction),
                len(rows),
            )
            chosen.append(int(rows[int(order[0])]))
        chosen_rows = np.asarray(chosen, dtype=np.intp)
        return chosen_rows, targets[chosen_rows]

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
        targets, variants, f_values, cr_values = self._ensemble_metadata(
            population, offspring
        )
        chosen_rows, selected_parents = self._best_rows(offspring, targets, comparator)
        selected = offspring.extract(chosen_rows)
        replacement = self.replacement.replace(
            population,
            selected,
            parent_indices=selected_parents,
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
            offspring=selected,
            parent_indices=selected_parents,
            comparator=comparator,
        )
        if len(replacement) > target_size:
            survivors = self.survivor_selection.select(
                replacement,
                target_size,
                rng=None,
                first_child=None,
                comparator=comparator,
            )
            indices = _checked_survivor_indices(
                self.survivor_selection,
                survivors,
                target_size,
                len(replacement),
            )
            next_population = replacement.extract(indices)
        else:
            next_population = replacement
        accepted = self._accepted_mask(offspring, next_population)
        self.allocation.learn(
            population,
            offspring,
            parent_indices=targets,
            variant_indices=variants,
            F=f_values,
            CR=cr_values,
            accepted=accepted,
            comparator=comparator,
        )
        for variant_index, variant in enumerate(self.variants):
            if variant.control is None:
                continue
            rows = np.flatnonzero(variants == variant_index)
            if not len(rows):
                continue
            subset = offspring.extract(rows)
            variant.control.learn(
                population,
                subset,
                parent_indices=targets[rows],
                F=f_values[rows],
                CR=cr_values[rows],
                accepted=accepted[rows],
                comparator=comparator,
            )
        return next_population


__all__ = ["EnsembleDE"]
