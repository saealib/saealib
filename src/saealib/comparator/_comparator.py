"""Comparators rank and compare rows of an optimization population."""

from __future__ import annotations

import contextlib
import operator
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib._weights import _validate_weights
from saealib.comparator._nds import (
    NonDominatedSorter,
    crowding_distance_all_fronts,
    non_dominated_sort,
    spea2_fitness,
    spea2_truncation_order,
)
from saealib.comparator.constraint_rule import (
    ConstraintRule,
    FeasibilityFirst,
    Penalty,
    _rule_binding,
    _rule_comparator,
    _value_key,
)
from saealib.comparator.constraint_rule import _IdentityKey as _IdentityKey
from saealib.comparator.dominator import (
    Dominator,
    Epsilon,
)
from saealib.comparator.dominator import (
    Pareto as _ParetoDominator,
)
from saealib.component._direction import (
    _Directed,
    _direction_key,
    _passed_to,
    _refuse_direction,
)
from saealib.component.base import Component
from saealib.component.parameters import updates
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ValidationError
from saealib.population import PopulationAttribute

if TYPE_CHECKING:
    from saealib.decomposition import Decomposition as Scalarization
    from saealib.population import Population
    from saealib.problem import Problem

__all__ = [
    "NSGA2",
    "NSGA3",
    "RNSGA2",
    "SPEA2",
    "Comparator",
    "Decomposition",
    "EpsilonDominance",
    "Hypervolume",
    "Pareto",
    "SingleObjective",
    "WeightedSum",
    "default_comparator",
]

_FRAMEWORK_DEFAULT_MARK = "_framework_default_comparator"


def _is_framework_default_comparator(component: Any) -> bool:
    """Return whether the framework chose the comparator component."""
    return getattr(component, _FRAMEWORK_DEFAULT_MARK, False) is True


def _mark_framework_default_comparator(component: Any) -> None:
    """Mark a comparator component as chosen by the framework."""
    setattr(component, _FRAMEWORK_DEFAULT_MARK, True)


def _extended_direction(
    direction: np.ndarray | None, columns: int
) -> np.ndarray | None:
    """Return ``direction`` with smaller-better entries for extra columns."""
    if direction is None:
        return None
    base = np.asarray(direction, dtype=float)
    if len(base) == columns:
        return base
    extra = np.full(columns - len(base), -1.0, dtype=float)
    return np.concatenate([base, extra])


def _same_array_view(value: Any, other: Any) -> bool:
    """Return whether two arrays are views of the same layout and storage."""
    if not isinstance(value, np.ndarray) or not isinstance(other, np.ndarray):
        return False
    if (
        value.shape != other.shape
        or value.strides != other.strides
        or value.dtype != other.dtype
    ):
        return False
    if value.size == 0:
        return value is other
    return value.__array_interface__["data"][0] == other.__array_interface__["data"][0]


def _compare_by_order(order: np.ndarray, idx_a: int, idx_b: int) -> int:
    """Compare two local row indices by their positions in ``order``."""
    positions = np.empty(len(order), dtype=np.intp)
    positions[order] = np.arange(len(order), dtype=np.intp)
    pos_a = positions[idx_a]
    pos_b = positions[idx_b]
    if pos_a < pos_b:
        return -1
    if pos_a > pos_b:
        return 1
    return 0


def _pair_dominance_signs(
    dominator: Dominator,
    a: np.ndarray,
    b: np.ndarray,
    direction: np.ndarray | None,
) -> np.ndarray | None:
    """Return ``-1``, ``1``, or ``0`` for each pair under dominance."""
    if type(dominator) is _ParetoDominator:
        quantize = None
    elif type(dominator) is Epsilon:
        quantize = dominator._quantize
    else:
        return None
    factor = None if direction is None else -np.asarray(direction, dtype=float)

    def dominates(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        lq = left if quantize is None else quantize(left)
        right_values = np.where(np.isnan(right), np.inf, right)
        rq = right_values if quantize is None else quantize(right_values)
        if factor is not None:
            lq, rq = lq * factor, rq * factor
        with np.errstate(invalid="ignore"):
            return (
                (~np.isnan(left).any(axis=1))
                & np.all(lq <= rq, axis=1)
                & np.any(lq < rq, axis=1)
            )

    forward = dominates(a, b)
    backward = dominates(b, a)
    signs = np.zeros(len(a), dtype=int)
    signs[forward] = -1
    signs[(~forward) & backward] = 1
    return signs


_UNDECIDED = 2


def _scalar_signs(first: np.ndarray, second: np.ndarray, eps: float) -> np.ndarray:
    """Return ``-1``, ``1``, or ``0`` for each pair of higher-is-better scores."""
    return np.where(first > second + eps, -1, np.where(first < second - eps, 1, 0))


def _method_owner(cls: type, name: str) -> type:
    """Return the class in ``cls``'s MRO that implements ``name``."""
    return next(base for base in cls.__mro__ if name in base.__dict__)


class _Tier:
    """One rule tier: its rows, lazy group, and order."""

    __slots__ = ("group", "order", "rows")

    def __init__(self, rows: np.ndarray) -> None:
        self.rows = rows
        self.group: Population | None = None
        self.order: np.ndarray | None = None


class _Ranking:
    """The one cached ranking object of a comparator on one population."""

    __slots__ = (
        "_entries",
        "_entry_by_key",
        "_population",
        "_single_tier",
        "_sorted",
        "_values_are_f",
        "tier",
        "values",
    )

    def __init__(
        self,
        population: Population,
        tier: np.ndarray,
        values: np.ndarray,
        values_are_f: bool,
    ) -> None:
        self._population = population
        self._values_are_f = values_are_f
        self.tier = tier
        self.values = values
        self._entries: list[_Tier] = []
        self._entry_by_key: dict[Any, _Tier] | None = None
        if len(tier):
            order = np.argsort(tier, kind="stable")
            sorted_tier = tier[order]
            boundaries = np.flatnonzero(sorted_tier[1:] != sorted_tier[:-1]) + 1
            starts = np.concatenate(([0], boundaries))
            ends = np.concatenate((boundaries, [len(sorted_tier)]))
            for start, end in zip(starts, ends):
                self._entries.append(_Tier(order[start:end]))
        self._single_tier = len(self._entries) == 1
        self._sorted: np.ndarray | None = None

    @staticmethod
    def _tier_key(value: Any) -> Any:
        return value.item() if isinstance(value, np.generic) else value

    def entry_for(self, tier_value: Any) -> _Tier:
        if self._single_tier:
            return self._entries[0]
        if self._entry_by_key is None:
            self._entry_by_key = {
                self._tier_key(self.tier[entry.rows[0]]): entry
                for entry in self._entries
            }
        return self._entry_by_key[self._tier_key(tier_value)]

    def group_for(self, entry: _Tier, comparator: Comparator) -> Population:
        if entry.group is None:
            if (
                len(entry.rows) == len(self.tier)
                and self._single_tier
                and self._values_are_f
            ):
                entry.group = self._population
            else:
                entry.group = comparator._make_group(
                    self._population,
                    entry.rows,
                    self.values[entry.rows],
                    self._values_are_f,
                )
        return entry.group

    def order_for(self, entry: _Tier, comparator: Comparator) -> np.ndarray:
        if entry.order is None:
            group = self.group_for(entry, comparator)
            entry.order = comparator._validated_group_order(
                group, comparator.order(group)
            )
        return entry.order

    def reset_derived(self) -> None:
        """Drop groups and orders after a persisted column was written."""
        for entry in self._entries:
            entry.group = None
            entry.order = None
        self._sorted = None

    def sort(self, comparator: Comparator) -> np.ndarray:
        if self._sorted is not None:
            return self._sorted
        if not self._entries:
            result = np.empty(0, dtype=np.intp)
        else:
            pieces: list[np.ndarray] = []
            for entry in self._entries:
                if len(entry.rows) == 1:
                    pieces.append(entry.rows)
                else:
                    pieces.append(entry.rows[self.order_for(entry, comparator)])
            result = (
                pieces[0].astype(np.intp, copy=False)
                if len(pieces) == 1
                else np.concatenate(pieces).astype(np.intp)
            )
        result.flags.writeable = False
        self._sorted = result
        return result

    def compare_rows(self, comparator: Comparator, idx_a: int, idx_b: int) -> int:
        n_rows = len(self._population)
        a = int(operator.index(idx_a))
        b = int(operator.index(idx_b))
        if a < 0:
            a += n_rows
        if b < 0:
            b += n_rows
        if not 0 <= a < n_rows:
            raise IndexError(
                f"row index {idx_a} out of range for population of {n_rows}"
            )
        if not 0 <= b < n_rows:
            raise IndexError(
                f"row index {idx_b} out of range for population of {n_rows}"
            )
        if a == b:
            return 0
        tier_a = self.tier[a]
        tier_b = self.tier[b]
        if tier_a != tier_b:
            return -1 if tier_a < tier_b else 1
        entry = self.entry_for(tier_a)
        if len(entry.rows) <= 1:
            return 0
        group = self.group_for(entry, comparator)
        if len(entry.rows) == n_rows:
            local_a = a
            local_b = b
        else:
            local_a = int(np.searchsorted(entry.rows, a))
            local_b = int(np.searchsorted(entry.rows, b))
        if type(comparator).compare is Comparator.compare:
            return _compare_by_order(
                self.order_for(entry, comparator), local_a, local_b
            )
        return int(comparator.compare(group, local_a, local_b))


class Comparator(_Directed, Component, ABC):
    """Base class for comparators.

    A comparator applies its ``constraint_rule`` to the whole population once
    per ranking, then orders each tier with :meth:`order`.  Rows of one tier
    are compared pairwise by :meth:`compare`.

    Attributes
    ----------
    weights : np.ndarray
        Importance of each objective, for a comparator that weighs them.
        shape = (n_obj, )
    eps_obj : float
        Epsilon for objective value equality comparison.
    direction : np.ndarray or None
        Per-objective direction (+1 = maximize, -1 = minimize), read-only: the
        ``direction`` passed to the current call, else the direction of the
        problem being solved. None, outside a run, minimizes every objective.
    constraint_rule : ConstraintRule
        Rule that maps rows to a tier and comparison values.
    accepts_extra_values : bool
        Whether :meth:`order` and :meth:`compare` accept value columns after the
        first ``n_obj`` columns returned by the constraint rule.  Defaults to
        ``False``; set it to ``True`` on a custom comparator that uses them.
    aligns_population_to_reference_points : bool
        Whether the default population size follows this comparator's
        reference-point layout.
    """

    aligns_population_to_reference_points: bool = False
    accepts_extra_values: bool = False
    _always_apply_parameter_writes: bool = True
    _volatile_key_attributes: frozenset[str] = frozenset()

    def set_params(self, /, **changes: Any) -> None:
        """Apply declared parameter changes and remember the names written."""
        super().set_params(**changes)
        recorded = self.__dict__.get("_written_parameters", ())
        added = tuple(name for name in changes if name not in recorded)
        if added:
            self.__dict__["_written_parameters"] = (*recorded, *added)

    @updates("eps_obj")
    def _retune(self, eps_obj: float) -> None:
        """Write the objective tolerance onto this comparator."""
        self.eps_obj = float(eps_obj)

    @abstractmethod
    @_refuse_direction(2)
    def __init__(
        self,
        weights: np.ndarray | None,
        eps_obj: float,
        *,
        constraint_rule: ConstraintRule | None = None,
    ):
        self.weights: Any = weights
        self.eps_obj = eps_obj
        self.constraint_rule = (
            FeasibilityFirst() if constraint_rule is None else constraint_rule
        )

    def _criterion_key(self) -> tuple:
        """Return a hashable key of everything affecting this comparator's order."""
        excluded = {
            "_written_parameters",
            "_last_direction",
            *self._volatile_key_attributes,
        }
        attributes = []
        for name, value in sorted(self.__dict__.items()):
            if name.startswith("__") or name in excluded:
                continue
            attributes.append((name, _value_key(value)))
        return (type(self), tuple(attributes))

    def _cache_identity(self) -> tuple:
        """Return the key identifying cached rankings of this comparator."""
        return self._criterion_key()

    def _ranking_key(self) -> tuple:
        return (
            "comparator_sort",
            self._cache_identity(),
            _direction_key(self.direction),
        )

    def _direction_columns(
        self, method: str, arguments: Mapping[str, Any]
    ) -> int | None:
        del method
        f = np.asarray(arguments["population"].get_array("f"))
        return f.shape[1] if f.ndim == 2 else None

    def _evaluate_rule(
        self, population: Population, problem: Any = None
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Apply the constraint rule and validate its result."""
        rule = self.constraint_rule
        if "f" in population.schema:
            f_arr = np.asarray(population.get_array("f"), dtype=float)
        else:
            f_arr = None
        n_obj = (
            int(f_arr.shape[1])
            if f_arr is not None and f_arr.ndim == 2
            else (len(self.direction) if self.direction is not None else 0)
        )
        direction = self.direction
        needs_binding = not (
            type(rule) is FeasibilityFirst
            or (type(rule) is Penalty and direction is not None)
        )
        binding = (
            _rule_binding(
                rule,
                None if direction is None else np.asarray(direction, dtype=float),
                n_obj,
                problem,
            )
            if needs_binding
            else contextlib.nullcontext()
        )
        active = (
            contextlib.nullcontext()
            if type(rule) is FeasibilityFirst
            else _rule_comparator(self)
        )
        with active, binding:
            result = rule.apply(population)
        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise ValidationError(
                f"{_component_name(rule)}.apply() must return a (tier, values) pair"
            )
        raw_tier, raw_values = result
        values_are_f = f_arr is not None and _same_array_view(raw_values, f_arr)
        n_rows = len(population)
        tier = np.asarray(raw_tier)
        if tier.ndim != 1 or len(tier) != n_rows:
            raise ValidationError(
                f"{_component_name(rule)}.apply() returned tier of shape "
                f"{tier.shape}; expected ({n_rows},)"
            )
        if tier.dtype.kind not in "biuf":
            raise ValidationError(
                f"{_component_name(rule)}.apply() returned a non-numeric tier "
                f"of dtype {tier.dtype}"
            )
        if np.isnan(tier).any():
            raise ValidationError(
                f"{_component_name(rule)}.apply() returned a NaN tier"
            )
        try:
            values = np.asarray(raw_values, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValidationError(
                f"{_component_name(rule)}.apply() returned non-numeric values"
            ) from error
        if values.ndim != 2 or values.shape[0] != n_rows:
            raise ValidationError(
                f"{_component_name(rule)}.apply() returned values of shape "
                f"{values.shape}; expected ({n_rows}, n_cols)"
            )
        if values.shape[1] < n_obj:
            raise ValidationError(
                f"{_component_name(rule)}.apply() returned {values.shape[1]} value "
                f"column(s); expected at least {n_obj}"
            )
        if not self.accepts_extra_values and values.shape[1] != n_obj:
            raise ValidationError(
                f"{_component_name(self)} cannot rank the extra value column(s) "
                f"returned by {_component_name(rule)}.apply(): got "
                f"{values.shape[1]} columns for {n_obj} objective(s); set "
                f"{_component_name(self)}.accepts_extra_values = True if its "
                "order() and compare() use them"
            )
        nan_mask = np.isnan(values)
        if nan_mask.any():
            allowed = np.zeros_like(nan_mask)
            if f_arr is not None and f_arr.ndim == 2:
                shared = min(values.shape[1], f_arr.shape[1])
                allowed[:, :shared] = np.isnan(f_arr[:, :shared])
            if np.any(nan_mask & ~allowed):
                raise ValidationError(
                    f"{_component_name(rule)}.apply() returned NaN in values"
                )
        return tier, values, values_are_f

    def _tiers(
        self, population: Population, problem: Any
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return the rule's result with the rows without a value in a last tier.

        The rule sees only the rows that have a value, so the others change
        neither their order nor the random numbers it draws.
        """
        f = population.get_array("f") if "f" in population.schema else None
        # The minimum is NaN when any entry is.
        if f is None or not f.size or not np.isnan(np.min(f)):
            return self._evaluate_rule(population, problem)
        rows = np.flatnonzero(~np.isnan(f).any(axis=1))
        if not len(rows):
            return self._evaluate_rule(population, problem)
        known_tier, known, _ = self._evaluate_rule(population.extract(rows), problem)
        if np.isinf(known_tier).any():
            known_tier = np.unique(known_tier, return_inverse=True)[1]
        tier = np.full(len(population), np.inf)
        tier[rows] = known_tier
        values = np.full((len(population), known.shape[1]), np.nan)
        values[rows] = known
        return tier, values, False

    def _ranking(self, population: Population, problem: Any = None) -> _Ranking:
        """Return the one cached ranking object for ``population``."""
        key = self._ranking_key()
        try:
            cached = population.get_cache(key)
        except AttributeError:
            cached = None
        if isinstance(cached, _Ranking):
            return cached
        tier, values, values_are_f = self._tiers(population, problem)
        ranking = _Ranking(population, tier, values, values_are_f)
        with contextlib.suppress(AttributeError):
            population.set_cache(key, ranking)
        return ranking

    def _rule_result(
        self, population: Population, problem: Any = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the cached rule tier and values for ``population``."""
        ranking = self._ranking(population, problem)
        return ranking.tier, ranking.values

    def _group_value(self, group: Population, name: str, compute: Any) -> Any:
        """Compute and cache one value on the group population."""
        key = (
            "comparator_group_value",
            self._cache_identity(),
            _direction_key(self.direction),
            name,
        )
        try:
            cached = group.get_cache(key)
        except AttributeError:
            cached = None
        if cached is not None:
            return cached
        value = compute()
        with contextlib.suppress(AttributeError):
            group.set_cache(key, value)
        return value

    def _make_group(
        self,
        population: Population,
        rows: np.ndarray,
        values: np.ndarray,
        values_are_f: bool,
    ) -> Population:
        """Return a population of ``rows`` whose f column holds ``values``."""
        from saealib.population import Population

        f_arr = population.get_array("f")
        rows_arr = np.asarray(rows, dtype=np.intp)
        if values.shape[1] == f_arr.shape[1]:
            if len(rows_arr) == len(population) and values_are_f:
                return population
            group = population.extract(rows_arr)
            if not values_are_f:
                group.update_rows(
                    np.arange(len(rows_arr), dtype=np.intp),
                    {"f": np.asarray(values, dtype=f_arr.dtype)},
                )
            return group
        attrs: list[PopulationAttribute] = []
        for attr in population.schema.values():
            if attr.name == "f":
                attrs.append(
                    PopulationAttribute(
                        "f", attr.dtype, (values.shape[1],), default=attr.default
                    )
                )
            else:
                attrs.append(attr)
        group = Population(
            attrs, len(rows_arr), space=getattr(population, "space", None)
        )
        data: dict[str, np.ndarray] = {}
        for attr in attrs:
            if attr.name == "f":
                data[attr.name] = np.asarray(values, dtype=attr.dtype)
            else:
                data[attr.name] = np.array(
                    population.get_array(attr.name)[rows_arr], copy=True
                )
        group._extend_internal(data, preserve_ids=True)
        return group

    def _pairwise_setup(
        self, population: Population, pairs: Any
    ) -> tuple[_Ranking, np.ndarray, np.ndarray, np.ndarray]:
        """Apply the rule once and split pairs into different and equal tiers."""
        ranking = self._ranking(population)
        array = np.asarray(pairs, dtype=np.intp).reshape(-1, 2)
        outcomes = np.empty(len(array), dtype=int)
        same = np.zeros(len(array), dtype=bool)
        if len(array):
            tier_a, tier_b = ranking.tier[array[:, 0]], ranking.tier[array[:, 1]]
            same = tier_a == tier_b
            outcomes[~same] = np.where(tier_a[~same] < tier_b[~same], -1, 1)
        return ranking, array, same, outcomes

    def _pairwise_same_tier_loop(
        self,
        population: Population,
        ranking: _Ranking,
        array: np.ndarray,
        same: np.ndarray,
        outcomes: np.ndarray,
    ) -> np.ndarray:
        """Compare same-tier pairs as two-row groups."""
        for index in np.flatnonzero(same):
            rows = np.array(array[index], dtype=np.intp)
            values = np.asarray(ranking.values[rows], dtype=float)
            group = self._make_group(population, rows, values, ranking._values_are_f)
            pair_values = np.asarray(group.get_array("f"), dtype=float)
            pair_ranking = _Ranking(
                group, np.zeros(len(rows), dtype=np.intp), pair_values, True
            )
            with contextlib.suppress(AttributeError):
                group.set_cache(self._ranking_key(), pair_ranking)
            self.prepare_population(group)
            outcomes[index] = int(self.compare_population(group, 0, 1))
        return outcomes

    def _fast_pair_signs(
        self, first: np.ndarray, second: np.ndarray
    ) -> np.ndarray | None:
        """Return the comparison sign of row pairs, each ranked on its own.

        ``first`` and ``second`` hold finite values, one pair per row.
        ``_UNDECIDED`` marks a pair that must be ranked as a group, and ``None``
        means that no pair can be decided here.
        """
        del first, second
        return None

    def _has_fast_pair_signs(self) -> bool:
        """Return whether no subclass changed the ranking the shortcut mirrors."""
        owner = _method_owner(type(self), "_fast_pair_signs")
        return all(
            issubclass(owner, _method_owner(type(self), name))
            for name in ("order", "compare", "compare_population", "prepare_population")
        )

    def _pairwise_labels(self, population: Population, pairs: Any) -> np.ndarray:
        """Return the comparison sign of every row pair."""
        ranking, array, same, outcomes = self._pairwise_setup(population, pairs)
        rows = np.flatnonzero(same)
        if len(rows) and self._has_fast_pair_signs():
            values = np.asarray(ranking.values, dtype=float)
            if np.isfinite(values).all():
                signs = self._fast_pair_signs(
                    values[array[rows, 0]], values[array[rows, 1]]
                )
                if signs is not None:
                    outcomes[rows] = signs
                    same[rows[signs != _UNDECIDED]] = False
        return self._pairwise_same_tier_loop(population, ranking, array, same, outcomes)

    def _validated_group_order(self, group: Population, order: Any) -> np.ndarray:
        """Validate and normalize an ``order`` result for ``group``."""
        try:
            result = np.asarray(order)
        except Exception as error:
            raise ValidationError(
                f"{_component_name(self)}.order() must return row indices"
            ) from error
        rows = len(group)
        if (
            result.ndim != 1
            or result.dtype.kind not in "iu"
            or len(result) != rows
            or not np.array_equal(np.sort(result), np.arange(rows))
        ):
            raise ValidationError(
                f"{_component_name(self)}.order() must return a permutation of "
                f"the {rows} group rows as a one-dimensional integer array"
            )
        return result.astype(np.intp, copy=False)

    def sort_population(
        self, population: Population, *, direction: np.ndarray | None = None
    ) -> np.ndarray:
        """Apply the constraint rule, then order each tier.

        Parameters
        ----------
        population : Population
            The population to sort.
        direction : np.ndarray or None, optional
            Per-objective direction (+1 = maximize, -1 = minimize) for this
            call. ``None`` uses the direction of the problem being solved, and
            minimizes outside a run.

        Returns
        -------
        np.ndarray
            Sorted population row indices, best first.
        """
        return self._ranking(population).sort(self)

    def compare_population(
        self,
        population: Population,
        idx_a: int,
        idx_b: int,
        *,
        direction: np.ndarray | None = None,
    ) -> int:
        """Compare rows a and b using the cached ranking of the population.

        Parameters
        ----------
        population : Population
            The population to compare.
        idx_a : int
            Index of the first individual.
        idx_b : int
            Index of the second individual.
        direction : np.ndarray or None, optional
            Per-objective direction (+1 = maximize, -1 = minimize) for this
            call. ``None`` uses the direction of the problem being solved, and
            minimizes outside a run.

        Returns
        -------
        int
            -1 if a is better, 1 if b is better, 0 if equal.
        """
        return self._ranking(population).compare_rows(self, idx_a, idx_b)

    @abstractmethod
    def order(self, group: Population) -> np.ndarray:
        """Return the rows of ``group`` (one tier) from best to worst."""
        raise NotImplementedError

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare rows a and b of one tier by their positions in ``order``.

        Parameters
        ----------
        group : Population
            One-tier group whose rows are compared.
        idx_a : int
            Index of the first row.
        idx_b : int
            Index of the second row.

        Returns
        -------
        int
            -1 if a is better, 1 if b is better, 0 if equal.
        """
        order = self._validated_group_order(group, self.order(group))
        return _compare_by_order(order, idx_a, idx_b)

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return population attributes this comparator needs to persist.

        Parameters
        ----------
        problem : Problem
            The optimization problem.

        Returns
        -------
        list[PopulationAttribute]
            Empty by default.
        """
        return []

    def prepare_population(self, population: Population) -> None:
        """Freshly recompute and materialize population-relative ranking state.

        Parameters
        ----------
        population : Population
            The population to prepare ranking state for.
        """
        return None

    def rank_population(
        self, population: Population, *, direction: np.ndarray | None = None
    ) -> np.ndarray:
        """Prepare population-relative ranking state, then sort.

        Parameters
        ----------
        population : Population
            The population to rank.
        direction : np.ndarray or None, optional
            Per-objective direction (+1 = maximize, -1 = minimize) for this
            call. ``None`` uses the direction of the problem being solved, and
            minimizes outside a run.

        Returns
        -------
        np.ndarray
            Sorted population indices.
        """
        self.prepare_population(population)
        return self.sort_population(population)

    def _rank_objective_values(self, values: np.ndarray) -> np.ndarray:
        """Rank rows of ``values`` under this comparator, ignoring constraints."""
        from saealib.population import Population

        array = np.asarray(values, dtype=float)
        if array.ndim != 2:
            raise ValidationError(
                f"{_component_name(self)} rank_objectives expects a 2-D array"
            )
        n = len(array)
        attrs = [
            PopulationAttribute("f", np.float64, (array.shape[1],), default=np.nan),
            PopulationAttribute("cv", np.float64, (), default=0.0),
        ]
        group = Population(attrs, max(n, 1))
        if n:
            group._extend_internal(
                {"f": array, "cv": np.zeros(n, dtype=float)}, preserve_ids=True
            )
        try:
            order = self._validated_group_order(group, self.order(group))
        except KeyError as error:
            missing = error.args[0] if error.args else "unknown"
            raise ValidationError(
                f"{_component_name(self)}.order() requested column {missing!r}; "
                "rank_objectives() provides only the columns 'f' and 'cv'"
            ) from error
        ranks = np.empty(n, dtype=np.intp)
        ranks[order] = np.arange(n, dtype=np.intp)
        return ranks


register_role(
    Comparator,
    Role(
        name="comparator",
        methods=(
            RoleMethod(
                name="rank_population",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec(
                        "direction",
                        kind=ParameterKind.KEYWORD_ONLY,
                        default=None,
                    ),
                ),
                returns="the row indices in ranked order",
            ),
            RoleMethod(
                name="prepare_population",
                parameters=(ParameterSpec("population"),),
                returns="nothing; the arguments hold the materialized state",
            ),
            RoleMethod(
                name="sort_population",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec(
                        "direction",
                        kind=ParameterKind.KEYWORD_ONLY,
                        default=None,
                    ),
                ),
                returns="the row indices in ranked order",
            ),
            RoleMethod(
                name="compare_population",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("idx_a"),
                    ParameterSpec("idx_b"),
                    ParameterSpec(
                        "direction",
                        kind=ParameterKind.KEYWORD_ONLY,
                        default=None,
                    ),
                ),
                returns="the sign of the comparison",
            ),
            RoleMethod(
                name="order",
                parameters=(ParameterSpec("group"),),
                returns="the row indices in ranked order",
            ),
            RoleMethod(
                name="compare",
                parameters=(
                    ParameterSpec("group"),
                    ParameterSpec("idx_a"),
                    ParameterSpec("idx_b"),
                ),
                returns="the sign of the comparison",
            ),
            RoleMethod(
                name="get_required_attrs",
                parameters=(ParameterSpec("problem"),),
                returns="the columns the ranking declares",
            ),
        ),
    ),
)


class SingleObjective(Comparator):
    """Comparator for single-objective optimization.

    Parameters
    ----------
    eps_obj : float
        Epsilon for objective-value equality comparison.
    constraint_rule : ConstraintRule or None
        Rule mapping rows to tiers and values.  ``None`` creates
        :class:`FeasibilityFirst`.
    """

    @_refuse_direction(0)
    def __init__(
        self,
        *,
        eps_obj: float = 1e-6,
        constraint_rule: ConstraintRule | None = None,
    ):
        super().__init__(np.empty(0), eps_obj, constraint_rule=constraint_rule)

    def _direction_value(self) -> float:
        direction = self.direction
        return -1.0 if direction is None else float(np.asarray(direction).flat[0])

    def _single_f(self, group: Population) -> np.ndarray:
        f = group.get_array("f")
        if type(f) is not np.ndarray or f.dtype != np.float64:
            f = np.asarray(f, dtype=float)
        if f.ndim != 2 or f.shape[1] != 1:
            columns = f.shape[1] if f.ndim == 2 else 0
            raise ValidationError(
                f"comparator.SingleObjective cannot rank {columns} value columns; "
                "use a multi-objective comparator for extra columns"
            )
        return f

    def order(self, group: Population) -> np.ndarray:
        """Order rows by their single objective value in the problem direction.

        Parameters
        ----------
        group : Population
            One-tier group whose ``f`` column holds one value per row.

        Returns
        -------
        np.ndarray
            Row indices ordered from best to worst.
        """
        f = self._single_f(group)
        scores = f[:, 0] * self._direction_value()
        return np.argsort(-scores, kind="stable").astype(np.intp)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare two rows by their single objective value.

        Parameters
        ----------
        group : Population
            One-tier group whose ``f`` column holds one value per row.
        idx_a : int
            Index of the first row.
        idx_b : int
            Index of the second row.

        Returns
        -------
        int
            ``-1`` if a is better, ``1`` if b is better, and ``0`` if equal
            within ``eps_obj``.
        """
        f = self._single_f(group)
        d = self._direction_value()
        sa = float(f[idx_a, 0] * d)
        sb = float(f[idx_b, 0] * d)
        if sa > sb + self.eps_obj:
            return -1
        if sa < sb - self.eps_obj:
            return 1
        return 0

    def _fast_pair_signs(
        self, first: np.ndarray, second: np.ndarray
    ) -> np.ndarray | None:
        d = self._direction_value()
        return _scalar_signs(first[:, 0] * d, second[:, 0] * d, self.eps_obj)


class WeightedSum(Comparator):
    """Comparator for multi-objective optimization via weighted scalarization.

    The score of a row is the sum over the objectives of direction x weight x
    value, and a higher score is better.

    Also supports single-objective problems (n_obj == 1).

    Parameters
    ----------
    weights : np.ndarray or None
        Importance of each objective, shape: (n_obj,). Values are finite and not
        negative; an objective with weight 0 is ignored, and at least one weight
        is positive. ``None`` weighs all objectives equally.
    eps_obj : float
        Scores that differ by at most this are equal in a pairwise comparison.
    constraint_rule : ConstraintRule or None
        Rule mapping rows to tiers and values. ``None`` creates
        :class:`FeasibilityFirst`.
    """

    @_refuse_direction()
    def __init__(
        self,
        weights: np.ndarray | None = None,
        *,
        eps_obj: float = 1e-6,
        constraint_rule: ConstraintRule | None = None,
    ):
        super().__init__(
            _validate_weights(self, weights), eps_obj, constraint_rule=constraint_rule
        )

    def _weighted_sum(self, values: np.ndarray) -> np.ndarray:
        """Return one score per row of ``values``."""
        weights = _validate_weights(self, self.weights)
        direction = self.direction
        expected = weights if direction is None else direction
        if values.ndim != 2 or (
            expected is not None and values.shape[1] != len(expected)
        ):
            raise ValidationError(
                f"{_component_name(self)} expects "
                f"{'some' if expected is None else len(expected)} value "
                f"column(s), got {values.shape[1] if values.ndim == 2 else 0}"
            )
        if direction is None:
            direction = np.full(values.shape[1], -1.0)
        if weights is None:
            return values @ direction
        if len(weights) != values.shape[1]:
            raise ValidationError(
                f"{_component_name(self)}.weights has {len(weights)} entries, but "
                f"there are {values.shape[1]} objectives"
            )
        if weights.all():
            return values @ (direction * weights)
        used = weights > 0
        return values[:, used] @ (direction[used] * weights[used])

    def _scalar(self, group: Population) -> np.ndarray:
        return self._weighted_sum(np.asarray(group.get_array("f"), dtype=float))

    def order(self, group: Population) -> np.ndarray:
        """Order rows by descending weighted sum."""
        return np.argsort(-self._scalar(group), kind="stable").astype(np.intp)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare two rows by their weighted sum."""
        scalar = self._scalar(group)
        sa = float(scalar[idx_a])
        sb = float(scalar[idx_b])
        if sa > sb + self.eps_obj:
            return -1
        if sa < sb - self.eps_obj:
            return 1
        return 0

    def _fast_pair_signs(
        self, first: np.ndarray, second: np.ndarray
    ) -> np.ndarray | None:
        return _scalar_signs(
            self._weighted_sum(first), self._weighted_sum(second), self.eps_obj
        )


class Pareto(Comparator):
    """Comparator for multi-objective optimization via non-dominated sorting only.

    Implements rank-only Pareto ordering:

    - sort_population: Pareto front rank order (no crowding distance tiebreaking).
      Rows in a higher rule tier are always ranked after lower tiers,
      ordered by tier.
    - compare_population: Pareto dominance (-1 = a dominates b, 1 = b
      dominates a, 0 = non-dominated). Infeasibility is handled with the
      standard constraint-domination rule.

    NaN objective values are treated as non-dominating and placed last within
    the feasible block (consistent with non_dominated_sort).

    This class is a concrete base for Pareto-based comparators. NSGA2
    inherits from it and overrides sort_population to add crowding-distance-based
    secondary ordering within each front.

    Parameters
    ----------
    constraint_rule : ConstraintRule or None
        Rule mapping rows to tiers and values. ``None`` creates
        :class:`FeasibilityFirst`.
    """

    accepts_extra_values = True

    @_refuse_direction(0)
    def __init__(
        self,
        *,
        eps_obj: float = 1e-6,
        sorter: NonDominatedSorter = non_dominated_sort,
        dominator: Dominator | None = None,
        constraint_rule: ConstraintRule | None = None,
    ):
        super().__init__(np.empty(0), eps_obj, constraint_rule=constraint_rule)
        self._sorter = sorter
        self._dominator: Dominator = (
            dominator if dominator is not None else _ParetoDominator()
        )

    @property
    def sorter(self) -> NonDominatedSorter:
        """The non-dominated sorting callable used by this comparator."""
        return self._sorter

    @property
    def dominator(self) -> Dominator:
        """The dominance predicate used by this comparator."""
        return self._dominator

    def _order_f(self, f: np.ndarray) -> np.ndarray:
        direction = _extended_direction(self.direction, f.shape[1])
        ranks, _ = self._sorter(f, direction=direction, dominator=self._dominator)
        return np.argsort(ranks, kind="stable").astype(np.intp)

    def order(self, group: Population) -> np.ndarray:
        """Order rows by non-dominated front rank."""
        f = np.asarray(group.get_array("f"), dtype=float)
        return self._order_f(f)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare two rows by Pareto dominance."""
        f = np.asarray(group.get_array("f"), dtype=float)
        direction = _extended_direction(self.direction, f.shape[1])
        if self._dominator.dominates(f[idx_a], f[idx_b], direction):
            return -1
        if self._dominator.dominates(f[idx_b], f[idx_a], direction):
            return 1
        return 0

    def _fast_pair_signs(
        self, first: np.ndarray, second: np.ndarray
    ) -> np.ndarray | None:
        return _pair_dominance_signs(
            self._dominator,
            first,
            second,
            _extended_direction(self.direction, first.shape[1]),
        )


class NSGA2(Pareto):
    """Comparator for multi-objective optimization via NSGA-II style ranking.

    Extends Pareto with crowding-distance-based secondary ordering:

    - sort_population: non-dominated sorting + crowding distance
    - compare_population: overrides Pareto with Deb et al. (2002)'s
      crowded-comparison operator (prec_n): lower rank wins, ties broken by
      higher crowding distance -- see :meth:`compare_population`

    Rows in a higher rule tier are always ranked after lower tiers,
    ordered by tier.

    The sort result is cached in the Population cache and automatically
    invalidated when the population is modified.

    Parameters
    ----------
    constraint_rule : ConstraintRule or None
        Rule mapping rows to tiers and values. ``None`` creates
        :class:`FeasibilityFirst`.
    """

    @_refuse_direction(0)
    def __init__(
        self,
        *,
        eps_obj: float = 1e-6,
        sorter: NonDominatedSorter = non_dominated_sort,
        dominator: Dominator | None = None,
        constraint_rule: ConstraintRule | None = None,
    ):
        super().__init__(
            eps_obj=eps_obj,
            sorter=sorter,
            dominator=dominator,
            constraint_rule=constraint_rule,
        )

    def _rank_and_distance(self, group: Population) -> tuple[np.ndarray, np.ndarray]:
        def compute() -> tuple[np.ndarray, np.ndarray]:
            f = np.asarray(group.get_array("f"), dtype=float)
            direction = _extended_direction(self.direction, f.shape[1])
            ranks, fronts = self._sorter(
                f, direction=direction, dominator=self._dominator
            )
            return ranks, crowding_distance_all_fronts(f, fronts)

        return self._group_value(group, "nsga2_rank_cd", compute)

    def order(self, group: Population) -> np.ndarray:
        """Order rows by Pareto rank then crowding distance."""
        ranks, cd = self._rank_and_distance(group)
        return np.lexsort((-cd, ranks)).astype(np.intp)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare by Pareto rank, then higher crowding distance.

        Implements the partial order defined by Deb et al. (2002) (Section
        III-B.2, "Crowded-Comparison Operator", operator prec_n): prefer
        the lower (better) nondomination rank; if ranks are equal, prefer
        the individual with the larger crowding distance.

        Parameters
        ----------
        group : Population
            One-tier group being compared.
        idx_a : int
            Index of the first row.
        idx_b : int
            Index of the second row.

        Returns
        -------
        int
            -1 if a is preferred, 1 if b is preferred, 0 if tied.

        References
        ----------
        :cite:`deb2002nsga2`: Deb, K., Pratap, A., Agarwal, S., &
        Meyarivan, T. (2002). A fast and elitist multiobjective genetic
        algorithm: NSGA-II. *IEEE Transactions on Evolutionary
        Computation*, 6(2), 182-197.
        """
        ranks, cd = self._rank_and_distance(group)
        rank_a, rank_b = ranks[idx_a], ranks[idx_b]
        if rank_a < rank_b:
            return -1
        if rank_a > rank_b:
            return 1
        cd_a, cd_b = cd[idx_a], cd[idx_b]
        if cd_a > cd_b:
            return -1
        if cd_a < cd_b:
            return 1
        return 0

    def _fast_pair_signs(
        self, first: np.ndarray, second: np.ndarray
    ) -> np.ndarray | None:
        from saealib.comparator._nds import non_dominated_sort

        if self._sorter is not non_dominated_sort:
            return None
        return super()._fast_pair_signs(first, second)


class SPEA2(Comparator):
    """Comparator implementing SPEA2 fitness-based ranking (Zitzler et al., 2001).

    SPEA2 fitness ``F(i) = R(i) + D(i)`` is computed over the **entire feasible
    set** and used as the ranking criterion — lower is better.  The fitness
    depends on the group it is computed for, so :meth:`compare` uses the group
    passed to it.

    Ordering rules:

    - **Feasible block**: the non-dominated subset (``F(i) < 1``) is ordered
      by the iterative nearest-neighbour truncation procedure -- see
      :func:`spea2_truncation_order` --
      instead of a one-shot sort, so that boundary/extreme solutions are
      preferentially retained under truncation.  The dominated subset
      (``F(i) >= 1``) follows, sorted by ascending SPEA2 fitness (lower =
      better), matching the paper's "fill with the best dominated
      individuals" branch.  See :func:`spea2_fitness` for the ``k = √N``
      density reduction note.
    - **Infeasible block**: always placed after feasible individuals, ordered by
      ascending constraint violation (Deb 2000 feasibility rule).

    .. note::
        ``compare(group, idx_a, idx_b)`` computes fitness over the one-tier
        ``group`` passed to it, so it is defined for every group.  Pairwise
        training data compares same-tier rows as a two-row group; PSO compares
        new rows followed by personal bests as one group and uses
        ``compare_population()``.

    Parameters
    ----------
    eps_obj : float
        Epsilon for objective-value equality (stored for interface compatibility).
    dominator : Dominator or None
        Dominance predicate.  ``None`` defaults to
        :class:`~saealib.comparator.dominator.Pareto`.

    References
    ----------
    :cite:`zitzler2001spea2`: Zitzler, E., Laumanns, M., & Thiele, L. (2001).
    SPEA2: Improving the Strength Pareto Evolutionary Algorithm. TIK-Report
    103, ETH Zurich.

    :cite:`deb2000feasibility`: Deb, K. (2000). An efficient constraint
    handling method for genetic algorithms. Computer Methods in Applied
    Mechanics and Engineering, 186(2-4), 311-338.
    """

    accepts_extra_values = True

    @_refuse_direction(0)
    def __init__(
        self,
        *,
        eps_obj: float = 1e-6,
        dominator: Dominator | None = None,
        constraint_rule: ConstraintRule | None = None,
    ):
        super().__init__(np.empty(0), eps_obj, constraint_rule=constraint_rule)
        self._dominator: Dominator = (
            dominator if dominator is not None else _ParetoDominator()
        )

    @property
    def dominator(self) -> Dominator:
        """The dominance predicate used by this comparator."""
        return self._dominator

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Declare storage for the fitness and the direction it was computed in."""
        return [
            PopulationAttribute("spea2_fitness", np.float64, (), default=np.nan),
            PopulationAttribute(
                "spea2_direction", np.float64, (problem.n_obj,), default=np.nan
            ),
        ]

    def _compute_fitness_f(self, f_arr: np.ndarray) -> np.ndarray:
        direction = _extended_direction(self.direction, f_arr.shape[1])
        return spea2_fitness(f_arr, direction=direction, dominator=self._dominator)

    def _compute_fitness(self, population: Population) -> np.ndarray:
        """Compute SPEA2 fitness for the current population."""
        f_arr = np.asarray(population.get_array("f"), dtype=float)
        return self._compute_fitness_f(f_arr)

    def prepare_population(self, population: Population) -> None:
        """Compute fitness from each tier's values and write the columns.

        A call that was passed a direction leaves rows with the fitness of
        another direction as they are.

        Parameters
        ----------
        population : Population
            The population whose ranking state is prepared.
        """
        recorded = self._recorded_direction(population)
        counting = self._fitness_direction(recorded.shape[1])
        if _passed_to(self) is not None and np.any(
            (recorded != counting) & ~np.isnan(recorded)
        ):
            return
        ranking = self._ranking(population)
        fitness_all = np.full(len(population), np.inf, dtype=float)
        for entry in ranking._entries:
            rows = entry.rows
            fitness_all[rows] = self._compute_fitness_f(
                np.asarray(ranking.values[rows], dtype=float)
            )
        if "spea2_fitness" in population.schema:
            population.update_array("spea2_fitness", fitness_all)
            if "spea2_direction" in population.schema:
                population.update_array(
                    "spea2_direction", np.tile(counting, (len(population), 1))
                )
            ranking.reset_derived()
            population.set_cache(self._ranking_key(), ranking)

    def _fitness_direction(self, columns: int) -> np.ndarray:
        """Return the direction that counts now, one entry per column."""
        direction = _extended_direction(self.direction, columns)
        return np.full(columns, -1.0) if direction is None else direction

    def _recorded_direction(self, population: Population) -> np.ndarray:
        """Return the direction the stored fitness of each row was computed in."""
        if "spea2_direction" not in population.schema:
            return np.full(
                (len(population), population.get_array("f").shape[1]), np.nan
            )
        return np.asarray(population.get_array("spea2_direction"), dtype=float)

    def _has_other_fitness(self, population: Population) -> bool:
        """Return whether a row lacks fitness of the direction that counts now."""
        recorded = self._recorded_direction(population)
        return bool(np.any(recorded != self._fitness_direction(recorded.shape[1])))

    def _make_group(
        self,
        population: Population,
        rows: np.ndarray,
        values: np.ndarray,
        values_are_f: bool,
    ) -> Population:
        group = super()._make_group(population, rows, values, values_are_f)
        if (
            group is not population
            and "spea2_fitness" in group.schema
            and self._has_other_fitness(population)
        ):
            # One tier must not use stored fitness while another computes its own.
            group.update_array("spea2_fitness", np.full(len(group), np.nan))
        return group

    def _assigned_fitness(self, population: Population) -> np.ndarray | None:
        if "spea2_fitness" not in population.schema or self._has_other_fitness(
            population
        ):
            return None
        values = population.get_array("spea2_fitness")
        if np.isnan(values).any():
            return None
        return values

    def _fitness(self, group: Population) -> np.ndarray:
        def compute() -> np.ndarray:
            assigned = self._assigned_fitness(group)
            if assigned is not None:
                return assigned
            f_arr = np.asarray(group.get_array("f"), dtype=float)
            return self._compute_fitness_f(f_arr)

        return self._group_value(group, "spea2_fitness", compute)

    def order(self, group: Population) -> np.ndarray:
        """Order a tier by SPEA2 truncation and fitness.

        Parameters
        ----------
        group : Population
            One-tier group whose ``f`` column holds the rule's values.

        Returns
        -------
        np.ndarray
            Row indices ordered from best to worst.
        """
        f_arr = np.asarray(group.get_array("f"), dtype=float)
        fitness_all = self._fitness(group)
        nondominated = np.where(fitness_all < 1.0)[0]
        dominated = np.where(fitness_all >= 1.0)[0]
        truncation = np.empty(0, dtype=np.intp)
        if len(nondominated):
            truncation = nondominated[spea2_truncation_order(f_arr[nondominated])]
        dominated_order = dominated[np.argsort(fitness_all[dominated], kind="stable")]
        return np.concatenate([truncation, dominated_order]).astype(np.intp)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare two rows by SPEA2 fitness, lower being better.

        Parameters
        ----------
        group : Population
            One-tier group being compared.
        idx_a : int
            Index of the first row.
        idx_b : int
            Index of the second row.

        Returns
        -------
        int
            -1 if a has lower fitness, 1 if b does, 0 if equal.
        """
        fitness = self._fitness(group)
        fa = fitness[idx_a]
        fb = fitness[idx_b]
        if fa < fb:
            return -1
        if fa > fb:
            return 1
        return 0

    def _fast_pair_signs(
        self, first: np.ndarray, second: np.ndarray
    ) -> np.ndarray | None:
        return _pair_dominance_signs(
            self._dominator,
            first,
            second,
            _extended_direction(self.direction, first.shape[1]),
        )


def _hv_default_reference_point(
    f: np.ndarray, direction: np.ndarray | None
) -> np.ndarray:
    """Beume et al. (2007) default hypervolume reference point.

    the boundary-solution handling described in the cited work: the reference point is
    the vector of the currently worst objective values increased by 1.0,
    recomputed every generation. For a maximized objective, "worst"
    (the direction to move *away* from) is the minimum observed value, and
    the offset is subtracted instead of added.

    Parameters
    ----------
    f : np.ndarray
        Objective matrix to derive the worst values from. shape: (n, n_obj).
    direction : np.ndarray or None
        Per-objective optimization direction: ``+1`` maximize, ``-1``
        minimize. ``None`` defaults to minimization for all objectives.

    Returns
    -------
    np.ndarray
        Reference point in the original objective space. shape: (n_obj,).
    """
    n_obj = f.shape[1]
    dir_arr = direction if direction is not None else np.full(n_obj, -1.0)
    worst = np.where(dir_arr == 1, f.min(axis=0), f.max(axis=0))
    offset = np.where(dir_arr == 1, -1.0, 1.0)
    return worst + offset


class Hypervolume(Pareto):
    """Comparator using front rank and exclusive HV contribution (SMS-EMOA style).

    Ordering rules:

    - **Feasibility first** (Deb 2000): rows in a higher rule tier are placed
      after lower tiers, ordered by tier.
    - **Primary key**: non-dominated front rank (ascending, lower = better).
    - **Secondary key** (within a front): exclusive hypervolume contribution
      (descending, higher = better).

    .. note::
        **Generalization from SMS-EMOA.** The original SMS-EMOA
        (Beume et al., 2007) computes HV contributions only on the *last*
        (worst) front to determine the single removal candidate at each
        generation.  By default this comparator applies HV-contribution
        ordering *within every front* to produce a full ranking over the
        entire population, a deliberate generalization that enables use in
        standard survivor-selection and tournament-selection contexts.  Set
        ``last_front_only=True`` for the paper's scope instead: contributions
        are then computed on the last front alone and better fronts are
        ordered by rank only.

    .. warning::
        Computing hypervolume is exponential in the number of objectives, and
        :func:`~saealib.indicators.hypervolume_contributions` performs
        O(N) hypervolume evaluations per front (leave-one-out).  For large
        populations or many objectives this becomes expensive.

    .. note::
        ``compare(group, idx_a, idx_b)`` computes contributions over the
        one-tier ``group`` passed to it, so it is defined for every group.
        Pairwise training data compares same-tier rows as a two-row group; PSO
        compares new rows followed by personal bests as one group and uses
        ``compare_population()``.

    .. note::
        **Deferred gap.** Beume et al. (2007) explicitly special-cases
        two-objective problems: the reference point is skipped entirely and
        the two extremal (best-per-objective) solutions are unconditionally
        kept.  This comparator always computes a reference point and HV
        contributions for every point, including the two-objective case; the
        paper's special case is not implemented here.

    Parameters
    ----------
    eps_obj : float
        Epsilon for objective-value equality (stored for interface
        compatibility).
    reference_point : np.ndarray or None
        Reference point in the *original* objective space, shape
        ``(n_obj,)``.  If ``None`` (default), it is recomputed fresh on
        every call as the front's worst objective values plus ``1.0``
        (Beume et al. 2007, boundary-solution handling) -- see
        :func:`_hv_default_reference_point`.
    margin : float
        Unused by the default (``reference_point=None``) computation, which
        now follows the paper's fixed ``+1.0`` offset instead of a
        fractional one.  Retained only so existing constructor calls do not
        break; kept as a stored, inert attribute (see :attr:`margin`).
        Pass an explicit ``reference_point`` if a margin-scaled reference
        point is needed.
    last_front_only : bool
        Restrict HV-contribution ordering to the last (worst) front, as in
        Beume et al. (2007).  Individuals in better fronts then share one
        contribution value and keep their relative order.  Defaults to
        ``False``, which ranks within every front.  Setting it also removes
        the per-front hypervolume cost for all but the last front.
    sorter : NonDominatedSorter
        Non-dominated sorting callable.
    dominator : Dominator or None
        Dominance predicate.  ``None`` defaults to
        :class:`~saealib.comparator.dominator.Pareto`.

    References
    ----------
    :cite:`beume2007smsemoa`: Beume, N., Naujoks, B., & Emmerich, M. (2007).
    SMS-EMOA: Multiobjective selection based on dominated hypervolume.
    *European Journal of Operational Research*, 181(3), 1653-1669.

    :cite:`deb2000feasibility`: Deb, K. (2000). An efficient constraint
    handling method for genetic algorithms. *Computer Methods in Applied
    Mechanics and Engineering*, 186(2-4), 311-338.
    """

    accepts_extra_values = False

    @_refuse_direction(0)
    def __init__(
        self,
        *,
        eps_obj: float = 1e-6,
        reference_point: np.ndarray | None = None,
        margin: float = 0.1,
        last_front_only: bool = False,
        sorter: NonDominatedSorter = non_dominated_sort,
        dominator: Dominator | None = None,
        constraint_rule: ConstraintRule | None = None,
    ):
        super().__init__(
            eps_obj=eps_obj,
            sorter=sorter,
            dominator=dominator,
            constraint_rule=constraint_rule,
        )
        self._reference_point = (
            None
            if reference_point is None
            else np.asarray(reference_point, dtype=float)
        )
        self._margin = float(margin)
        self._last_front_only = bool(last_front_only)

    @property
    def reference_point(self) -> np.ndarray | None:
        """Reference point used for hypervolume computation, or None for auto."""
        return self._reference_point

    @property
    def last_front_only(self) -> bool:
        """Whether HV contributions are restricted to the last front."""
        return self._last_front_only

    @property
    def margin(self) -> float:
        """Unused by the default reference-point computation."""
        return self._margin

    def _keys(self, group: Population) -> tuple[np.ndarray, np.ndarray]:
        """Return front ranks and exclusive hypervolume contributions.

        Parameters
        ----------
        group : Population
            One-tier group whose ``f`` column holds the rule's values.

        Returns
        -------
        tuple of np.ndarray
            Front ranks and per-row hypervolume contributions.
        """

        def compute() -> tuple[np.ndarray, np.ndarray]:
            from saealib.indicators import hypervolume_contributions

            f_arr = np.asarray(group.get_array("f"), dtype=float)
            n = len(f_arr)
            direction = _extended_direction(self.direction, f_arr.shape[1])
            ranks, fronts = self._sorter(
                f_arr, direction=direction, dominator=self._dominator
            )
            contrib_all = np.full(n, -np.inf, dtype=float)
            if self._last_front_only:
                contrib_all[:] = 0.0
                fronts_used = fronts[-1:]
            else:
                fronts_used = fronts
            for front in fronts_used:
                local = np.asarray(front, dtype=int)
                front_f = f_arr[local]
                ref_point = (
                    self._reference_point
                    if self._reference_point is not None
                    else _hv_default_reference_point(front_f, direction)
                )
                contrib_all[local] = hypervolume_contributions(
                    front_f, reference_point=ref_point, direction=direction
                )
            return ranks, contrib_all

        return self._group_value(group, "hv_keys", compute)

    def order(self, group: Population) -> np.ndarray:
        """Order rows by front rank then descending hypervolume contribution.

        Parameters
        ----------
        group : Population
            One-tier group whose ``f`` column holds the rule's values.

        Returns
        -------
        np.ndarray
            Row indices ordered from best to worst.
        """
        ranks, contrib = self._keys(group)
        return np.lexsort((-contrib, ranks)).astype(np.intp)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare by front rank, then higher exclusive HV contribution.

        Parameters
        ----------
        group : Population
            One-tier group being compared.
        idx_a : int
            Index of the first row.
        idx_b : int
            Index of the second row.

        Returns
        -------
        int
            -1 if a is preferred, 1 if b is preferred, 0 if tied.
        """
        ranks, contrib = self._keys(group)
        ra, rb = ranks[idx_a], ranks[idx_b]
        if ra < rb:
            return -1
        if ra > rb:
            return 1
        ca, cb = contrib[idx_a], contrib[idx_b]
        if ca > cb:
            return -1
        if ca < cb:
            return 1
        return 0

    def _fast_pair_signs(
        self, first: np.ndarray, second: np.ndarray
    ) -> np.ndarray | None:
        from saealib.comparator._nds import non_dominated_sort

        if self._sorter is not non_dominated_sort:
            return None
        signs = super()._fast_pair_signs(first, second)
        if signs is None:
            return None
        ties = np.flatnonzero(signs == 0)
        if not len(ties):
            return signs
        signs[ties] = _UNDECIDED
        if first.shape[1] != 2:
            return signs
        direction = _extended_direction(self.direction, 2)
        factor = (
            np.ones(2) if direction is None else -np.asarray(direction, dtype=float)
        )
        a, b = first[ties] * factor, second[ties] * factor
        if self._reference_point is None:
            reference = np.maximum(a, b) + 1.0
        else:
            reference = np.broadcast_to(
                np.asarray(self._reference_point, dtype=float) * factor, a.shape
            )
        low = np.where((a[:, 0] <= b[:, 0])[:, None], a, b)
        high = np.where((a[:, 0] <= b[:, 0])[:, None], b, a)
        gain_low = (high[:, 0] - low[:, 0]) * (reference[:, 1] - low[:, 1])
        gain_high = (reference[:, 0] - high[:, 0]) * (low[:, 1] - high[:, 1])
        diff = np.where(a[:, 0] <= b[:, 0], 1.0, -1.0) * (gain_low - gain_high)
        inside = (np.maximum(a, b) <= reference).all(axis=1)
        clear = inside & (np.abs(diff) > 1e-12 * (gain_low + gain_high + 1.0))
        signs[ties[clear]] = np.where(diff[clear] > 0, -1, 1)
        return signs


class EpsilonDominance(Pareto):
    """Comparator using ε-box dominance instead of standard Pareto dominance.

    Wraps :class:`Epsilon` and injects it into the
    :class:`Pareto` dominance seam via the ``dominator=`` argument.
    Front ranking, infeasibility handling, and constraint-domination logic are
    all inherited unchanged from :class:`Pareto`.

    The ε-dominance relation is defined in:

        Laumanns, M., Thiele, L., Deb, K., & Zitzler, E. (2002).
        Combining convergence and diversity in evolutionary multiobjective
        optimization. *Evolutionary Computation*, 10(3), 263-282.

    Each objective axis is divided into ε-boxes of width ``eps``.  Two
    solutions that fall in the **same** ε-box are mutually non-dominating;
    a solution whose box index is strictly better in *every* objective
    dominates the other.  As ``eps → 0`` the relation recovers ordinary
    Pareto dominance.

    .. note::
        ε-box **representative selection** (the archive rule that keeps one
        solution per box — cf. Deb, Mohan & Mishra (2005), ε-MOEA) is **not**
        handled here.  That is an archive-truncation responsibility and will
        be added separately.

    Parameters
    ----------
    eps : float or np.ndarray
        Box size(s).  A scalar broadcasts to all objectives; an array of
        shape ``(n_obj,)`` sets per-objective widths.  All values must be
        strictly positive (> 0).
    mode : {"additive", "multiplicative"}
        Quantization mode passed to :class:`Epsilon`.
        ``"additive"`` (default): box index = ``floor(f_i / eps_i)``.
        ``"multiplicative"``: box index = ``floor(log f_i / log(1 + eps_i))``;
        requires strictly positive objective values.
    eps_obj : float
        See :class:`Pareto`.
    sorter : NonDominatedSorter
        See :class:`Pareto`.
    """

    accepts_extra_values = False

    @_refuse_direction(2)
    def __init__(
        self,
        eps: float | np.ndarray,
        mode: str = "additive",
        *,
        eps_obj: float = 1e-6,
        sorter: NonDominatedSorter = non_dominated_sort,
        constraint_rule: ConstraintRule | None = None,
    ):
        super().__init__(
            eps_obj=eps_obj,
            sorter=sorter,
            dominator=Epsilon(eps, mode),
            constraint_rule=constraint_rule,
        )

    @property
    def eps(self) -> float | np.ndarray:
        """Box size(s) used by the underlying Epsilon."""
        return self._dominator.eps  # ty: ignore[missing-attribute]

    @property
    def mode(self) -> str:
        """Quantization mode of the underlying Epsilon."""
        return self._dominator.mode  # ty: ignore[missing-attribute]


def _normalize_objectives(
    f: np.ndarray,
    direction: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize objectives using NSGA-III ideal point + hyperplane intercepts.

    Deb & Jain (2014).

    Parameters
    ----------
    f : np.ndarray
        Shape ``(n, n_obj)``.
    direction : np.ndarray or None
        ``+1`` maximize, ``-1`` minimize. ``None`` means all-minimize.
        Maximize objectives are internally converted to minimize-space
        (negated) before computing the ideal point and intercepts.

    Returns
    -------
    f_norm : np.ndarray
        Shape ``(n, n_obj)``. Normalized objectives.
    ideal : np.ndarray
        Shape ``(n_obj,)``. Ideal point used for translation.
    intercepts : np.ndarray
        Shape ``(n_obj,)``. Hyperplane intercepts used for scaling.
    """
    f = f * (-direction) if direction is not None else f
    ideal = f.min(axis=0)
    f_trans = f - ideal
    n_obj = f_trans.shape[1]
    eps_asf = 1e-6
    extreme = np.empty((n_obj, n_obj))
    for j in range(n_obj):
        w = np.full(n_obj, eps_asf)
        w[j] = 1.0
        asf = np.max(f_trans / w, axis=1)
        extreme[j] = f_trans[np.argmin(asf)]
    try:
        plane = np.linalg.solve(extreme, np.ones(n_obj))
        if np.any(plane <= 0):
            raise np.linalg.LinAlgError
        intercepts = 1.0 / plane
    except np.linalg.LinAlgError:
        intercepts = f_trans.max(axis=0).astype(float)
        intercepts[intercepts <= 0] = 1.0
    f_norm = f_trans / intercepts
    return f_norm, ideal, intercepts


def _associate_to_reference_points(
    f_norm: np.ndarray,
    reference_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Associate each individual with the closest reference line.

    Deb & Jain (2014). Uses perpendicular distance from
    ``f_norm[i]`` to the ray from the origin through ``reference_points[r]``.

    Parameters
    ----------
    f_norm : np.ndarray
        Shape ``(n, n_obj)``.
    reference_points : np.ndarray
        Shape ``(n_ref, n_obj)``.

    Returns
    -------
    assoc_idx : np.ndarray
        Shape ``(n,)`` int. Index of the nearest reference point for each individual.
    dist : np.ndarray
        Shape ``(n,)`` float. Perpendicular distance to that reference line.
    """
    ref_norms_sq = np.sum(reference_points**2, axis=1)
    ref_norms_sq = np.maximum(ref_norms_sq, 1e-30)
    scalars = f_norm @ reference_points.T / ref_norms_sq
    proj = scalars[:, :, None] * reference_points[None, :, :]
    diff = f_norm[:, None, :] - proj
    d_perp = np.linalg.norm(diff, axis=2)
    assoc_idx = np.argmin(d_perp, axis=1)
    dist = d_perp[np.arange(len(f_norm)), assoc_idx]
    return assoc_idx, dist


def _niche_count_select(
    front_local: np.ndarray,
    assoc: np.ndarray,
    dist: np.ndarray,
    niche_count: np.ndarray,
    n_needed: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Order individuals in a front using NSGA-III niche-preservation.

    Deb & Jain (2014). Selects ``n_needed`` individuals from
    ``front_local`` in preference order, updating ``niche_count`` in-place.

    Parameters
    ----------
    front_local : np.ndarray
        Local indices (into feasible sub-array) of individuals in this front.
    assoc : np.ndarray
        Shape ``(n_feasible,)``. Reference-point association for each feasible
        individual.
    dist : np.ndarray
        Shape ``(n_feasible,)``. Perpendicular distance to associated reference line.
    niche_count : np.ndarray
        Shape ``(n_ref,)``. Accumulated niche counts; updated in-place.
    n_needed : int
        Number of individuals to select (≤ len(front_local)).
    rng : np.random.Generator
        Random number generator for tie-breaking.

    Returns
    -------
    np.ndarray
        Shape ``(n_needed,)``. Selected indices from ``front_local`` in priority order.
    """
    pool = list(front_local)
    selected = []
    for _ in range(n_needed):
        pool_refs = {int(assoc[i]) for i in pool}
        min_nc = min(niche_count[r] for r in pool_refs)
        min_refs = [r for r in pool_refs if niche_count[r] == min_nc]
        chosen_ref = int(rng.choice(min_refs))
        candidates = [i for i in pool if assoc[i] == chosen_ref]
        if niche_count[chosen_ref] == 0:
            i_star = candidates[int(np.argmin(dist[candidates]))]
        else:
            i_star = int(rng.choice(candidates))
        selected.append(i_star)
        pool.remove(i_star)
        niche_count[chosen_ref] += 1
    return np.array(selected, dtype=int)


class NSGA3(Pareto):
    """Comparator for many-objective optimization via NSGA-III style ranking.

    Extends Pareto with reference-point-based niche preservation:

    - sort_population: non-dominated sorting + normalization + niche preservation
    - compare_population: inherited from Pareto (Pareto dominance)

    The NSGA-III selection mechanism (Deb & Jain 2014):

    1. Non-dominated sorting (same fronts as NSGA-II).
    2. Normalize objectives over ``S_t`` (the fronts accumulated so far, not
       the full combined population ``R_t``): translate by the ideal point of
       ``S_t`` then scale by hyperplane intercepts computed from extreme
       points (ASF minimizers) of ``S_t``.
    3. Associate each individual with the nearest reference line (perpendicular
       distance from the individual to the ray from origin through each
       reference point).
    4. Order each front using niche-count-based preference: reference points
       with fewer associated individuals from earlier fronts are preferred;
       ties broken randomly.

    The total ordering returned by sort_population processes all fronts in order,
    accumulating niche counts across fronts so that earlier fronts' niche counts
    propagate to later ones—matching the selection pressure NSGA-III would apply
    when truncating to a target population size. Because sort_population ranks
    every front (not only the one boundary front ``F_l`` selected in the
    paper), each front is in turn treated as if it were that boundary front:
    normalization (step 2) is recomputed over ``S_t`` = the union of fronts
    processed up to and including the current one.

    Parameters
    ----------
    reference_points : np.ndarray
        Shape ``(n_ref, n_obj)``. Reference points on the unit simplex.
        Typically generated by
        :func:`~saealib.indicators.uniform_weight_vectors`.
    eps_obj : float
        Objective tolerance (passed to base class).
    sorter : NonDominatedSorter
        Non-dominated sorting callable.
    dominator : Dominator or None
        Dominance predicate.
    seed : int or None
        Seed for the random number generator used in niche tie-breaking.

    References
    ----------
    :cite:`deb2014nsga3`: Deb, K., & Jain, H. (2014). An Evolutionary
    Many-Objective Optimization Algorithm Using Reference-Point-Based
    Nondominated Sorting Approach, Part I. IEEE Transactions on Evolutionary
    Computation, 18(4), 577-601.
    """

    aligns_population_to_reference_points = True
    accepts_extra_values = False
    _volatile_key_attributes = frozenset({"_rng"})

    @_refuse_direction(1)
    def __init__(
        self,
        reference_points: np.ndarray,
        *,
        eps_obj: float = 1e-6,
        sorter: NonDominatedSorter = non_dominated_sort,
        dominator: Dominator | None = None,
        seed: int | None = None,
        constraint_rule: ConstraintRule | None = None,
    ) -> None:
        super().__init__(
            eps_obj=eps_obj,
            sorter=sorter,
            dominator=dominator,
            constraint_rule=constraint_rule,
        )
        self._reference_points = np.asarray(reference_points, dtype=float)
        self.seed = seed
        if seed is None:
            self._rng = None
        else:
            from saealib.execution._random_streams import _standalone_generator

            self._rng = _standalone_generator(seed)
        self._cache_token = object()

    @property
    def reference_points(self) -> np.ndarray:
        """Reference points used for niche preservation."""
        return self._reference_points

    def _tie_rng(self) -> np.random.Generator:
        from saealib.component._bindings import _binding_of

        if _binding_of(self) is not None:
            return self.rng
        if self._rng is None:
            from saealib.execution._random_streams import _standalone_generator

            self._rng = _standalone_generator()
        return self._rng

    def _cache_identity(self) -> tuple:
        from saealib.component._bindings import _binding_of

        if _binding_of(self) is not None:
            return (*self._criterion_key(), self.rng)
        return self._criterion_key()

    _fast_pair_signs = Pareto._fast_pair_signs

    def order(self, group: Population) -> np.ndarray:
        """Order a tier by Pareto fronts and NSGA-III niche preservation."""
        f = np.asarray(group.get_array("f"), dtype=float)
        n = len(f)
        if n == 0:
            return np.empty(0, dtype=np.intp)
        _ranks, fronts = self._sorter(
            f, direction=self.direction, dominator=self._dominator
        )
        assoc_full = np.full(n, -1, dtype=int)
        dist_full = np.full(n, np.inf)
        niche_count = np.zeros(len(self._reference_points), dtype=int)
        s_t_local: list[int] = []
        sorted_rows: list[int] = []
        for front_list in fronts:
            front_local = np.array(front_list, dtype=int)
            s_t_local.extend(front_local.tolist())
            s_idx = np.array(s_t_local, dtype=int)
            f_norm, _, _ = _normalize_objectives(f[s_idx], self.direction)
            assoc_s, dist_s = _associate_to_reference_points(
                f_norm, self._reference_points
            )
            assoc_full[s_idx] = assoc_s
            dist_full[s_idx] = dist_s
            ordered = _niche_count_select(
                front_local,
                assoc_full,
                dist_full,
                niche_count,
                len(front_local),
                self._tie_rng(),
            )
            sorted_rows.extend(ordered.tolist())
        return np.asarray(sorted_rows, dtype=np.intp)


class RNSGA2(Pareto):
    """Comparator for multi-objective optimization via R-NSGA-II style ranking.

    Extends Pareto with reference-point-based secondary ordering:

    - sort_population: non-dominated sorting + reference-point proximity ordering
    - compare_population: overrides Pareto with rank + reference-point
      distance: lower rank wins, ties broken by smaller distance to the
      nearest reference point -- see :meth:`compare_population`

    The R-NSGA-II selection mechanism (Deb & Sundar 2006):

    1. Non-dominated sorting (same fronts as NSGA-II).
    2. Normalize objectives by range (min-max per objective).
    3. Step 1: for each reference point, compute the normalized Euclidean
       distance of every individual in the front to that point and rank them
       ascending (closest = rank 1).
    4. Step 2: each individual's crowding-distance-equivalent is the minimum
       of its per-reference-point ranks from Step 1 (smaller = preferred).
    5. Step 3 (ε-clearing): solutions within ``epsilon`` of a higher-ranked
       solution sharing the same nearest reference point are moved to the
       back of their reference-point group.

    Parameters
    ----------
    reference_points : np.ndarray
        Shape ``(n_ref, n_obj)``. User-supplied reference points (aspiration
        points) in the objective space. Unlike NSGA-III, these need not lie on
        the unit simplex.
    epsilon : float
        ε-clearing radius in normalized objective space. Solutions within
        ``epsilon`` of a better-ranked solution sharing the same reference
        point are deprioritized.
    eps_obj : float
        Objective tolerance (passed to base class).
    sorter : NonDominatedSorter
        Non-dominated sorting callable.
    dominator : Dominator or None
        Dominance predicate.

    References
    ----------
    :cite:`deb2006rnsga2`: Deb, K., & Sundar, J. (2006). Reference Point
    Based Multi-Objective Optimization Using Evolutionary Algorithms.
    Proceedings of GECCO 2006, 635-642.
    """

    accepts_extra_values = False

    @_refuse_direction(2)
    def __init__(
        self,
        reference_points: np.ndarray,
        epsilon: float = 0.001,
        *,
        eps_obj: float = 1e-6,
        sorter: NonDominatedSorter = non_dominated_sort,
        dominator: Dominator | None = None,
        constraint_rule: ConstraintRule | None = None,
    ) -> None:
        super().__init__(
            eps_obj=eps_obj,
            sorter=sorter,
            dominator=dominator,
            constraint_rule=constraint_rule,
        )
        self._reference_points = np.asarray(reference_points, dtype=float)
        self._epsilon = float(epsilon)

    @property
    def reference_points(self) -> np.ndarray:
        """Reference points used for preference-based ordering."""
        return self._reference_points

    @property
    def epsilon(self) -> float:
        """ε-clearing radius in normalized objective space."""
        return self._epsilon

    def _keys(self, group: Population) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        def compute() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            f = np.asarray(group.get_array("f"), dtype=float)
            k = len(f)
            ranks, fronts = self._sorter(
                f, direction=self.direction, dominator=self._dominator
            )
            rank_full = np.asarray(ranks, dtype=float)
            dist_min_full = np.full(k, np.inf)
            if k:
                f_min = f.min(axis=0)
                f_max = f.max(axis=0)
                f_norm = (f - f_min) / np.maximum(f_max - f_min, 1e-12)
                diff = f_norm[:, None, :] - self._reference_points[None, :, :]
                dist_matrix = np.linalg.norm(diff, axis=2)
                assoc_idx = np.argmin(dist_matrix, axis=1)
                dist_min = dist_matrix[np.arange(k), assoc_idx]
                dist_min_full = dist_min
                sorted_rows: list[int] = []
                for front_list in fronts:
                    front_local = np.array(front_list, dtype=int)
                    ordered = self._order_front(
                        front_local, dist_matrix, assoc_idx, dist_min
                    )
                    sorted_rows.extend(ordered.tolist())
                order = np.asarray(sorted_rows, dtype=np.intp)
            else:
                order = np.empty(0, dtype=np.intp)
            return rank_full, dist_min_full, order

        return self._group_value(group, "rnsga2_rank_dist", compute)

    def _order_front(
        self,
        front_local: np.ndarray,
        dist_matrix: np.ndarray,
        assoc_idx: np.ndarray,
        dist_min: np.ndarray,
    ) -> np.ndarray:
        front_dist = dist_matrix[front_local]
        ranks_per_ref = (
            np.argsort(
                np.argsort(front_dist, axis=0, kind="stable"), axis=0, kind="stable"
            )
            + 1
        )
        min_rank = ranks_per_ref.min(axis=1)
        base_order = np.lexsort((dist_min[front_local], min_rank))
        ordered = front_local[base_order]
        selected: list[int] = []
        cleared: list[int] = []
        best_dist: dict[int, float] = {}
        for idx in ordered:
            ref = int(assoc_idx[idx])
            d_val = float(dist_min[idx])
            if ref in best_dist and abs(d_val - best_dist[ref]) < self._epsilon:
                cleared.append(idx)
            else:
                selected.append(idx)
                if ref not in best_dist:
                    best_dist[ref] = d_val
        return np.array(selected + cleared, dtype=int)

    def order(self, group: Population) -> np.ndarray:
        """Order rows by Pareto fronts and reference-point proximity."""
        return self._keys(group)[2]

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare by rank, then distance to the nearest reference point."""
        rank_full, dist_min_full, _ = self._keys(group)
        rank_a, rank_b = rank_full[idx_a], rank_full[idx_b]
        if rank_a < rank_b:
            return -1
        if rank_a > rank_b:
            return 1
        dist_a, dist_b = dist_min_full[idx_a], dist_min_full[idx_b]
        if dist_a < dist_b:
            return -1
        if dist_a > dist_b:
            return 1
        return 0

    def _fast_pair_signs(
        self, first: np.ndarray, second: np.ndarray
    ) -> np.ndarray | None:
        from saealib.comparator._nds import non_dominated_sort

        if self._sorter is not non_dominated_sort:
            return None
        signs = super()._fast_pair_signs(first, second)
        if signs is None:
            return None
        ties = np.flatnonzero(signs == 0)
        a, b = first[ties], second[ties]
        low = np.minimum(a, b)
        width = np.maximum(np.maximum(a, b) - low, 1e-12)
        refs = self._reference_points
        near_a, near_b = (
            np.linalg.norm(((rows - low) / width)[:, None, :] - refs, axis=2).min(
                axis=1
            )
            for rows in (a, b)
        )
        signs[ties] = np.where(near_a < near_b, -1, np.where(near_a > near_b, 1, 0))
        return signs


@_refuse_direction(1)
def default_comparator(
    n_obj: int,
    *,
    eps_obj: float = 1e-6,
    constraint_rule: ConstraintRule | None = None,
) -> Comparator:
    """Return the comparator selected for a problem with this objective count.

    Parameters
    ----------
    n_obj : int
        Number of objectives of the problem.
    eps_obj : float, optional
        Objective-value tolerance of the returned comparator.

    Returns
    -------
    Comparator
        ``SingleObjective`` when ``n_obj == 1``, otherwise
        ``NSGA2``.
    """
    if n_obj == 1:
        return SingleObjective(
            eps_obj=eps_obj,
            constraint_rule=constraint_rule,
        )
    return NSGA2(
        eps_obj=eps_obj,
        constraint_rule=constraint_rule,
    )


class Decomposition(Comparator):
    """
    Comparator that ranks solutions by a scalarization (decomposition) score.

    Feasibility is handled by the comparator's constraint rule.  Within a
    tier, the individual with the lower aggregate score returned by
    ``decomposition.aggregate`` is ranked first; scores within ``eps_obj``
    are considered equal for pairwise comparison.

    **Direction handling**: ``weights`` contains non-negative magnitudes only.
    Objectives are transformed as ``f_min = f * (-direction)`` before calling
    ``decomposition.aggregate``.

    **Ideal-point tracking**: when ``ideal_point=None``, the per-objective
    minimum of the group being ranked is used.

    Parameters
    ----------
    decomposition : saealib.decomposition.Decomposition
        Scalarization function (e.g. :class:`~saealib.decomposition.Tchebycheff`).
    weights : np.ndarray
        Importance of each objective, shape ``(n_obj,)``. Values are finite and
        not negative, and at least one is positive.
    ideal_point : np.ndarray or None
        Reference minimum per objective, shape ``(n_obj,)``.  ``None`` (the
        default) computes it from the rows being ranked.
    eps_obj : float
        Score tolerance: differences smaller than this are treated as equal.
    constraint_rule : ConstraintRule or None
        Rule mapping rows to tiers and values.

    References
    ----------
    :cite:`zhang2007moead`: Zhang, Q., & Li, H. (2007). MOEA/D: A
    multiobjective evolutionary algorithm based on decomposition. *IEEE
    Transactions on Evolutionary Computation*, 11(6), 712-731.
    """

    @_refuse_direction(3)
    def __init__(
        self,
        decomposition: Scalarization,
        weights: np.ndarray,
        ideal_point: np.ndarray | None = None,
        *,
        eps_obj: float = 1e-6,
        constraint_rule: ConstraintRule | None = None,
    ) -> None:
        super().__init__(
            _validate_weights(self, weights), eps_obj, constraint_rule=constraint_rule
        )
        self._decomposition = decomposition
        self._ideal_point: np.ndarray | None = (
            None if ideal_point is None else np.asarray(ideal_point, dtype=float)
        )

    @property
    def decomposition(self) -> Scalarization:
        """The scalarization function used by this comparator."""
        return self._decomposition

    @property
    def ideal_point(self) -> np.ndarray | None:
        """Fixed ideal point, or None for dynamic computation."""
        return self._ideal_point

    def _to_min_frame(self, f: np.ndarray) -> np.ndarray:
        if self.direction is None:
            return f
        return f * (-self.direction)

    def _scores(self, group: Population) -> np.ndarray:
        """Return per-row aggregate scores for one tier."""

        def compute() -> np.ndarray:
            weights = _validate_weights(self, self.weights)
            if weights is None:
                raise ValidationError("comparator.Decomposition requires weights")
            f_arr = np.asarray(group.get_array("f"), dtype=float)
            if f_arr.ndim != 2 or f_arr.shape[1] != len(weights):
                raise ValueError(
                    f"comparator.Decomposition expects {len(weights)} value "
                    f"column(s), got {f_arr.shape[1] if f_arr.ndim == 2 else 0}"
                )
            f_min = self._to_min_frame(f_arr)
            z = (
                self._ideal_point
                if self._ideal_point is not None
                else f_min.min(axis=0)
            )
            return self._decomposition.aggregate(f_min, weights, z)

        return self._group_value(group, "decomp_scores", compute)

    def order(self, group: Population) -> np.ndarray:
        """Order rows by ascending aggregate score."""
        scores = self._scores(group)
        return np.argsort(scores, kind="stable").astype(np.intp)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare two rows by aggregate score within ``eps_obj``."""
        scores = self._scores(group)
        sa = float(scores[idx_a])
        sb = float(scores[idx_b])
        if sa < sb - self.eps_obj:
            return -1
        if sa > sb + self.eps_obj:
            return 1
        return 0


_publish_public_module(
    "saealib.comparator",
    [
        Comparator,
        Decomposition,
        EpsilonDominance,
        Hypervolume,
        NSGA2,
        NSGA3,
        Pareto,
        RNSGA2,
        SPEA2,
        SingleObjective,
        WeightedSum,
    ],
)
