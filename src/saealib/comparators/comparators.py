"""Comparators rank and compare rows of an optimization population."""

from __future__ import annotations

import contextlib
import operator
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib.comparators.dominance import (
    Dominator,
    EpsilonDominator,
    ParetoDominator,
)
from saealib.comparators.nds import (
    NonDominatedSorter,
    crowding_distance,  # noqa: F401
    crowding_distance_all_fronts,
    dda_non_dominated_sort,  # noqa: F401
    non_dominated_sort,
    spea2_fitness,
    spea2_truncation_order,
)
from saealib.comparators.rules import (
    ConstraintRule,
    FeasibilityFirst,
    Penalty,
    _key_part,
    _rule_binding,
    _rule_comparator,
    _value_key,
)
from saealib.comparators.rules import (
    _IdentityKey as _IdentityKey,
)
from saealib.component.base import Component
from saealib.component.parameters import updates
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ValidationError
from saealib.population import PopulationAttribute

if TYPE_CHECKING:
    from saealib.population import Population
    from saealib.problem import Problem

__all__ = [
    "Comparator",
    "EpsilonDominanceComparator",
    "HypervolumeComparator",
    "NSGA2Comparator",
    "NSGA3Comparator",
    "ParetoComparator",
    "RNSGA2Comparator",
    "SPEA2Comparator",
    "SingleObjectiveComparator",
    "WeightedSumComparator",
    "default_comparator",
]

_FRAMEWORK_DEFAULT_MARK = "_framework_default_comparator"


def _is_framework_default_comparator(component: Any) -> bool:
    """Return whether the framework chose the comparator component."""
    return getattr(component, _FRAMEWORK_DEFAULT_MARK, False) is True


def _mark_framework_default_comparator(component: Any) -> None:
    """Mark a comparator component as chosen by the framework."""
    setattr(component, _FRAMEWORK_DEFAULT_MARK, True)


def _direction_key(direction: np.ndarray | None) -> tuple[float, ...] | None:
    if direction is None:
        return None
    return tuple(np.asarray(direction, dtype=float).ravel().tolist())


def _array_key(arr: np.ndarray | None) -> bytes | None:
    return None if arr is None else np.ascontiguousarray(arr).tobytes()


def _weights_key(weights: Any) -> Any:
    if weights is None:
        return None
    try:
        return _array_key(np.asarray(weights, dtype=float))
    except (TypeError, ValueError):
        return _key_part(weights)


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


def _pair_dominates(
    dominator: Dominator,
    a: np.ndarray,
    b: np.ndarray,
    direction: np.ndarray | None,
) -> np.ndarray | None:
    """Return whether each row of ``a`` dominates the matching row of ``b``."""
    if type(dominator) is ParetoDominator:
        aq = a
        bq = np.where(np.isnan(b), np.inf, b)
    elif type(dominator) is EpsilonDominator:
        aq = dominator._quantize(a)
        bq = dominator._quantize(np.where(np.isnan(b), np.inf, b))
    else:
        return None
    a_nan = np.isnan(a).any(axis=1)
    if direction is not None:
        factor = -np.asarray(direction, dtype=float)
        at = aq * factor
        bt = bq * factor
    else:
        at = aq
        bt = bq
    with np.errstate(invalid="ignore"):
        return (~a_nan) & np.all(at <= bt, axis=1) & np.any(at < bt, axis=1)


def _pair_dominance_signs(
    dominator: Dominator,
    a: np.ndarray,
    b: np.ndarray,
    direction: np.ndarray | None,
) -> np.ndarray | None:
    """Return ``-1``, ``1``, or ``0`` for each pair under dominance."""
    forward = _pair_dominates(dominator, a, b, direction)
    if forward is None:
        return None
    backward = _pair_dominates(dominator, b, a, direction)
    if backward is None:
        return None
    signs = np.zeros(len(a), dtype=int)
    signs[forward] = -1
    signs[(~forward) & backward] = 1
    return signs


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


class Comparator(Component, ABC):
    """Base class for comparators.

    A comparator applies its ``constraint_rule`` to the whole population once
    per ranking, then orders each tier with :meth:`order`.  Rows of one tier
    are compared pairwise by :meth:`compare`.

    Attributes
    ----------
    weights : np.ndarray
        Weights or direction values for objectives. shape = (n_obj, )
    eps_obj : float
        Epsilon for objective value equality comparison.
    direction : np.ndarray or None
        Per-objective optimization directions (+1 = maximize, -1 = minimize).
        None means all objectives are minimized.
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
    def __init__(
        self,
        weights: np.ndarray,
        eps_obj: float,
        direction: np.ndarray | None = None,
        *,
        constraint_rule: ConstraintRule | None = None,
    ):
        self.weights = weights
        self.eps_obj = eps_obj
        self.direction = direction
        self.constraint_rule = (
            FeasibilityFirst() if constraint_rule is None else constraint_rule
        )

    def _criterion_key(self) -> tuple:
        """Return a hashable key of everything affecting this comparator's order."""
        excluded = {"_written_parameters", *self._volatile_key_attributes}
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
        return ("comparator_sort", self._cache_identity())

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
                f"{type(rule).__name__}.apply() must return a (tier, values) pair"
            )
        raw_tier, raw_values = result
        values_are_f = f_arr is not None and _same_array_view(raw_values, f_arr)
        n_rows = len(population)
        tier = np.asarray(raw_tier)
        if tier.ndim != 1 or len(tier) != n_rows:
            raise ValidationError(
                f"{type(rule).__name__}.apply() returned tier of shape "
                f"{tier.shape}; expected ({n_rows},)"
            )
        if tier.dtype.kind not in "biuf":
            raise ValidationError(
                f"{type(rule).__name__}.apply() returned a non-numeric tier "
                f"of dtype {tier.dtype}"
            )
        if np.isnan(tier).any():
            raise ValidationError(f"{type(rule).__name__}.apply() returned a NaN tier")
        try:
            values = np.asarray(raw_values, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValidationError(
                f"{type(rule).__name__}.apply() returned non-numeric values"
            ) from error
        if values.ndim != 2 or values.shape[0] != n_rows:
            raise ValidationError(
                f"{type(rule).__name__}.apply() returned values of shape "
                f"{values.shape}; expected ({n_rows}, n_cols)"
            )
        if values.shape[1] < n_obj:
            raise ValidationError(
                f"{type(rule).__name__}.apply() returned {values.shape[1]} value "
                f"column(s); expected at least {n_obj}"
            )
        if not self.accepts_extra_values and values.shape[1] != n_obj:
            raise ValidationError(
                f"{type(self).__name__} cannot rank the extra value column(s) "
                f"returned by {type(rule).__name__}.apply(): got "
                f"{values.shape[1]} columns for {n_obj} objective(s); set "
                f"{type(self).__name__}.accepts_extra_values = True if its "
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
                    f"{type(rule).__name__}.apply() returned NaN in values"
                )
        return tier, values, values_are_f

    def _ranking(self, population: Population, problem: Any = None) -> _Ranking:
        """Return the one cached ranking object for ``population``."""
        key = self._ranking_key()
        try:
            cached = population.get_cache(key)
        except AttributeError:
            cached = None
        if isinstance(cached, _Ranking):
            return cached
        tier, values, values_are_f = self._evaluate_rule(population, problem)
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
        key = ("comparator_group_value", self._cache_identity(), name)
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
            tier_a = ranking.tier[array[:, 0]]
            tier_b = ranking.tier[array[:, 1]]
            same = tier_a == tier_b
            different = ~same
            outcomes[different] = np.where(tier_a[different] < tier_b[different], -1, 1)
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
            self.prepare_population(group)
            outcomes[index] = int(self.compare(group, 0, 1))
        return outcomes

    def _pairwise_labels(self, population: Population, pairs: Any) -> np.ndarray:
        """Return the comparison sign of every row pair."""
        ranking, array, same, outcomes = self._pairwise_setup(population, pairs)
        return self._pairwise_same_tier_loop(population, ranking, array, same, outcomes)

    def _validated_group_order(self, group: Population, order: Any) -> np.ndarray:
        """Validate and normalize an ``order`` result for ``group``."""
        try:
            result = np.asarray(order)
        except Exception as error:
            raise ValidationError(
                f"{type(self).__name__}.order() must return row indices"
            ) from error
        rows = len(group)
        if (
            result.ndim != 1
            or result.dtype.kind not in "iu"
            or len(result) != rows
            or not np.array_equal(np.sort(result), np.arange(rows))
        ):
            raise ValidationError(
                f"{type(self).__name__}.order() must return a permutation of "
                f"the {rows} group rows as a one-dimensional integer array"
            )
        return result.astype(np.intp, copy=False)

    def sort_population(self, population: Population) -> np.ndarray:
        """Apply the constraint rule, then order each tier.

        Parameters
        ----------
        population : Population
            The population to sort.

        Returns
        -------
        np.ndarray
            Sorted population row indices, best first.
        """
        return self._ranking(population).sort(self)

    def compare_population(self, population: Population, idx_a: int, idx_b: int) -> int:
        """Compare rows a and b using the cached ranking of the population.

        Parameters
        ----------
        population : Population
            The population to compare.
        idx_a : int
            Index of the first individual.
        idx_b : int
            Index of the second individual.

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

    def rank_population(self, population: Population) -> np.ndarray:
        """Prepare population-relative ranking state, then sort.

        Parameters
        ----------
        population : Population
            The population to rank.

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
                f"{type(self).__name__} rank_objectives expects a 2-D array"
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
                f"{type(self).__name__}.order() requested column {missing!r}; "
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
                parameters=(ParameterSpec("population"),),
                returns="the row indices in ranked order",
            ),
            RoleMethod(
                name="prepare_population",
                parameters=(ParameterSpec("population"),),
                returns="nothing; the arguments hold the materialized state",
            ),
            RoleMethod(
                name="sort_population",
                parameters=(ParameterSpec("population"),),
                returns="the row indices in ranked order",
            ),
            RoleMethod(
                name="compare_population",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("idx_a"),
                    ParameterSpec("idx_b"),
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


class SingleObjectiveComparator(Comparator):
    """Comparator for single-objective optimization.

    Parameters
    ----------
    direction : float or None
        Optimization direction: ``-1`` minimizes and ``+1`` maximizes.
        ``None`` minimizes.
    eps_obj : float
        Epsilon for objective-value equality comparison.
    constraint_rule : ConstraintRule or None
        Rule mapping rows to tiers and values.  ``None`` creates
        :class:`FeasibilityFirst`.
    """

    def __init__(
        self,
        direction: float | None = None,
        *,
        eps_obj: float = 1e-6,
        constraint_rule: ConstraintRule | None = None,
    ):
        direction_arr = (
            np.atleast_1d(np.asarray(direction, dtype=float)).ravel()
            if direction is not None
            else None
        )
        weights = direction_arr if direction_arr is not None else np.empty(0)
        super().__init__(
            weights,
            eps_obj,
            direction=direction_arr,
            constraint_rule=constraint_rule,
        )

    def _criterion_key(self) -> tuple:
        if type(self) is not SingleObjectiveComparator:
            return super()._criterion_key()
        direction = self.direction
        if direction is None:
            direction_key = None
        elif isinstance(direction, np.ndarray):
            direction_key = float(direction.flat[0])
        else:
            direction_key = float(direction[0])
        return (
            type(self),
            direction_key,
            float(self.eps_obj),
            self.constraint_rule._criterion_key(),
        )

    def _direction_value(self) -> float:
        direction = self.direction
        if direction is None:
            return -1.0
        if isinstance(direction, np.ndarray):
            return float(direction.flat[0])
        return float(direction[0])

    def _single_f(self, group: Population) -> np.ndarray:
        f = group.get_array("f")
        if type(f) is not np.ndarray or f.dtype != np.float64:
            f = np.asarray(f, dtype=float)
        if f.ndim != 2 or f.shape[1] != 1:
            columns = f.shape[1] if f.ndim == 2 else 0
            raise ValidationError(
                f"SingleObjectiveComparator cannot rank {columns} value columns; "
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

    def _pairwise_labels(self, population: Population, pairs: Any) -> np.ndarray:
        if type(self) is not SingleObjectiveComparator:
            return super()._pairwise_labels(population, pairs)
        ranking, array, same, outcomes = self._pairwise_setup(population, pairs)
        if same.any():
            indices = np.flatnonzero(same)
            scores = (
                np.asarray(ranking.values[:, 0], dtype=float) * self._direction_value()
            )
            first = scores[array[indices, 0]]
            second = scores[array[indices, 1]]
            eps = float(self.eps_obj)
            outcomes[indices] = np.where(
                first > second + eps,
                -1,
                np.where(first < second - eps, 1, 0),
            )
        return outcomes


class WeightedSumComparator(Comparator):
    """Comparator for multi-objective optimization via weighted scalarization.

    Aggregates multiple objectives into a single scalar using a weighted
    dot product: score = f @ weights. The sign convention for weights
    follows the same pattern as SingleObjectiveComparator: use negative
    weights for minimization (e.g., weights=np.array([-1.0, -1.0])).

    Also supports single-objective problems (n_obj == 1).

    Parameters
    ----------
    constraint_rule : ConstraintRule or None
        Rule mapping rows to tiers and values. ``None`` creates
        :class:`FeasibilityFirst`.
    direction : np.ndarray
        Per-objective optimization directions (±1). shape = (n_obj,)
    """

    def __init__(
        self,
        direction: np.ndarray | None = None,
        *,
        eps_obj: float = 1e-6,
        constraint_rule: ConstraintRule | None = None,
    ):
        if direction is None:
            raise TypeError(
                "WeightedSumComparator() missing required argument: 'direction'"
            )
        _dir = np.asarray(direction, dtype=float)
        super().__init__(
            _dir,
            eps_obj,
            direction=_dir,
            constraint_rule=constraint_rule,
        )

    def _scalar(self, group: Population) -> np.ndarray:
        assert self.direction is not None
        f = np.asarray(group.get_array("f"), dtype=float)
        if f.ndim != 2 or f.shape[1] != len(self.direction):
            raise ValidationError(
                f"WeightedSumComparator expects {len(self.direction)} value "
                f"column(s), got {f.shape[1] if f.ndim == 2 else 0}"
            )
        return f @ self.direction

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

    def _pairwise_labels(self, population: Population, pairs: Any) -> np.ndarray:
        if type(self) is not WeightedSumComparator:
            return super()._pairwise_labels(population, pairs)
        ranking, array, same, outcomes = self._pairwise_setup(population, pairs)
        if same.any():
            assert self.direction is not None
            indices = np.flatnonzero(same)
            scores = np.asarray(ranking.values, dtype=float) @ self.direction
            first = scores[array[indices, 0]]
            second = scores[array[indices, 1]]
            eps = float(self.eps_obj)
            outcomes[indices] = np.where(
                first > second + eps,
                -1,
                np.where(first < second - eps, 1, 0),
            )
        return outcomes


class ParetoComparator(Comparator):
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

    This class is a concrete base for Pareto-based comparators. NSGA2Comparator
    inherits from it and overrides sort_population to add crowding-distance-based
    secondary ordering within each front.

    Parameters
    ----------
    constraint_rule : ConstraintRule or None
        Rule mapping rows to tiers and values. ``None`` creates
        :class:`FeasibilityFirst`.
    direction : np.ndarray or None
        Per-objective optimization directions (+1 = maximize, -1 = minimize).
        None means all objectives are minimized (standard Pareto dominance).
    """

    accepts_extra_values = True

    def __init__(
        self,
        direction: np.ndarray | None = None,
        *,
        eps_obj: float = 1e-6,
        sorter: NonDominatedSorter = non_dominated_sort,
        dominator: Dominator | None = None,
        constraint_rule: ConstraintRule | None = None,
    ):
        direction_arr = (
            np.asarray(direction, dtype=float) if direction is not None else None
        )
        super().__init__(
            np.empty(0),
            eps_obj,
            direction=direction_arr,
            constraint_rule=constraint_rule,
        )
        self._sorter = sorter
        self._dominator: Dominator = (
            dominator if dominator is not None else ParetoDominator()
        )

    def _criterion_key(self) -> tuple:
        if type(self) not in (
            ParetoComparator,
            NSGA2Comparator,
            EpsilonDominanceComparator,
        ):
            return super()._criterion_key()
        return (
            type(self),
            _direction_key(self.direction),
            _weights_key(self.weights),
            float(self.eps_obj),
            self.constraint_rule._criterion_key(),
            _key_part(self._sorter),
            _key_part(self._dominator),
            self._dominator._criterion_key(),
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

    def _pairwise_labels(self, population: Population, pairs: Any) -> np.ndarray:
        if type(self) not in (
            ParetoComparator,
            EpsilonDominanceComparator,
            NSGA3Comparator,
        ):
            return super()._pairwise_labels(population, pairs)
        ranking, array, same, outcomes = self._pairwise_setup(population, pairs)
        if same.any():
            indices = np.flatnonzero(same)
            values = np.asarray(ranking.values, dtype=float)
            first = values[array[indices, 0]]
            second = values[array[indices, 1]]
            direction = _extended_direction(self.direction, values.shape[1])
            signs = _pair_dominance_signs(self._dominator, first, second, direction)
            if signs is None:
                return self._pairwise_same_tier_loop(
                    population, ranking, array, same, outcomes
                )
            outcomes[indices] = signs
        return outcomes


class NSGA2Comparator(ParetoComparator):
    """Comparator for multi-objective optimization via NSGA-II style ranking.

    Extends ParetoComparator with crowding-distance-based secondary ordering:

    - sort_population: non-dominated sorting + crowding distance
    - compare_population: overrides ParetoComparator with Deb et al. (2002)'s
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
    direction : np.ndarray or None
        Per-objective optimization directions (+1 = maximize, -1 = minimize).
        None means all objectives are minimized.
    """

    def __init__(
        self,
        direction: np.ndarray | None = None,
        *,
        eps_obj: float = 1e-6,
        sorter: NonDominatedSorter = non_dominated_sort,
        dominator: Dominator | None = None,
        constraint_rule: ConstraintRule | None = None,
    ):
        super().__init__(
            direction,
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

    def _pairwise_labels(self, population: Population, pairs: Any) -> np.ndarray:
        if type(self) is not NSGA2Comparator:
            return super()._pairwise_labels(population, pairs)
        from saealib.comparators.nds import non_dominated_sort

        if self._sorter is not non_dominated_sort:
            return super()._pairwise_labels(population, pairs)
        ranking, array, same, outcomes = self._pairwise_setup(population, pairs)
        if same.any():
            indices = np.flatnonzero(same)
            values = np.asarray(ranking.values, dtype=float)
            first = values[array[indices, 0]]
            second = values[array[indices, 1]]
            direction = _extended_direction(self.direction, values.shape[1])
            signs = _pair_dominance_signs(self._dominator, first, second, direction)
            if signs is None:
                return self._pairwise_same_tier_loop(
                    population, ranking, array, same, outcomes
                )
            outcomes[indices] = signs
        return outcomes


class SPEA2Comparator(Comparator):
    """Comparator implementing SPEA2 fitness-based ranking (Zitzler et al., 2001).

    SPEA2 fitness ``F(i) = R(i) + D(i)`` is computed over the **entire feasible
    set** and used as the ranking criterion — lower is better.  Because the
    fitness depends on the whole population, pairwise comparison of two isolated
    points is undefined.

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
        ``compare()`` raises :exc:`NotImplementedError` because SPEA2 fitness is
        population-relative.  Components that require pairwise comparison (e.g.
        PSO pbest update, ``PairwiseComparisonSet``) should use a
        :class:`ParetoComparator` instead.  Tournament selection should call
        ``compare_population()``, which IS defined and safe to use.

    Parameters
    ----------
    direction : np.ndarray or None
        Per-objective optimization directions (+1 = maximize, -1 = minimize).
        None defaults to minimization for all objectives.
    eps_obj : float
        Epsilon for objective-value equality (stored for interface compatibility).
    dominator : Dominator or None
        Dominance predicate.  ``None`` defaults to :class:`ParetoDominator`.

    References
    ----------
    :cite:`zitzler2001spea2`: Zitzler, E., Laumanns, M., & Thiele, L. (2001).
    SPEA2: Improving the Strength Pareto Evolutionary Algorithm. TIK-Report
    103, ETH Zurich.

    :cite:`deb2000feasibility`: Deb, K. (2000). An efficient constraint
    handling method for genetic algorithms. Computer Methods in Applied
    Mechanics and Engineering, 186(2-4), 311-338.
    """

    is_population_relative: bool = True
    accepts_extra_values = True

    def __init__(
        self,
        direction: np.ndarray | None = None,
        *,
        eps_obj: float = 1e-6,
        dominator: Dominator | None = None,
        constraint_rule: ConstraintRule | None = None,
    ):
        direction_arr = (
            np.asarray(direction, dtype=float) if direction is not None else None
        )
        super().__init__(
            np.empty(0),
            eps_obj,
            direction=direction_arr,
            constraint_rule=constraint_rule,
        )
        self._dominator: Dominator = (
            dominator if dominator is not None else ParetoDominator()
        )

    @property
    def dominator(self) -> Dominator:
        """The dominance predicate used by this comparator."""
        return self._dominator

    def _criterion_key(self) -> tuple:
        if type(self) is not SPEA2Comparator:
            return super()._criterion_key()
        return (
            type(self),
            _direction_key(self.direction),
            _weights_key(self.weights),
            float(self.eps_obj),
            self.constraint_rule._criterion_key(),
            _key_part(self._dominator),
            self._dominator._criterion_key(),
        )

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Declare persistent SPEA2 fitness storage."""
        return [PopulationAttribute("spea2_fitness", np.float64, (), default=np.nan)]

    def _compute_fitness_f(self, f_arr: np.ndarray) -> np.ndarray:
        direction = _extended_direction(self.direction, f_arr.shape[1])
        fitness = spea2_fitness(f_arr, direction=direction, dominator=self._dominator)
        nan_mask = np.isnan(f_arr).any(axis=1) if len(f_arr) else np.zeros(0, bool)
        return np.where(nan_mask, np.inf, fitness)

    def _compute_fitness(self, population: Population) -> np.ndarray:
        """Compute SPEA2 fitness for the current population."""
        f_arr = np.asarray(population.get_array("f"), dtype=float)
        return self._compute_fitness_f(f_arr)

    def prepare_population(self, population: Population) -> None:
        """Compute fitness from each tier's values and write the column.

        Parameters
        ----------
        population : Population
            The population whose ranking state is prepared.
        """
        ranking = self._ranking(population)
        fitness_all = np.full(len(population), np.inf, dtype=float)
        for entry in ranking._entries:
            rows = entry.rows
            fitness_all[rows] = self._compute_fitness_f(
                np.asarray(ranking.values[rows], dtype=float)
            )
        if "spea2_fitness" in population.schema:
            population.update_array("spea2_fitness", fitness_all)
            ranking.reset_derived()
            population.set_cache(self._ranking_key(), ranking)

    def _assigned_fitness(self, population: Population) -> np.ndarray | None:
        if "spea2_fitness" not in population.schema:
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

    def _pairwise_labels(self, population: Population, pairs: Any) -> np.ndarray:
        if type(self) is not SPEA2Comparator:
            return super()._pairwise_labels(population, pairs)
        ranking, array, same, outcomes = self._pairwise_setup(population, pairs)
        if same.any():
            indices = np.flatnonzero(same)
            values = np.asarray(ranking.values, dtype=float)
            first = values[array[indices, 0]]
            second = values[array[indices, 1]]
            direction = _extended_direction(self.direction, values.shape[1])
            signs = _pair_dominance_signs(self._dominator, first, second, direction)
            if signs is None:
                return self._pairwise_same_tier_loop(
                    population, ranking, array, same, outcomes
                )
            outcomes[indices] = signs
        return outcomes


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


class HypervolumeComparator(ParetoComparator):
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
        ``compare()`` raises :exc:`NotImplementedError` because the
        hypervolume contribution of a point depends on the other points in
        the population (it is population-relative).  Components that require
        pairwise comparison (e.g. PSO pbest update,
        ``PairwiseComparisonSet``) should use a :class:`ParetoComparator`
        instead.  Tournament selection should call ``compare_population()``,
        which IS defined and safe to use.

    .. note::
        **Deferred gap.** Beume et al. (2007) explicitly special-cases
        two-objective problems: the reference point is skipped entirely and
        the two extremal (best-per-objective) solutions are unconditionally
        kept.  This comparator always computes a reference point and HV
        contributions for every point, including the two-objective case; the
        paper's special case is not implemented here.

    Parameters
    ----------
    direction : np.ndarray or None
        Per-objective optimization directions (+1 = maximize, -1 = minimize).
        None defaults to minimization for all objectives.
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
        Dominance predicate.  ``None`` defaults to :class:`ParetoDominator`.

    References
    ----------
    :cite:`beume2007smsemoa`: Beume, N., Naujoks, B., & Emmerich, M. (2007).
    SMS-EMOA: Multiobjective selection based on dominated hypervolume.
    *European Journal of Operational Research*, 181(3), 1653-1669.

    :cite:`deb2000feasibility`: Deb, K. (2000). An efficient constraint
    handling method for genetic algorithms. *Computer Methods in Applied
    Mechanics and Engineering*, 186(2-4), 311-338.
    """

    is_population_relative: bool = True
    accepts_extra_values = False

    def __init__(
        self,
        direction: np.ndarray | None = None,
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
            direction,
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

    def _pairwise_labels(self, population: Population, pairs: Any) -> np.ndarray:
        if type(self) is not HypervolumeComparator:
            return super()._pairwise_labels(population, pairs)
        from saealib.comparators.nds import non_dominated_sort

        if self._sorter is not non_dominated_sort:
            return super()._pairwise_labels(population, pairs)
        ranking, array, same, outcomes = self._pairwise_setup(population, pairs)
        if not same.any():
            return outcomes
        indices = np.flatnonzero(same)
        values = np.asarray(ranking.values, dtype=float)
        first = values[array[indices, 0]]
        second = values[array[indices, 1]]
        direction = _extended_direction(self.direction, values.shape[1])
        if values.shape[1] != 2 or np.isnan(values).any():
            return self._pairwise_same_tier_loop(
                population, ranking, array, same, outcomes
            )
        signs = _pair_dominance_signs(self._dominator, first, second, direction)
        if signs is None:
            return self._pairwise_same_tier_loop(
                population, ranking, array, same, outcomes
            )
        outcomes[indices] = signs
        equal = signs == 0
        if not equal.any():
            return outcomes
        equal_indices = indices[equal]
        factor = (
            np.ones(2) if direction is None else -np.asarray(direction, dtype=float)
        )
        ga = first[equal] * factor
        gb = second[equal] * factor
        if self._reference_point is not None:
            reference = np.broadcast_to(
                np.asarray(self._reference_point, dtype=float) * factor,
                ga.shape,
            )
        else:
            reference = np.maximum(ga, gb) + 1.0
        if not (
            np.logical_and(
                np.all(ga <= reference, axis=1),
                np.all(gb <= reference, axis=1),
            ).all()
        ):
            return self._pairwise_same_tier_loop(
                population, ranking, array, same, outcomes
            )
        a_first = ga[:, 0] <= gb[:, 0]
        p = np.where(a_first[:, None], ga, gb)
        q = np.where(a_first[:, None], gb, ga)
        contrib_p = (q[:, 0] - p[:, 0]) * (reference[:, 1] - p[:, 1])
        contrib_q = (reference[:, 0] - q[:, 0]) * (p[:, 1] - q[:, 1])
        contrib_a = np.where(a_first, contrib_p, contrib_q)
        contrib_b = np.where(a_first, contrib_q, contrib_p)
        diff = contrib_a - contrib_b
        tolerance = 1e-12 * (np.abs(contrib_a) + np.abs(contrib_b) + 1.0)
        for local in np.flatnonzero(np.abs(diff) <= tolerance):
            idx = int(equal_indices[local])
            rows = np.array(array[idx], dtype=np.intp)
            pair_values = np.asarray(ranking.values[rows], dtype=float)
            group = self._make_group(
                population, rows, pair_values, ranking._values_are_f
            )
            outcomes[idx] = int(self.compare(group, 0, 1))
        outcomes[equal_indices[diff > tolerance]] = -1
        outcomes[equal_indices[diff < -tolerance]] = 1
        return outcomes


class EpsilonDominanceComparator(ParetoComparator):
    """Comparator using ε-box dominance instead of standard Pareto dominance.

    Wraps :class:`EpsilonDominator` and injects it into the
    :class:`ParetoComparator` dominance seam via the ``dominator=`` argument.
    Front ranking, infeasibility handling, and constraint-domination logic are
    all inherited unchanged from :class:`ParetoComparator`.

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
        Quantization mode passed to :class:`EpsilonDominator`.
        ``"additive"`` (default): box index = ``floor(f_i / eps_i)``.
        ``"multiplicative"``: box index = ``floor(log f_i / log(1 + eps_i))``;
        requires strictly positive objective values.
    direction : np.ndarray or None
        See :class:`ParetoComparator`.
    eps_obj : float
        See :class:`ParetoComparator`.
    sorter : NonDominatedSorter
        See :class:`ParetoComparator`.
    """

    accepts_extra_values = False

    def __init__(
        self,
        eps: float | np.ndarray,
        mode: str = "additive",
        direction: np.ndarray | None = None,
        *,
        eps_obj: float = 1e-6,
        sorter: NonDominatedSorter = non_dominated_sort,
        constraint_rule: ConstraintRule | None = None,
    ):
        super().__init__(
            direction,
            eps_obj=eps_obj,
            sorter=sorter,
            dominator=EpsilonDominator(eps, mode),
            constraint_rule=constraint_rule,
        )

    @property
    def eps(self) -> float | np.ndarray:
        """Box size(s) used by the underlying EpsilonDominator."""
        return self._dominator.eps  # ty: ignore[missing-attribute]

    @property
    def mode(self) -> str:
        """Quantization mode of the underlying EpsilonDominator."""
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


class NSGA3Comparator(ParetoComparator):
    """Comparator for many-objective optimization via NSGA-III style ranking.

    Extends ParetoComparator with reference-point-based niche preservation:

    - sort_population: non-dominated sorting + normalization + niche preservation
    - compare_population: inherited from ParetoComparator (Pareto dominance)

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
        :func:`~saealib.indicators.weight_vectors.uniform_weight_vectors`.
    direction : np.ndarray or None
        Per-objective optimization directions (``+1`` maximize, ``-1`` minimize).
        ``None`` means all objectives are minimized.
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

    def __init__(
        self,
        reference_points: np.ndarray,
        direction: np.ndarray | None = None,
        *,
        eps_obj: float = 1e-6,
        sorter: NonDominatedSorter = non_dominated_sort,
        dominator: Dominator | None = None,
        seed: int | None = None,
        constraint_rule: ConstraintRule | None = None,
    ) -> None:
        super().__init__(
            direction,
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


class RNSGA2Comparator(ParetoComparator):
    """Comparator for multi-objective optimization via R-NSGA-II style ranking.

    Extends ParetoComparator with reference-point-based secondary ordering:

    - sort_population: non-dominated sorting + reference-point proximity ordering
    - compare_population: overrides ParetoComparator with rank + reference-point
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
    direction : np.ndarray or None
        Per-objective optimization directions (``+1`` maximize, ``-1`` minimize).
        ``None`` means all objectives are minimized.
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

    def __init__(
        self,
        reference_points: np.ndarray,
        epsilon: float = 0.001,
        direction: np.ndarray | None = None,
        *,
        eps_obj: float = 1e-6,
        sorter: NonDominatedSorter = non_dominated_sort,
        dominator: Dominator | None = None,
        constraint_rule: ConstraintRule | None = None,
    ) -> None:
        super().__init__(
            direction,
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

    def _pairwise_labels(self, population: Population, pairs: Any) -> np.ndarray:
        if type(self) is not RNSGA2Comparator:
            return super()._pairwise_labels(population, pairs)
        from saealib.comparators.nds import non_dominated_sort

        if self._sorter is not non_dominated_sort:
            return super()._pairwise_labels(population, pairs)
        ranking, array, same, outcomes = self._pairwise_setup(population, pairs)
        if not same.any():
            return outcomes
        indices = np.flatnonzero(same)
        values = np.asarray(ranking.values, dtype=float)
        first = values[array[indices, 0]]
        second = values[array[indices, 1]]
        direction = _extended_direction(self.direction, values.shape[1])
        if np.isnan(values).any():
            return self._pairwise_same_tier_loop(
                population, ranking, array, same, outcomes
            )
        signs = _pair_dominance_signs(self._dominator, first, second, direction)
        if signs is None:
            return self._pairwise_same_tier_loop(
                population, ranking, array, same, outcomes
            )
        outcomes[indices] = signs
        equal = signs == 0
        if not equal.any():
            return outcomes
        equal_indices = indices[equal]
        fa = first[equal]
        fb = second[equal]
        low = np.minimum(fa, fb)
        high = np.maximum(fa, fb)
        denom = np.maximum(high - low, 1e-12)
        na = (fa - low) / denom
        nb = (fb - low) / denom
        refs = self._reference_points
        diff_a = na[:, None, :] - refs[None, :, :]
        diff_b = nb[:, None, :] - refs[None, :, :]
        dist_a = np.linalg.norm(diff_a, axis=2).min(axis=1)
        dist_b = np.linalg.norm(diff_b, axis=2).min(axis=1)
        outcomes[equal_indices] = np.where(
            dist_a < dist_b, -1, np.where(dist_a > dist_b, 1, 0)
        )
        return outcomes


def default_comparator(
    n_obj: int,
    direction: np.ndarray | None,
    *,
    eps_obj: float = 1e-6,
    constraint_rule: ConstraintRule | None = None,
) -> Comparator:
    """Return the comparator selected for a problem with this objective count.

    Parameters
    ----------
    n_obj : int
        Number of objectives of the problem.
    direction : np.ndarray or None
        Per-objective optimization directions. shape = (n_obj, )
    eps_obj : float, optional
        Objective-value tolerance of the returned comparator.

    Returns
    -------
    Comparator
        ``SingleObjectiveComparator`` when ``n_obj == 1``, otherwise
        ``NSGA2Comparator``.
    """
    if n_obj == 1:
        return SingleObjectiveComparator(
            direction=None if direction is None else direction[0],
            eps_obj=eps_obj,
            constraint_rule=constraint_rule,
        )
    return NSGA2Comparator(
        direction=direction,
        eps_obj=eps_obj,
        constraint_rule=constraint_rule,
    )
