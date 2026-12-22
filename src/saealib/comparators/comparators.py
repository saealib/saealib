"""Comparators rank and compare rows of an optimization population."""

from __future__ import annotations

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
    _rule_comparator,
    _value_key,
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
_RESERVED_RANK_COLUMNS = frozenset({"x", "f", "g", "cv", "id", "objective_source"})


def _is_framework_default_comparator(component: Any) -> bool:
    """Return whether the framework chose the comparator component."""
    return getattr(component, _FRAMEWORK_DEFAULT_MARK, False) is True


def _mark_framework_default_comparator(component: Any) -> None:
    """Mark a comparator component and its rule as chosen by the framework."""
    setattr(component, _FRAMEWORK_DEFAULT_MARK, True)
    rule = getattr(component, "constraint_rule", None)
    if rule is not None:
        setattr(rule, _FRAMEWORK_DEFAULT_MARK, True)


def _cache_key(key: tuple) -> tuple | None:
    """Return ``key`` when hashable, otherwise ``None`` to skip caching."""
    try:
        hash(key)
    except TypeError:
        return None
    return key


def _direction_key(direction: np.ndarray | None) -> tuple[float, ...] | None:
    if direction is None:
        return None
    return tuple(np.asarray(direction, dtype=float).ravel().tolist())


def _array_key(arr: np.ndarray | None) -> bytes | None:
    return None if arr is None else np.ascontiguousarray(arr).tobytes()


class _IdentityKey:
    """Hashable key that compares a part by object identity."""

    __slots__ = ("_value",)

    def __init__(self, value: Any) -> None:
        self._value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _IdentityKey) and self._value is other._value

    def __hash__(self) -> int:
        return id(self._value)


def _key_part(value: Any) -> Any:
    try:
        hash(value)
    except TypeError:
        return _IdentityKey(value)
    return value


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


def _value_key_text(tier_value: Any) -> Any:
    """Return a cache key component for one tier value."""
    array = np.asarray(tier_value)
    if array.ndim == 0:
        return _value_key(array.item())
    return _value_key(array)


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
    aligns_population_to_reference_points : bool
        Whether the default population size follows this comparator's
        reference-point layout.
    """

    aligns_population_to_reference_points: bool = False
    _accepts_extra_columns: bool = True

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
        return (
            type(self).__name__,
            _direction_key(self.direction),
            _weights_key(self.weights),
            float(self.eps_obj),
            self.constraint_rule._criterion_key(),
        )

    def _cache_identity(self) -> tuple:
        """Return the key identifying cached orders and groups of this comparator."""
        return self._criterion_key()

    def _rule_key(self) -> tuple:
        return ("constraint-rule", self._criterion_key())

    def _evaluate_rule(self, population: Population) -> tuple[np.ndarray, np.ndarray]:
        """Apply the constraint rule and validate its result."""
        rule = self.constraint_rule
        with _rule_comparator(self):
            result = rule.apply(population)
        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise ValidationError(
                f"{type(rule).__name__}.apply() must return a (tier, values) pair"
            )
        raw_tier, raw_values = result
        n_rows = len(population)
        try:
            f_arr = np.asarray(population.get_array("f"), dtype=float)
        except Exception:
            f_arr = None
        n_obj = (
            int(f_arr.shape[1])
            if f_arr is not None and f_arr.ndim == 2
            else (len(self.direction) if self.direction is not None else 0)
        )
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
        if not self._accepts_extra_columns and values.shape[1] != n_obj:
            raise ValidationError(
                f"{type(self).__name__} cannot rank the extra value column(s) "
                f"returned by {type(rule).__name__}.apply(): got "
                f"{values.shape[1]} columns for {n_obj} objective(s)"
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
        return tier, values

    def _rule_result(self, population: Population) -> tuple[np.ndarray, np.ndarray]:
        """Return the cached rule result for ``population``."""
        key = _cache_key(self._rule_key())
        get_cache = getattr(population, "get_cache", None)
        if key is not None and callable(get_cache):
            cached = get_cache(key)
            if cached is not None:
                return cached
        result = self._evaluate_rule(population)
        self._store_rule_result(population, *result)
        return result

    def _store_rule_result(
        self, population: Population, tier: np.ndarray, values: np.ndarray
    ) -> None:
        key = _cache_key(self._rule_key())
        set_cache = getattr(population, "set_cache", None)
        if key is not None and callable(set_cache):
            set_cache(key, (tier, values))

    def _make_group(
        self,
        population: Population,
        rows: np.ndarray,
        values: np.ndarray,
    ) -> Population:
        """Return a population of ``rows`` whose f column holds ``values``."""
        from saealib.population import Population

        f_arr = population.get_array("f")
        rows_arr = np.asarray(rows, dtype=np.intp)
        if values.shape[1] == f_arr.shape[1]:
            if (
                len(rows_arr) == len(population)
                and values.shape == f_arr.shape
                and np.shares_memory(values, f_arr)
                and callable(getattr(population, "get_cache", None))
            ):
                return population
            group = population.extract(rows_arr)
            if not (values.shape == f_arr.shape and np.shares_memory(values, f_arr)):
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

    def _cached_group_order(self, group: Population) -> np.ndarray:
        key = _cache_key(("comparator_group_order", self._cache_identity()))
        get_cache = getattr(group, "get_cache", None)
        if key is not None and callable(get_cache):
            cached = get_cache(key)
            if cached is not None:
                return cached
        order = self._validated_group_order(group, self.order(group))
        set_cache = getattr(group, "set_cache", None)
        if key is not None and callable(set_cache):
            set_cache(key, order)
        return order

    def _group_cache_key(self, tier_value: Any) -> tuple:
        return (
            "comparator_group",
            self._cache_identity(),
            _value_key_text(tier_value),
        )

    def _pending_write_back(
        self, population: Population, rows: np.ndarray, group: Population
    ) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
        """Collect ranking columns computed differently on ``group``."""
        if group is population:
            return None
        updates: dict[str, np.ndarray] = {}
        schema = getattr(population, "schema", {})
        for name in schema.keys() & group.schema.keys():
            if name in _RESERVED_RANK_COLUMNS:
                continue
            values = group.get_array(name)
            current = population.get_array(name)[rows]
            try:
                equal = np.array_equal(values, current, equal_nan=True)
            except TypeError:
                equal = np.array_equal(values, current)
            if not equal:
                updates[name] = np.array(values, copy=True)
        if not updates:
            return None
        return rows, updates

    def _write_back(
        self,
        population: Population,
        write_backs: list[tuple[np.ndarray, dict[str, np.ndarray]]],
    ) -> None:
        for rows, columns in write_backs:
            if rows is None or not columns:
                continue
            population.update_rows(np.asarray(rows, dtype=np.intp), columns)

    def sort_population(self, population: Population) -> np.ndarray:
        """Apply the constraint rule, then order each tier."""
        tier, values = self._rule_result(population)
        cache_key = _cache_key(("comparator_sort", self._cache_identity()))
        get_cache = getattr(population, "get_cache", None)
        set_cache = getattr(population, "set_cache", None)
        if cache_key is not None and callable(get_cache):
            cached = get_cache(cache_key)
            if cached is not None:
                return cached
        n_rows = len(population)
        if n_rows == 0:
            result = np.empty(0, dtype=np.intp)
            if cache_key is not None and callable(set_cache):
                set_cache(cache_key, result)
            return result
        sorted_rows = np.argsort(tier, kind="stable")
        sorted_tier = tier[sorted_rows]
        boundaries = np.flatnonzero(sorted_tier[1:] != sorted_tier[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(sorted_rows)]))
        pieces: list[np.ndarray] = []
        group_cache_entries: list[
            tuple[tuple, tuple[np.ndarray, Population | None]]
        ] = []
        write_backs: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
        for start, end in zip(starts, ends):
            rows = sorted_rows[start:end]
            if len(rows) == 1:
                pieces.append(rows)
                continue
            tier_value = tier[rows[0]]
            group_key = _cache_key(self._group_cache_key(tier_value))
            cached_group = (
                get_cache(group_key)
                if group_key is not None and callable(get_cache)
                else None
            )
            group: Population
            if cached_group is not None:
                cached_rows, cached_value = cached_group
                if not np.array_equal(cached_rows, rows):
                    group = self._make_group(population, rows, values)
                    stored = None if group is population else group
                    if group_key is not None:
                        group_cache_entries.append((group_key, (rows, stored)))
                else:
                    group = population if cached_value is None else cached_value
            else:
                group = self._make_group(population, rows, values)
                stored = None if group is population else group
                if group_key is not None:
                    group_cache_entries.append((group_key, (rows, stored)))
            order = self._cached_group_order(group)
            pieces.append(rows[order])
            write_back = self._pending_write_back(population, rows, group)
            if write_back is not None:
                write_backs.append(write_back)
        result = (
            pieces[0].astype(np.intp, copy=False)
            if len(pieces) == 1
            else np.concatenate(pieces).astype(np.intp)
        )
        if write_backs:
            self._write_back(population, write_backs)
        self._store_rule_result(population, tier, values)
        if callable(set_cache):
            for group_key, entry in group_cache_entries:
                set_cache(group_key, entry)
            if cache_key is not None:
                set_cache(cache_key, result)
        return result

    def compare_population(self, population: Population, idx_a: int, idx_b: int) -> int:
        """Compare rows a and b, using their rule tier and the tier's compare."""
        get_cache = getattr(population, "get_cache", None)
        set_cache = getattr(population, "set_cache", None)
        state_key = _cache_key(("comparator_compare", self._cache_identity()))
        state: dict[str, Any] | None = (
            get_cache(state_key)
            if state_key is not None and callable(get_cache)
            else None
        )
        new_state = state is None
        if state is None:
            tier, values = self._rule_result(population)
            state = {"tier": tier, "values": values, "groups": {}}
        tier = state["tier"]
        values = state["values"]
        tier_a = tier[idx_a]
        tier_b = tier[idx_b]
        if tier_a != tier_b:
            return -1 if tier_a < tier_b else 1
        if idx_a == idx_b:
            return 0
        groups = state["groups"]
        tier_key = tier_a.item() if isinstance(tier_a, np.generic) else tier_a
        entry = groups.get(tier_key)
        new_group = entry is None
        if entry is None:
            rows = np.flatnonzero(tier == tier_a)
            if len(rows) <= 1:
                return 0
            full_rows = len(rows) == len(population)
            group = self._make_group(population, rows, values)
            stored_rows = None if full_rows else rows
            stored_group = None if group is population else group
            entry = (rows, stored_rows, group, stored_group)
            groups[tier_key] = entry
        rows, stored_rows, group, stored_group = entry
        if stored_rows is None:
            local_a = int(idx_a)
            local_b = int(idx_b)
        else:
            local_a = int(np.searchsorted(rows, idx_a))
            local_b = int(np.searchsorted(rows, idx_b))
        result = int(self.compare(group, local_a, local_b))
        if new_group:
            write_back = self._pending_write_back(population, rows, group)
            if write_back is not None:
                self._write_back(population, [write_back])
            self._store_rule_result(population, tier, values)
        if (new_state or new_group) and state_key is not None and callable(set_cache):
            set_cache(state_key, state)
        return result

    @abstractmethod
    def order(self, group: Population) -> np.ndarray:
        """Return the rows of ``group`` (one tier) from best to worst."""
        raise NotImplementedError

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare rows a and b of one-tier ``group`` by their order positions."""
        order = self._cached_group_order(group)
        positions = np.empty(len(order), dtype=np.intp)
        positions[order] = np.arange(len(order), dtype=np.intp)
        pos_a = positions[idx_a]
        pos_b = positions[idx_b]
        if pos_a < pos_b:
            return -1
        if pos_a > pos_b:
            return 1
        return 0

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return population attributes this comparator needs to persist."""
        return []

    def prepare_population(self, population: Population) -> None:
        """Freshly recompute and materialize population-relative ranking state."""
        return None

    def rank_population(self, population: Population) -> np.ndarray:
        """Prepare population-relative ranking state, then sort."""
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
        order = self._validated_group_order(group, self.order(group))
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
    """Comparator for single-objective optimization."""

    _accepts_extra_columns = False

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

    def _direction_value(self) -> float:
        direction = self.direction
        if direction is None:
            return -1.0
        if isinstance(direction, np.ndarray):
            return float(direction.flat[0])
        return float(direction[0])

    def _criterion_key(self) -> tuple:
        direction = self.direction
        if direction is None:
            direction_key = None
        elif isinstance(direction, np.ndarray):
            direction_key = float(direction.flat[0])
        else:
            direction_key = float(direction[0])
        rule = self.constraint_rule
        if type(rule) is FeasibilityFirst:
            rule_key = ("FeasibilityFirst", float(rule.eps_cv))
        else:
            rule_key = rule._criterion_key()
        return (
            type(self).__name__,
            direction_key,
            self.eps_obj,
            rule_key,
        )

    def _cache_identity(self) -> tuple:
        return self._criterion_key()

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
        """Order rows by their single objective value in the problem direction."""
        f = self._single_f(group)
        scores = f[:, 0] * self._direction_value()
        return np.argsort(-scores, kind="stable").astype(np.intp)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare two rows by their single objective value."""
        f = self._single_f(group)
        d = self._direction_value()
        sa = float(f[idx_a, 0] * d)
        sb = float(f[idx_b, 0] * d)
        if sa > sb + self.eps_obj:
            return -1
        if sa < sb - self.eps_obj:
            return 1
        return 0


class WeightedSumComparator(Comparator):
    """Comparator that scalarizes objectives with a weighted dot product."""

    _accepts_extra_columns = False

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


class ParetoComparator(Comparator):
    """Comparator ranking rows by Pareto dominance only."""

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
        return (
            *super()._criterion_key(),
            self._sorter,
            self._dominator,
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


class NSGA2Comparator(ParetoComparator):
    """Comparator using Pareto front rank and crowding distance."""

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
        key = _cache_key(("nsga2_rank_cd", self._criterion_key()))
        cached = group.get_cache(key) if key is not None else None
        if cached is not None:
            return cached
        f = np.asarray(group.get_array("f"), dtype=float)
        direction = _extended_direction(self.direction, f.shape[1])
        ranks, fronts = self._sorter(f, direction=direction, dominator=self._dominator)
        cd = crowding_distance_all_fronts(f, fronts)
        if key is not None:
            group.set_cache(key, (ranks, cd))
        return ranks, cd

    def order(self, group: Population) -> np.ndarray:
        """Order rows by Pareto rank then crowding distance."""
        ranks, cd = self._rank_and_distance(group)
        return np.lexsort((-cd, ranks)).astype(np.intp)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare by Pareto rank, then higher crowding distance."""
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


class SPEA2Comparator(Comparator):
    """Comparator implementing SPEA2 fitness-based ranking."""

    is_population_relative: bool = True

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
        return (
            *super()._criterion_key(),
            self._dominator,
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

    def _fallback_fitness_key(self) -> tuple | None:
        key = ("spea2_fitness_fallback", self._criterion_key())
        try:
            hash(key)
        except TypeError:
            return None
        return key

    def prepare_population(self, population: Population) -> None:
        """Recompute and store SPEA2 fitness for the current population."""
        from saealib.comparators.rules import _active_comparator

        del _active_comparator
        tier, values = self._rule_result(population)
        f_arr = np.asarray(population.get_array("f"), dtype=float)
        fitness_all = np.full(len(population), np.inf, dtype=float)
        if len(population):
            sorted_rows = np.argsort(tier, kind="stable")
            sorted_tier = tier[sorted_rows]
            boundaries = np.flatnonzero(sorted_tier[1:] != sorted_tier[:-1]) + 1
            starts = np.concatenate(([0], boundaries))
            ends = np.concatenate((boundaries, [len(sorted_rows)]))
            for start, end in zip(starts, ends):
                rows = sorted_rows[start:end]
                f_group = f_arr[rows]
                if values.shape[1] != f_arr.shape[1]:
                    # Rebuild the tier's value matrix as the group's f.
                    f_group = self._make_group(population, rows, values).get_array("f")
                fitness_all[rows] = self._compute_fitness_f(
                    np.asarray(f_group, dtype=float)
                )
        if "spea2_fitness" in population.schema:
            population.update_array("spea2_fitness", fitness_all)
            self._store_rule_result(population, tier, values)
        else:
            key = self._fallback_fitness_key()
            if key is not None:
                population.set_cache(key, fitness_all)

    def _assigned_fitness(self, population: Population) -> np.ndarray | None:
        if "spea2_fitness" not in population.schema:
            return None
        values = population.get_array("spea2_fitness")
        if np.isnan(values).any():
            return None
        return values

    def _fitness(self, population: Population) -> np.ndarray:
        assigned = self._assigned_fitness(population)
        if assigned is not None:
            return assigned
        key = self._fallback_fitness_key()
        get_cache = getattr(population, "get_cache", None)
        if key is not None and callable(get_cache):
            cached = get_cache(key)
            if cached is not None:
                return cached
        fitness_all = self._compute_fitness(population)
        if "spea2_fitness" in population.schema:
            population.update_array("spea2_fitness", fitness_all)
        set_cache = getattr(population, "set_cache", None)
        if key is not None and callable(set_cache):
            set_cache(key, fitness_all)
        return fitness_all

    def order(self, group: Population) -> np.ndarray:
        """Order a tier by SPEA2 truncation and fitness."""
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
        """Compare two rows by SPEA2 fitness, lower being better."""
        fitness = self._fitness(group)
        fa = fitness[idx_a]
        fb = fitness[idx_b]
        if fa < fb:
            return -1
        if fa > fb:
            return 1
        return 0


def _hv_default_reference_point(
    f: np.ndarray, direction: np.ndarray | None
) -> np.ndarray:
    """Return the Beume et al. (2007) default hypervolume reference point."""
    n_obj = f.shape[1]
    dir_arr = direction if direction is not None else np.full(n_obj, -1.0)
    worst = np.where(dir_arr == 1, f.min(axis=0), f.max(axis=0))
    offset = np.where(dir_arr == 1, -1.0, 1.0)
    return worst + offset


class HypervolumeComparator(ParetoComparator):
    """Comparator using front rank and exclusive hypervolume contribution."""

    is_population_relative: bool = True
    _accepts_extra_columns = False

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
        key = _cache_key(("hv_keys", self._criterion_key()))
        cached = group.get_cache(key) if key is not None else None
        if cached is not None:
            return cached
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
        result = (ranks, contrib_all)
        if key is not None:
            group.set_cache(key, result)
        return result

    def _criterion_key(self) -> tuple:
        return (
            *super()._criterion_key(),
            _array_key(self._reference_point),
            self._last_front_only,
        )

    def order(self, group: Population) -> np.ndarray:
        """Order rows by front rank then descending hypervolume contribution."""
        ranks, contrib = self._keys(group)
        return np.lexsort((-contrib, ranks)).astype(np.intp)

    def compare(self, group: Population, idx_a: int, idx_b: int) -> int:
        """Compare by front rank, then higher exclusive HV contribution."""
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


class EpsilonDominanceComparator(ParetoComparator):
    """Comparator using epsilon-box dominance."""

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
    """Normalize objectives using NSGA-III ideal point + hyperplane intercepts."""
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
    """Associate each individual with the closest reference line."""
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
    """Order individuals in a front using NSGA-III niche-preservation."""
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
    """Comparator using NSGA-III reference-point niche preservation."""

    aligns_population_to_reference_points = True
    _accepts_extra_columns = False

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

    def _criterion_key(self) -> tuple:
        return (
            *super()._criterion_key(),
            self._cache_token,
            _array_key(self._reference_points),
        )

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
    """Comparator using R-NSGA-II reference-point proximity."""

    _accepts_extra_columns = False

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
        key = _cache_key(("rnsga2_rank_dist", self._criterion_key()))
        cached = group.get_cache(key) if key is not None else None
        if cached is not None:
            return cached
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
        result = (rank_full, dist_min_full, order)
        if key is not None:
            group.set_cache(key, result)
        return result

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

    def _criterion_key(self) -> tuple:
        return (
            *super()._criterion_key(),
            _array_key(self._reference_points),
            float(self._epsilon),
        )


def default_comparator(
    n_obj: int,
    direction: np.ndarray | None,
    *,
    eps_obj: float = 1e-6,
    constraint_rule: ConstraintRule | None = None,
) -> Comparator:
    """Return the comparator selected for a problem with this objective count."""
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
