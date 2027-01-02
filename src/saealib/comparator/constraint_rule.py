"""Constraint rules decide the tier and values a comparator ranks."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._component_names import _component_name
from saealib.component._direction import _Directed, _unpassed_direction
from saealib.component.base import Component
from saealib.component.parameters import runtime_parameters, updates
from saealib.exceptions import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Generator

    from saealib.comparator._comparator import Comparator
    from saealib.population import Population

__all__ = ["ConstraintRule", "FeasibilityFirst", "Penalty", "StochasticRanking"]


_ACTIVE_COMPARATOR: ContextVar[Any] = ContextVar(
    "saealib_active_constraint_comparator", default=None
)


@contextmanager
def _rule_comparator(comparator: Comparator) -> Generator[None, None, None]:
    """Make ``comparator`` available to the rule during one application."""
    token = _ACTIVE_COMPARATOR.set(comparator)
    try:
        yield
    finally:
        _ACTIVE_COMPARATOR.reset(token)


def _active_comparator() -> Comparator | None:
    """Return the comparator whose rule is being applied, if any."""
    return _ACTIVE_COMPARATOR.get()


class _IdentityKey:
    """Hashable key that compares a part by object identity and holds it alive."""

    __slots__ = ("_value",)

    def __init__(self, value: Any) -> None:
        self._value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _IdentityKey) and self._value is other._value

    def __hash__(self) -> int:
        return id(self._value)


def _key_part(value: Any) -> Any:
    """Return ``value`` when hashable, else an identity key holding it."""
    try:
        hash(value)
    except TypeError:
        return _IdentityKey(value)
    return value


def _value_key(
    value: Any, _seen: set[int] | None = None, _objects: bool = False
) -> Any:
    """Return a hashable value-based key for a component attribute."""
    if _seen is None:
        _seen = set()
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return (_component_name(value), value)
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        return ("array", contiguous.dtype.str, contiguous.shape, contiguous.tobytes())
    if isinstance(value, np.generic):
        return ("numpy", value.dtype.str, value.item())
    if isinstance(value, Mapping):
        return (
            "mapping",
            tuple(
                sorted(
                    (
                        (
                            _value_key(key, _seen, _objects),
                            _value_key(item, _seen, _objects),
                        )
                        for key, item in value.items()
                    ),
                    key=repr,
                )
            ),
        )
    if isinstance(value, (list, tuple)):
        return (
            _component_name(value),
            tuple(_value_key(item, _seen, _objects) for item in value),
        )
    if isinstance(value, (set, frozenset)):
        return (
            _component_name(value),
            tuple(
                sorted((_value_key(item, _seen, _objects) for item in value), key=repr)
            ),
        )
    if isinstance(value, ConstraintRule):
        return ("constraint_rule", value._criterion_key())
    criterion_key = getattr(value, "_criterion_key", None)
    if callable(criterion_key) and not isinstance(value, type):
        try:
            part = criterion_key()
        except Exception:
            part = None
        if isinstance(part, tuple):
            return (type(value), _value_key(part, _seen, _objects))
    if isinstance(value, Component):
        marker = id(value)
        if marker in _seen:
            return ("component_cycle", type(value), _IdentityKey(value))
        _seen.add(marker)
        try:
            attributes = []
            for name, attribute in sorted(getattr(value, "__dict__", {}).items()):
                if name.startswith("__") or name in {
                    "_written_parameters",
                    "_standalone_rng_state",
                    "_framework_default_comparator",
                    "_last_direction",
                }:
                    continue
                attributes.append((name, _value_key(attribute, _seen, _objects)))
            return ("component", type(value), tuple(attributes))
        finally:
            _seen.discard(marker)
    attributes = getattr(value, "__dict__", None)
    if (
        _objects
        and isinstance(attributes, dict)
        and attributes
        and not isinstance(value, type)
    ):
        marker = id(value)
        if marker in _seen:
            return ("object_cycle", type(value), _IdentityKey(value))
        _seen.add(marker)
        try:
            items = []
            for name, attribute in sorted(attributes.items()):
                if name.startswith("__"):
                    continue
                items.append((name, _value_key(attribute, _seen, _objects)))
            return ("object_attrs", type(value), tuple(items))
        finally:
            _seen.discard(marker)
    try:
        hash(value)
    except TypeError:
        return ("object", type(value), _IdentityKey(value))
    return (type(value), value)


class ConstraintRule(_Directed, Component):
    """Decide which rows come first and by which values they are compared.

    Attributes
    ----------
    direction : np.ndarray or None
        Per-objective direction (+1 = maximize, -1 = minimize) the comparator
        that applies this rule ranks in.  Read-only.  Inside :meth:`apply` it is
        always an array.
    """

    _always_apply_parameter_writes: bool = True

    @abstractmethod
    def apply(self, population: Population) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(tier, values)`` for every row of ``population``.

        A smaller tier always wins.  Rows of one tier are compared by
        ``values``: the first columns follow the problem's direction and any
        columns to their right are smaller-better.

        Parameters
        ----------
        population : Population
            Rows to classify.

        Returns
        -------
        tier : np.ndarray
            Shape ``(n,)`` tier of every row.
        values : np.ndarray
            Shape ``(n, n_cols)`` values for ordering rows of one tier.
        """

    def _current_direction(self) -> Any:
        comparator = _active_comparator()
        direction = getattr(comparator, "direction", None)
        return _unpassed_direction(self) if direction is None else direction

    def rank_objectives(self, values: np.ndarray) -> np.ndarray:
        """Return each row's rank under the comparator, ignoring constraints.

        Parameters
        ----------
        values : np.ndarray
            Shape ``(n, n_cols)`` values laid out like ``apply`` returns.

        Returns
        -------
        np.ndarray
            Shape ``(n,)`` integer ranks, with 0 the best row.
        """
        comparator = _active_comparator()
        if comparator is None:
            raise ConfigurationError(
                f"{_component_name(self)}.rank_objectives() is available only "
                "while a comparator applies the rule"
            )
        return comparator._rank_objective_values(values)

    def _criterion_key(self) -> tuple:
        """Return a hashable key of everything that affects this rule's result."""
        kind = type(self)
        if kind is FeasibilityFirst:
            return (kind, float(getattr(self, "eps_cv")))
        if kind is Penalty:
            return (kind, float(getattr(self, "weight")))
        if kind is StochasticRanking:
            return (
                kind,
                float(getattr(self, "pf")),
                getattr(self, "seed", None),
            )
        parameters = []
        for name, value in sorted(self.__dict__.items()):
            if name.startswith("__") or name in {
                "_written_parameters",
                "_standalone_rng_state",
                "_last_direction",
            }:
                continue
            parameters.append((name, _value_key(value, _objects=True)))
        return (kind, tuple(parameters))

    def set_params(self, /, **changes: Any) -> None:
        """Apply declared changes and remember the names written."""
        super().set_params(**changes)
        recorded = self.__dict__.get("_written_parameters", ())
        added = tuple(name for name in changes if name not in recorded)
        if added:
            self.__dict__["_written_parameters"] = (*recorded, *added)

    def _standalone_generator(self) -> np.random.Generator:
        """Return the generator an unbound direct or result call draws from."""
        seed = getattr(self, "seed", None)
        state = self.__dict__.get("_standalone_rng_state")
        if state is not None and state[0] == seed:
            return state[1]
        from saealib.execution._random_streams import _standalone_generator

        generator = _standalone_generator(seed)
        self.__dict__["_standalone_rng_state"] = (seed, generator)
        return generator


class _UnboundRuleProblem:
    """Problem facts a direct rule call has without a run's constraints."""

    __slots__ = ("_rule_name", "direction", "n_obj")

    def __init__(self, rule_name: str, direction: Any, n_obj: int) -> None:
        self._rule_name = rule_name
        self.direction = np.full(n_obj, -1.0) if direction is None else direction
        self.n_obj = n_obj

    @property
    def constraints(self) -> Any:
        raise ConfigurationError(
            f"{self._rule_name} is not bound to a run, so the problem's "
            "constraints are unavailable; call it through a run or a Result, "
            "or pass the problem explicitly"
        )


@contextmanager
def _rule_binding(
    rule: ConstraintRule, direction: Any, n_obj: int, problem: Any = None
) -> Generator[None]:
    """Make a rule usable for one direct call with its substitute problem."""
    from saealib.component._bindings import (
        _binding_of,
        _BindingStore,
        _bound_problem,
    )

    bound_problem = problem
    if bound_problem is None:
        bound_problem = _UnboundRuleProblem(_component_name(rule), direction, n_obj)
    binding = _binding_of(rule)
    if binding is not None:
        if binding.problem is not None:
            yield
            return
        with _bound_problem(rule, bound_problem):
            yield
        return
    store = _BindingStore()
    try:
        store.bind(
            rule,
            position=None,
            rng=rule._standalone_generator(),
            problem=bound_problem,
        )
        yield
    finally:
        store.close()


@runtime_parameters("eps_cv")
class FeasibilityFirst(ConstraintRule):
    """Compare feasible rows by their values first, then by violation.

    Parameters
    ----------
    eps_cv : float, optional
        Violation tolerance: a row is feasible when ``cv <= eps_cv``.
    """

    def __init__(self, eps_cv: float = 0.0) -> None:
        self.eps_cv = float(eps_cv)

    def apply(self, population: Population) -> tuple[np.ndarray, np.ndarray]:
        """Return the feasibility-first tier and objective values."""
        cv = np.asarray(population.get_array("cv"), dtype=float)
        f = population.get_array("f")
        return np.where(cv > self.eps_cv, cv, 0.0), f


def _rule_direction(rule: ConstraintRule, columns: int) -> np.ndarray:
    """Return the direction for ``columns`` objective values."""
    direction = rule.direction
    if direction is None:
        direction = rule.problem.direction
    if direction is None:
        return np.full(columns, -1.0, dtype=float)
    return np.asarray(direction, dtype=float)


@runtime_parameters("weight")
class Penalty(ConstraintRule):
    """Rank all rows together by objective value penalized by violation.

    Parameters
    ----------
    weight : float, optional
        Multiplier of the constraint violation added against the problem's
        direction, so infeasible rows rank worse for minimization and
        maximization.
    """

    def __init__(self, weight: float = 10.0) -> None:
        self.weight = float(weight)

    def apply(self, population: Population) -> tuple[np.ndarray, np.ndarray]:
        """Return one tier with the penalized objective values."""
        cv = np.asarray(population.get_array("cv"), dtype=float)
        f = np.asarray(population.get_array("f"), dtype=float)
        direction = np.sign(_rule_direction(self, f.shape[1]))
        penalty = np.zeros_like(cv) if self.weight == 0.0 else self.weight * cv
        values = f - penalty[:, None] * direction
        return np.zeros(len(cv), dtype=float), values


def _checked_pf(value: Any) -> float:
    """Return a valid stochastic-ranking probability."""
    pf_value = float(value)
    if not 0.0 <= pf_value <= 1.0:
        raise ConfigurationError(
            "comparator.constraint_rule.StochasticRanking pf must be in [0, 1]"
        )
    return pf_value


class StochasticRanking(ConstraintRule):
    """Stochastic ranking with probability ``pf`` of comparing objectives.

    Runs Runarsson and Yao's adjacent-swap ranking: two feasible rows are
    always compared by objective value; otherwise the pair is compared by
    objective value with probability ``pf`` and by violation with the remaining
    probability.  The resulting rank of each row is its tier.  Each application
    takes time proportional to the square of the number of rows (O(n**2)).

    Parameters
    ----------
    pf : float, optional
        Probability in ``[0, 1]`` of using objective values for a pair with an
        infeasible row.
    seed : int or None, optional
        Seed for the generator used when the rule is called directly or by
        ``Result`` without a bound run.  A bound run uses the run's stream.
    """

    def __init__(self, pf: float = 0.45, *, seed: int | None = None) -> None:
        self.pf = _checked_pf(pf)
        if seed is not None:
            self.seed = seed

    @updates("pf")
    def _set_pf(self, pf: float) -> None:
        """Write a checked probability."""
        self.pf = _checked_pf(pf)

    def apply(self, population: Population) -> tuple[np.ndarray, np.ndarray]:
        """Return final stochastic ranks as tiers and objective values."""
        cv = np.asarray(population.get_array("cv"), dtype=float)
        f = np.asarray(population.get_array("f"), dtype=float)
        n = len(cv)
        if n == 0:
            return np.empty(0, dtype=float), f
        ranks = self.rank_objectives(f)
        order = list(range(n))
        rng = self.rng
        for _ in range(n):
            swapped = False
            for index in range(n - 1):
                a = order[index]
                b = order[index + 1]
                by_objective = (cv[a] == 0.0 and cv[b] == 0.0) or rng.random() < self.pf
                should_swap = ranks[a] > ranks[b] if by_objective else cv[a] > cv[b]
                if should_swap:
                    order[index], order[index + 1] = b, a
                    swapped = True
            if not swapped:
                break
        tier = np.empty(n, dtype=float)
        tier[order] = np.arange(n, dtype=float)
        return tier, f
