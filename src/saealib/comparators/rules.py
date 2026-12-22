"""Constraint rules decide the tier and values a comparator ranks."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib.component.base import Component
from saealib.component.parameters import runtime_parameters
from saealib.exceptions import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Generator

    from saealib.comparators.comparators import Comparator
    from saealib.population import Population

__all__ = ["ConstraintRule", "FeasibilityFirst"]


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


def _value_key(value: Any) -> Any:
    """Return a hashable value-based key for a rule parameter."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return (type(value).__name__, value)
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
                    (_value_key(key), _value_key(item)) for key, item in value.items()
                )
            ),
        )
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_value_key(item) for item in value))
    if isinstance(value, Component):
        return ("component", type(value).__name__, id(value))
    try:
        hash(value)
    except TypeError:
        return ("object", type(value).__name__, id(value))
    return (type(value).__name__, value)


class ConstraintRule(Component):
    """Decide which rows come first and by which values they are compared."""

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
                f"{type(self).__name__}.rank_objectives() is available only "
                "while a comparator applies the rule"
            )
        return comparator._rank_objective_values(values)

    def _criterion_key(self) -> tuple:
        """Return a hashable key of everything that affects this rule's result."""
        parameters = []
        for name, value in sorted(self.__dict__.items()):
            if name.startswith("__") or name == "_written_parameters":
                continue
            parameters.append((name, _value_key(value)))
        return (type(self).__name__, tuple(parameters))

    def set_params(self, /, **changes: Any) -> None:
        """Apply declared changes and remember the names written."""
        super().set_params(**changes)
        recorded = self.__dict__.get("_written_parameters", ())
        added = tuple(name for name in changes if name not in recorded)
        if added:
            self.__dict__["_written_parameters"] = (*recorded, *added)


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

    def _criterion_key(self) -> tuple:
        return (type(self).__name__, float(self.eps_cv))
