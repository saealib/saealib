"""Which steps count for the values one component reads.

`_decide` is the only place that says it. The check before a run asks it with the
component tree, the role boundary with the positions the run bound, so both give the
same answer.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from saealib.component._transforms import _choose, _Chosen, _used_columns
from saealib.exceptions import ValidationError
from saealib.transform import (
    BoundsScaling,
    Scaling,
    Transform,
)

_NOT_APPLICABLE: Final = "transform_not_applicable"
_ENCODED_TEXT: Final = (
    "{steps} needs the bounds of the variables, but the component reads encoded "
    "variables, which have none. Transform inside the feature_encoder, or use "
    "RangeScaling() or StandardScaling()"
)
_NO_OBJECTIVE_TEXT: Final = (
    "does not learn objective values, so with_transform(f=...) cannot be applied to it"
)
_ROW_READERS: Final = ("training_set", "row_selector")
_READERS: Final = ("surrogate", "acquisition", "training_set", "row_selector")


@dataclass(frozen=True)
class _Part:
    """The transform of the variables, or of the objectives, one component reads.

    Attributes
    ----------
    chosen : _Chosen
        What the settings say.
    steps : tuple
        The steps that count, with the columns numbered as the component reads them.
    bounds : tuple of np.ndarray or None
        Bounds of variables that are not encoded.
    objectives : tuple of int
        Objectives of the problem behind the columns the component reads.
    default_counts : bool
        Whether a default is used here at all.
    refusal : str or None
        Why the setting cannot be used.
    """

    chosen: _Chosen
    steps: tuple[Any, ...] = ()
    bounds: tuple[np.ndarray, np.ndarray] | None = None
    objectives: tuple[int, ...] = ()
    default_counts: bool = True
    refusal: str | None = None

    def objective_steps(self, columns: int) -> tuple[Any, ...]:
        """Return the steps for targets with ``columns`` columns.

        Other targets than the objectives of the problem have none of the columns a
        setting from above names.
        """
        if columns == len(self.objectives) or self.chosen.own:
            return self.steps
        return tuple(step for step in self.chosen.steps if step.columns is None)


def _decide(
    component: Any,
    settings: Mapping[Any, Any],
    position: Any,
    owners: Iterable[Any],
    problem: Any,
    *,
    encoded: bool,
) -> dict[str, _Part]:
    """Return the part ``x`` and the part ``f``, each only if ``component`` reads it.

    ``owners`` are the components around it, the nearest first.
    """
    role = _reader_role(component)
    if role is None:
        return {}
    from saealib.surrogate.manager import SurrogateManager

    around: list[Any] = []
    manager = None
    for owner in owners:
        around.append(owner)
        if isinstance(owner, SurrogateManager):
            manager = owner
            break
    parts = {}
    if role not in _ROW_READERS or _measures_distances(component, manager):
        chosen = _choose(settings, position, component, "x")
        parts["x"] = _variables(chosen, problem, encoded)
    if role != "training_set":
        chosen = _choose(settings, position, component, "f")
        parts["f"] = _objectives(chosen, component, around, manager, problem)
    return parts


def _reader_role(component: Any) -> str | None:
    """Return the role ``component`` reads values in, unless a child reads them."""
    from saealib.component.roles import roles_of

    roles = {role.name for role in roles_of(type(component))}
    role = next((name for name in _READERS if name in roles), None)
    if role is None:
        return None
    if role == "row_selector":
        return role
    return None if _holds(component, role) else role


def _holds(component: Any, role: str) -> bool:
    """Return whether ``component`` holds a component of ``role``."""
    from saealib.component.base import Component
    from saealib.component.roles import roles_of

    open_values = list(vars(component).values())
    seen: set[int] = set()
    while open_values:
        value = open_values.pop()
        if isinstance(value, Component):
            if any(held.name == role for held in roles_of(type(value))):
                return True
        elif isinstance(value, (dict, list, tuple)) and id(value) not in seen:
            seen.add(id(value))
            open_values.extend(value.values() if isinstance(value, dict) else value)
    return False


def _read_bounds(
    problem: Any,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, str | None]:
    """Return the bounds of ``problem`` once, or why they cannot be used."""
    try:
        lb = problem.lb
        ub = problem.ub
    except Exception as error:
        return None, (
            "the bounds of the variables could not be read: "
            f"{type(error).__name__}: {error}"
        )
    if lb is None or ub is None:
        return None, (
            "the bounds of the variables are missing: lb and ub must be two "
            "one-dimensional vectors of equal length"
        )
    try:
        lower = np.asarray(lb, dtype=float)
        upper = np.asarray(ub, dtype=float)
    except Exception as error:
        return None, (
            "the bounds of the variables could not be read: "
            f"{type(error).__name__}: {error}"
        )
    if (
        lower.ndim != 1
        or upper.ndim != 1
        or lower.shape != upper.shape
        or not lower.size
    ):
        return None, (
            "the bounds of the variables must be two one-dimensional vectors "
            "of equal length"
        )
    try:
        dim = getattr(problem, "dim", None)
        if dim is None:
            dim = getattr(getattr(problem, "space", None), "dim", None)
        mismatch = dim is not None and lower.size != dim
    except Exception as error:
        return None, (
            "the bounds of the variables could not be read: "
            f"{type(error).__name__}: {error}"
        )
    if mismatch:
        return None, (
            "the bounds of the variables must have one entry per variable: "
            f"lb and ub have length {lower.size}, but the problem has {dim} variables"
        )
    return (lower, upper), None


def _variables(chosen: _Chosen, problem: Any, encoded: bool) -> _Part:
    if not encoded:
        bounds, reason = _read_bounds(problem)
        if bounds is not None:
            return _Part(chosen, chosen.steps, bounds)
        steps = chosen.steps if chosen.explicit else ()
        refusal = reason if _uses_bounds(steps) else None
        return _Part(chosen, steps, default_counts=False, refusal=refusal)
    steps = chosen.steps if chosen.explicit else ()
    refusal = _ENCODED_TEXT.format(steps=_text(steps)) if _uses_bounds(steps) else None
    return _Part(chosen, steps, default_counts=False, refusal=refusal)


def _objectives(
    chosen: _Chosen, component: Any, around: list[Any], manager: Any, problem: Any
) -> _Part:
    from saealib.surrogate.base import ComparisonSurrogate

    if isinstance(component, ComparisonSurrogate):
        refused = chosen.source == "own setting" and chosen.steps
        return _Part(
            chosen,
            default_counts=False,
            refusal=_NO_OBJECTIVE_TEXT if refused else None,
        )
    count = int(getattr(problem, "n_obj", 1))
    objectives = tuple(range(count))
    known = True
    targeted = manager is not None and (
        getattr(manager, "_target_declarations", None) is not None
    )
    if manager is not None:
        from saealib.surrogate.training_set import _uses_bundled_objective_kind

        if _learned_kind(manager) != "objective":
            if targeted:
                explicit = any(step.columns is not None for step in chosen.steps)
                refused = chosen.source == "own setting" and explicit
                if refused:
                    return _Part(
                        chosen,
                        default_counts=False,
                        refusal=_NO_OBJECTIVE_TEXT,
                    )
            else:
                refused = chosen.source == "own setting" and chosen.steps
                return _Part(
                    chosen,
                    default_counts=False,
                    refusal=_NO_OBJECTIVE_TEXT if refused else None,
                )
        training_set = getattr(manager, "training_set", None)
        known = targeted or (
            training_set is not None and _uses_bundled_objective_kind(training_set)
        )
    child = component
    for owner in around:
        name = getattr(type(owner), "_one_child_per_objective", None)
        if name is not None:
            places = [i for i, c in enumerate(getattr(owner, name)) if c is child]
            objectives = tuple(places[:1])
        child = owner
    try:
        if not chosen.own:
            for step in chosen.steps:
                _used_columns(step, count)
        elif known:
            limit = count if targeted else len(objectives)
            for step in chosen.steps:
                _used_columns(step, limit)
    except ValidationError as error:
        return _Part(chosen, chosen.steps, objectives=objectives, refusal=str(error))
    if targeted:
        steps = chosen.steps
    else:
        steps = chosen.steps if chosen.own else _renumbered(chosen.steps, objectives)
    return _Part(chosen, steps, objectives=objectives)


def _renumbered(steps: tuple[Any, ...], objectives: tuple[int, ...]) -> tuple[Any, ...]:
    """Return the steps for ``objectives``, with columns counted among them."""
    found = []
    for step in steps:
        if step.columns is not None:
            places = [objectives.index(c) for c in step.columns if c in objectives]
            if not places:
                continue
            step = copy.copy(step)
            step.columns = tuple(places)
        found.append(step)
    return tuple(found)


def _measures_distances(training_set: Any, manager: Any) -> bool:
    """Return whether distances between the rows of ``training_set`` are used.

    Apart from the nearest-neighbour sets, only the accuracy of a local model does:
    it leaves out the row nearest to the candidate, unless rows are objective values.
    """
    from saealib.surrogate.manager import LocalSurrogateManager
    from saealib.surrogate.training_set import (
        KNNConstraintObjectiveSet,
        KNNObjectiveSet,
    )

    selects_all = getattr(training_set, "selects_all", None)
    if selects_all is not None:
        return not selects_all
    if isinstance(training_set, (KNNObjectiveSet, KNNConstraintObjectiveSet)):
        return True
    return (
        isinstance(manager, LocalSurrogateManager)
        and manager.accuracy_evaluator is not None
        and _learned_kind(manager) != "objective"
    )


def _learned_kind(manager: Any) -> str | None:
    """Return what the surrogates of ``manager`` are trained on, if it tells."""
    from saealib.surrogate.training_set import _target_kind_of

    training_set = getattr(manager, "training_set", None)
    if training_set is not None:
        return _target_kind_of(training_set)
    return manager._channel_kind()


def _needs_rows(steps: tuple[Any, ...]) -> bool:
    return any(
        isinstance(step, Scaling) and not isinstance(step, BoundsScaling)
        for step in steps
    )


def _uses_bounds(steps: tuple[Any, ...]) -> bool:
    return any(isinstance(step, (BoundsScaling, Transform)) for step in steps)


def _text(steps: tuple[Any, ...]) -> str:
    return ", ".join(map(repr, steps)) if steps else "none"
