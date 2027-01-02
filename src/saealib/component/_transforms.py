"""The transform a component is given, and its steps applied to rows."""

from __future__ import annotations

import copy
import types
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Final

import numpy as np

from saealib._component_names import _component_name
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.transform import (
    BoundsScaling,
    Scaling,
    _Step,
)

_KEY: Final = "_transform_setting"
_ABOVE: Final = None
_CLASS_NAMESPACE: Final = type.__dict__["__dict__"]
_CLASS_MRO: Final = type.__dict__["__mro__"]
_GETSET_DESCRIPTOR: Final = types.GetSetDescriptorType
_NOT_FOUND: Final = object()
_DEFAULT: Final[dict[str, tuple[Any, ...]]] = {
    "x": (BoundsScaling(),),
    "f": (),
}


class _Unset:
    def __repr__(self) -> str:
        return "<not set>"

    def __reduce__(self) -> str:
        return "_UNSET"


_UNSET: Final = _Unset()


@dataclass(frozen=True)
class _Setting:
    """What one component states; ``()`` keeps the units of the problem."""

    x: Any = _UNSET
    f: Any = _UNSET


def _as_steps(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def _steps_of(value: Any, name: str) -> tuple[Any, ...]:
    """Return ``value`` as independent steps, or refuse it."""
    steps = _as_steps(value)
    for step in steps:
        if not isinstance(step, _Step):
            hint = " (call the class)" if isinstance(step, type) else ""
            raise ValidationError(
                f"{name} "
                f"takes None, one step such as transform.BoundsScaling(), or a list of "
                f"steps, got {step!r}{hint}"
            )
        if name == "f" and not isinstance(step, Scaling):
            raise ValidationError(
                f"f takes only steps that subtract and divide, got "
                f"{_component_name(step)}: a predicted mean and standard deviation "
                "cannot be changed back exactly. Return the transformed objective "
                "from the objective function instead."
            )
        if name == "f" and isinstance(step, BoundsScaling):
            raise ValidationError(
                "f does not take transform.BoundsScaling: objectives have no "
                "bounds. Use transform.RangeScaling() or "
                "transform.StandardScaling()."
            )
    return copy.deepcopy(steps)


def _check_default(cls: type) -> None:
    """Refuse a class whose ``default_transform`` cannot be used."""
    declared = cls.__dict__.get("default_transform", {})
    if not isinstance(declared, Mapping) or not set(declared) <= {"x", "f"}:
        raise ConfigurationError(
            f"{_component_name(cls)}.default_transform "
            f"must be a dict with the keys 'x' "
            f"and 'f', such as {{'f': transform.StandardScaling()}}, got {declared!r}"
        )
    for name, value in declared.items():
        _steps_of(value, name)


def _own_setting(component: Any) -> _Setting | None:
    """Return what ``with_transform`` stored on ``component``."""
    return getattr(component, "__dict__", {}).get(_KEY)


def _given_steps(setting: _Setting) -> dict[str, tuple[Any, ...]]:
    """Return the parts of ``setting`` that are set."""
    return {
        name: getattr(setting, name)
        for name in ("x", "f")
        if getattr(setting, name) is not _UNSET
    }


_DICT_ENTRIES: weakref.WeakKeyDictionary[type, Any] = weakref.WeakKeyDictionary()
_NOT_CACHED: Final = object()
_NO_DICT: Final = object()


def _namespace_dict_entry(declared_in: type) -> Any:
    """Return the ``__dict__`` entry in a class namespace, or ``_NOT_FOUND``."""
    namespace = _CLASS_NAMESPACE.__get__(declared_in)
    return namespace.get("__dict__", _NOT_FOUND)


def _dict_entry(cls: type) -> Any:
    """Return the cached ``__dict__`` descriptor of a class, or ``None``."""
    cached = _DICT_ENTRIES.get(cls, _NOT_CACHED)
    if cached is _NO_DICT:
        return None
    if cached is not _NOT_CACHED:
        declared_in = cached()
        if declared_in is not None:
            entry = _namespace_dict_entry(declared_in)
            if entry is not _NOT_FOUND and type(entry) is _GETSET_DESCRIPTOR:
                return declared_in, entry
    found = None
    for declared_in in _CLASS_MRO.__get__(cls):
        entry = _namespace_dict_entry(declared_in)
        if entry is _NOT_FOUND:
            continue
        if type(entry) is _GETSET_DESCRIPTOR:
            found = (declared_in, entry)
        break
    _DICT_ENTRIES[cls] = _NO_DICT if found is None else weakref.ref(found[0])
    return found


def _instance_dictionary(component: Any) -> dict[str, Any] | None:
    """Return the instance dictionary without running a component hook."""
    found = _dict_entry(type(component))
    if found is None:
        return None
    declared_in, entry = found
    try:
        held = entry.__get__(component, declared_in)
    except AttributeError:
        return None
    return held if type(held) is dict else None


def _invalidate_default_owner(component: Any, name: str | None = None) -> None:
    """Invalidate a default-origin token after a component setting changes."""
    if name is not None and (name.startswith("_") or name == "last_accuracy"):
        return
    held = _instance_dictionary(component)
    if held is None:
        return
    if name == "targets":
        from saealib.surrogate._manager import _DEFAULT_TARGETS_MARKER

        held.pop(_DEFAULT_TARGETS_MARKER, None)
    token = held.get("_default_owner_marker")
    if token is None:
        return
    from saealib.surrogate._manager import (
        _DEFAULT_MANAGER_MARKER,
        _DEFAULT_OWNER_MARKER,
        _DefaultManagerToken,
    )

    if not isinstance(token, _DefaultManagerToken):
        return
    if _DEFAULT_MANAGER_MARKER in held:
        if name == "surrogate":
            return
        held.pop(_DEFAULT_MANAGER_MARKER, None)
        held.pop(_DEFAULT_OWNER_MARKER, None)
        return
    token.active = False


def _store_setting(component: Any, setting: _Setting | None) -> None:
    held = component.__dict__
    _invalidate_default_owner(component)
    if setting is None:
        held.pop(_KEY, None)
    else:
        held[_KEY] = setting


def _set_transform(component: Any, given: Mapping[str, Any]) -> None:
    """Merge the parts of ``given`` that are set into the setting."""
    changes = {
        name: _steps_of(value, name)
        for name, value in given.items()
        if value is not _UNSET
    }
    _store_setting(component, replace(_own_setting(component) or _Setting(), **changes))


@dataclass(frozen=True)
class _Chosen:
    """The steps in effect for one component and who chose them."""

    steps: tuple[Any, ...]
    source: str

    @property
    def explicit(self) -> bool:
        return self.source not in ("class default", "default")

    @property
    def own(self) -> bool:
        """Whether the component or its class says it, not a place above."""
        return self.source in ("own setting", "class default")


def _choose(
    settings: Mapping[Any, _Setting], position: Any, component: Any, name: str
) -> _Chosen:
    """Return the steps of the nearest setting, else the default ones.

    ``settings`` holds the setting of each position that has one.
    """
    held = _nearest_setting(settings, position, name) if settings else None
    if held is not None:
        return held
    declared = type(component).default_transform
    if name in declared:
        return _Chosen(_as_steps(declared[name]), "class default")
    return _Chosen(_DEFAULT[name], "default")


def _nearest_setting(
    settings: Mapping[Any, _Setting], position: Any, name: str
) -> _Chosen | None:
    """Return what the nearest setting at or above ``position`` says."""
    parts = () if position is None else position.parts
    for length in range(len(parts), -1, -1):
        place = Position(*parts[:length])
        setting = settings.get(place)
        if setting is not None and getattr(setting, name) is not _UNSET:
            own = length == len(parts)
            where = str(place) if length else "Optimizer"
            return _Chosen(
                getattr(setting, name), "own setting" if own else f"set on {where}"
            )
    above = settings.get(_ABOVE)
    if above is not None and getattr(above, name) is not _UNSET:
        return _Chosen(getattr(above, name), "set above the copy")
    return None


def _setting_above_copy(
    settings: Mapping[Any, _Setting], position: Any
) -> dict[Any, _Setting]:
    """Return what a copy of the optimization at ``position`` inherits."""
    found = {name: _nearest_setting(settings, position, name) for name in ("x", "f")}
    return {
        _ABOVE: _Setting(
            **{name: held.steps for name, held in found.items() if held is not None}
        )
    }


class _Fitted:
    """Steps with their measured shifts and widths."""

    def __init__(
        self,
        steps: tuple[Any, ...],
        rows: np.ndarray | None,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        columns: int,
    ) -> None:
        self.columns = columns
        self.maps: list[Any] = []
        for step in steps:
            used = _used_columns(step, columns)
            if isinstance(step, Scaling):
                part = np.empty((0, len(used))) if rows is None else rows[:, used]
                limits = None if bounds is None else tuple(b[used] for b in bounds)
                shift, width = _checked_fit(step, part, limits, len(used))
                full_shift, full_width = np.zeros(columns), np.ones(columns)
                full_shift[used], full_width[used] = shift, width
                self.maps.append((full_shift, full_width))
            else:
                self.maps.append((step, used))
            if rows is not None:
                rows = self._one(self.maps[-1], rows)
            if bounds is not None:
                ends = [self._one(self.maps[-1], b[None, :])[0] for b in bounds]
                bounds = np.minimum(*ends), np.maximum(*ends)

    @staticmethod
    def _one(step: Any, values: np.ndarray) -> np.ndarray:
        first, second = step
        if isinstance(first, np.ndarray):
            return (values - first) / second
        out = np.array(values, dtype=float)
        changed = np.asarray(first.apply(out[:, second]), dtype=float)
        if changed.shape != (len(out), len(second)):
            raise ValidationError(
                f"{_component_name(first)}.apply() returned shape {changed.shape}, "
                f"expected {(len(out), len(second))}"
            )
        before = out[:, second]
        bad = np.isfinite(before) & ~np.isfinite(changed)
        bad |= np.isnan(changed) & ~np.isnan(before)
        if bad.any():
            row, column = np.argwhere(bad)[0]
            raise ValidationError(
                f"{_component_name(first)} has no finite value for "
                f"{out[row, second[column]]:g} in column {second[column]}"
            )
        out[:, second] = changed
        return out

    def forward(self, values: np.ndarray) -> np.ndarray:
        """Return ``values`` transformed; paired columns are transformed alike."""
        values = np.asarray(values, dtype=float)
        rows = values.reshape(1, -1) if values.ndim == 1 else values
        pairs = rows.shape[1] == 2 * self.columns
        if pairs:
            rows = rows.reshape(-1, self.columns)
        elif rows.shape[1] != self.columns:
            raise ValidationError(
                f"the transform was measured on {self.columns} columns, but the "
                f"values have {rows.shape[1]}. Use with_transform(x=None) for a "
                "component whose columns are not the variables."
            )
        for step in self.maps:
            rows = self._one(step, rows)
        return rows.reshape(values.shape)

    @cached_property
    def shift_and_width(self) -> tuple[np.ndarray, np.ndarray]:
        """Return one shift and width that equal all steps, for scalings only."""
        shift, width = np.zeros(self.columns), np.ones(self.columns)
        for later_shift, later_width in self.maps:
            shift, width = shift + width * later_shift, width * later_width
        return shift, width


def _used_columns(step: Any, columns: int) -> np.ndarray:
    if step.columns is None:
        return np.arange(columns)
    used = np.asarray(step.columns)
    if used.size and (
        used.dtype.kind not in "iu"
        or used.min() < 0
        or used.max() >= columns
        or len(set(used.tolist())) != len(used)
    ):
        raise ValidationError(
            f"{_component_name(step)}(columns={step.columns}) does not fit "
            f"{columns} columns, which are numbered from 0"
        )
    return used.astype(int)


def _checked_fit(
    step: Any, values: np.ndarray, bounds: Any, columns: int
) -> tuple[np.ndarray, np.ndarray]:
    shift, width = (np.asarray(v, dtype=float) for v in step.fit(values, bounds))
    if (
        shift.shape != (columns,)
        or width.shape != (columns,)
        or not (np.isfinite(shift).all() and np.isfinite(width).all())
        or (width < 0).any()
    ):
        raise ValidationError(
            f"{_component_name(step)}.fit() must return two finite arrays of shape "
            f"({columns},), the second without a negative value"
        )
    return shift, np.where(width > 0, width, 1.0)
