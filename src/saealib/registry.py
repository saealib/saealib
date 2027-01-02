"""Registry: name -> class resolution and recursive construction from specs.

A "spec" is one of:

- a live instance, returned unchanged
- a string ``"Name"``, resolved via the registry (or as a dotted import path
  ``"module.submodule.ClassName"`` if not registered) and instantiated with
  no arguments
- a mapping ``{"type": "Name", "params": {...}}``, resolved the same way and
  instantiated with ``params``. If ``params`` is a dict, it is passed as
  keyword arguments (``cls(**params)``); if it is a list, as positional
  arguments (``cls(*params)``), for constructors taking ``*args``. Values
  that are themselves specs are built recursively first.
- a mapping ``{"callable": "module.submodule.function_name"}``, resolved via
  the registry (or dotted import path) to the function/builtin itself,
  without calling it.

``to_spec()`` is the reverse operation. A component uses the live value of a
same-named attribute when one exists and otherwise the arguments recorded at
its construction, including arguments stored under a different attribute; a
component without a construction record is refused. Other objects serialize by
reflecting their constructor signature and reading same-named attributes.
Classes that inherit ``object.__init__`` have no constructor parameters and
serialize with empty ``params``. A ``*args``
parameter is a params list; a ``**kwargs`` parameter's same-named mapping
attribute is merged into ``params`` key by key. A plain dictionary with a
spec key is written as ``{"type": "$literal", "value": mapping}`` so it is
rebuilt as data, and ``build()`` still reads the unwrapped form in existing
presets. A class opts out of this generic serialization by exposing a
``_registry_spec`` attribute (a spec, or ``None`` if it cannot be serialized)
which ``to_spec()`` uses directly instead.

Built-in components use their public module-qualified names, such as
``algorithm.GA``, ``crossover.BLXAlpha`` or ``surrogate.manager.Local``.  The
module of a built-in name is imported on first lookup, so every built-in name
resolves in a fresh process without importing optional dependencies.

Custom components keep the default class name as their registry name, which
lets them be referenced from preset YAML files:

>>> from saealib import register
>>> from saealib.surrogate.base import Surrogate
>>>
>>> @register()
... class MyCustomSurrogate(Surrogate):
...     ...

Once registered, ``"MyCustomSurrogate"`` (or ``{"type": "MyCustomSurrogate",
"params": {...}}``) resolves via :func:`get`/:func:`build` exactly like a
bundled component, including inside a preset loaded for an optimizer.
"""

from __future__ import annotations

import importlib
import inspect
import math
from collections.abc import Callable, Mapping
from typing import Any, Protocol, TypeVar, cast

import numpy as np

from saealib._annotations import signature
from saealib._component_names import _class_path, _component_name, _object_path
from saealib._migration import _old_registered_guidance, _old_registered_replacement
from saealib.component._direction import _Directed
from saealib.component._transforms import _given_steps, _own_setting
from saealib.component.base import _RESERVED_DESCRIPTORS, Component
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.transform import (
    BoundsScaling,
    Log,
    RangeScaling,
    StandardScaling,
)

_REGISTRY: dict[str, Any] = {}

_BUILTIN_REGISTRY: dict[str, str] = {
    "acquisition.BatchExpectedImprovement": "saealib.acquisition",
    "acquisition.CORSDistance": "saealib.acquisition",
    "acquisition.MeanPrediction": "saealib.acquisition",
    "acquisition.WinRate": "saealib.acquisition",
    "algorithm.DE": "saealib.algorithm",
    "algorithm.EnsembleDE": "saealib.algorithm",
    "algorithm.GA": "saealib.algorithm",
    "algorithm.GDE3": "saealib.algorithm",
    "algorithm.PSO": "saealib.algorithm",
    "algorithm.de.BestBase": "saealib.algorithm.de",
    "algorithm.de.CoDEAllocation": "saealib.algorithm.de",
    "algorithm.de.CoDEControl": "saealib.algorithm.de",
    "algorithm.de.CurrentToBestBase": "saealib.algorithm.de",
    "algorithm.de.CurrentToPBestBase": "saealib.algorithm.de",
    "algorithm.de.CurrentToRandomBase": "saealib.algorithm.de",
    "algorithm.de.DominanceReplacement": "saealib.algorithm.de",
    "algorithm.de.JADEControl": "saealib.algorithm.de",
    "algorithm.de.JDEControl": "saealib.algorithm.de",
    "algorithm.de.MidpointToParentMutantRepair": "saealib.algorithm.de",
    "algorithm.de.OneToOneReplacement": "saealib.algorithm.de",
    "algorithm.de.RandomBase": "saealib.algorithm.de",
    "algorithm.de.RandomToBestBase": "saealib.algorithm.de",
    "algorithm.de.SHADEControl": "saealib.algorithm.de",
    "algorithm.de.SaDEControl": "saealib.algorithm.de",
    "algorithm.de.SaDEAllocation": "saealib.algorithm.de",
    "algorithm.de.Variant": "saealib.algorithm.de",
    "crossover.BLXAlpha": "saealib.crossover",
    "crossover.Binomial": "saealib.crossover",
    "crossover.Exponential": "saealib.crossover",
    "crossover.NoCrossover": "saealib.crossover",
    "crossover.Order": "saealib.crossover",
    "evaluation_planner.EvaluateAll": "saealib.evaluation_planner",
    "evaluation_planner.Fidelity": "saealib.evaluation_planner",
    "evaluation_planner.FidelityPromotion": "saealib.evaluation_planner",
    "evaluation_planner.Ratio": "saealib.evaluation_planner",
    "evaluation_planner.Repeated": "saealib.evaluation_planner",
    "evaluation_planner.TopK": "saealib.evaluation_planner",
    "execution.Islands": "saealib.execution",
    "execution.optimizer.Optimizer": "saealib.execution.optimizer",
    "feedback.ComparatorWorstFallback": "saealib.feedback",
    "feedback.Mixed": "saealib.feedback",
    "feedback.NoFeedback": "saealib.feedback",
    "feedback.Predicted": "saealib.feedback",
    "feedback.TrueOnly": "saealib.feedback",
    "mutation.Sequence": "saealib.mutation",
    "mutation.Swap": "saealib.mutation",
    "mutation.Uniform": "saealib.mutation",
    "parent_selection.Sequential": "saealib.parent_selection",
    "problem.ViolationAggregator": "saealib.problem",
    "repair.BoundReflect": "saealib.repair",
    "repair.BoundReinit": "saealib.repair",
    "repair.Gradient": "saealib.repair",
    "strategy.Direct": "saealib.strategy",
    "strategy.GenerationBased": "saealib.strategy",
    "strategy.IndividualBased": "saealib.strategy",
    "strategy.PreSelection": "saealib.strategy",
    "strategy.SteadyState": "saealib.strategy",
    "surrogate.RBF": "saealib.surrogate",
    "surrogate.fit_scope.PerCandidate": "saealib.surrogate.fit_scope",
    "surrogate.fit_scope.Shared": "saealib.surrogate.fit_scope",
    "surrogate.manager.Local": "saealib.surrogate.manager",
    "surrogate.manager.Single": "saealib.surrogate.manager",
    "surrogate.rbf_kernel.Cubic": "saealib.surrogate.rbf_kernel",
    "surrogate.rbf_kernel.Gaussian": "saealib.surrogate.rbf_kernel",
    "surrogate.rbf_kernel.Linear": "saealib.surrogate.rbf_kernel",
    "surrogate.rbf_kernel.Matern": "saealib.surrogate.rbf_kernel",
    "surrogate.rbf_kernel.Multiquadric": "saealib.surrogate.rbf_kernel",
    "surrogate.rbf_kernel.ThinPlateSpline": "saealib.surrogate.rbf_kernel",
    "surrogate.rows.AllRows": "saealib.surrogate.rows",
    "surrogate.rows.Nearest": "saealib.surrogate.rows",
    "surrogate.rows.PopulationRows": "saealib.surrogate.rows",
    "surrogate.training_set.F": "saealib.surrogate.training_set",
    "surrogate.training_set.G": "saealib.surrogate.training_set",
    "surrogate.training_set.KNNObjective": "saealib.surrogate.training_set",
    "survivor_selection.Truncation": "saealib.survivor_selection",
    "termination.Termination": "saealib.termination",
    "termination.f_target": "saealib.termination",
    "termination.max_fe": "saealib.termination",
    "termination.max_gen": "saealib.termination",
    "termination.max_steps": "saealib.termination",
    "termination.stalled": "saealib.termination",
    "transform.BoundsScaling": "saealib.transform",
    "transform.Log": "saealib.transform",
    "transform.RangeScaling": "saealib.transform",
    "transform.StandardScaling": "saealib.transform",
}


def _registered_names() -> list[str]:
    return sorted(set(_REGISTRY) | set(_BUILTIN_REGISTRY))


def _builtin_origin(key: str) -> tuple[str, str]:
    module_path = _BUILTIN_REGISTRY[key]
    return module_path, key.rpartition(".")[2]


class _Named(Protocol):
    __name__: str


T = TypeVar("T", bound=_Named)


def _origin(target: Any) -> tuple[str, str]:
    """Return where a class or function is defined."""
    qualname = str(getattr(target, "__qualname__", target.__name__))
    if isinstance(target, type):
        module = type.__dict__["__module__"].__get__(target, type)
    else:
        module = getattr(target, "__module__", "")
    return (module if isinstance(module, str) else ""), qualname


def register(name: str | None = None) -> Callable[[T], T]:
    """Register a class or function under ``name`` (default ``cls.__name__``).

    Use this to make a custom ``Algorithm``/``Surrogate``/etc. subclass
    resolvable by name from a preset YAML file, the same way bundled
    components are:

    >>> from saealib import register
    >>> from saealib.surrogate.base import Surrogate
    >>>
    >>> @register()
    ... class MyCustomSurrogate(Surrogate):
    ...     ...

    ``MyCustomSurrogate`` can now be referenced as ``"MyCustomSurrogate"`` or
    ``{"type": "MyCustomSurrogate", "params": {...}}`` anywhere a spec is
    accepted, e.g. in a preset consumed by an optimizer.

    A name that another class or function holds is refused with
    :class:`~saealib.exceptions.ValidationError`.  Defining the same class
    again, as re-running a notebook cell does, replaces the earlier definition.
    Built-in registry names are public module-qualified names and are reserved
    for the built-in target.
    """

    def _decorator(cls: T) -> T:
        key = name or cls.__name__
        old_replacement = _old_registered_replacement(key)
        if old_replacement is not None:
            raise ValidationError(
                f"the name {key!r} is already registered for "
                f"{old_replacement.removeprefix('saealib.')}; register "
                f"{_component_name(cls)} under another name with "
                "register(name=...)"
            )
        held = _REGISTRY.get(key)
        if held is not None and held is not cls and _origin(held) != _origin(cls):
            raise ValidationError(
                f"the name {key!r} is already registered for "
                f"{_component_name(held)}; register "
                f"{_component_name(cls)} under another name with "
                "register(name=...)"
            )
        if held is None and key in _BUILTIN_REGISTRY:
            _module_path, attr_name = _builtin_origin(key)
            origin = _origin(cls)
            if origin[0].startswith("saealib.") and origin[1] == attr_name:
                _REGISTRY[key] = cls
                return cls
            raise ValidationError(
                f"the name {key!r} is already registered for "
                f"{key}; register "
                f"{_component_name(cls)} under another name with register(name=...)"
            )
        _REGISTRY[key] = cls
        return cls

    return _decorator


for _key, _step in (
    ("transform.BoundsScaling", BoundsScaling),
    ("transform.Log", Log),
    ("transform.RangeScaling", RangeScaling),
    ("transform.StandardScaling", StandardScaling),
):
    register(_key)(_step)


def _builtin_target(name: str) -> Any:
    module_path, attr_name = _builtin_origin(name)
    try:
        module = importlib.import_module(module_path)
        target = getattr(module, attr_name)
    except (ImportError, AttributeError) as error:
        raise ValidationError(f"Cannot resolve {name!r}: {error}") from error
    registered = _REGISTRY.get(name)
    if registered is None:
        _REGISTRY[name] = target
    elif registered is not target:
        raise ValidationError(
            f"the name {name!r} is already registered for "
            f"{_component_name(registered)}; register "
            f"{_component_name(target)} under another name with "
            "register(name=...)"
        )
    return target


def get(name: str) -> Any:
    """Resolve ``name`` via the registry, a built-in name, or a dotted path."""
    if name in _REGISTRY:
        return _REGISTRY[name]
    if name in _BUILTIN_REGISTRY:
        return _builtin_target(name)
    if "." in name:
        module_path, _, cls_name = name.rpartition(".")
        try:
            module = importlib.import_module(module_path)
            return getattr(module, cls_name)
        except (ImportError, AttributeError) as e:
            raise ValidationError(f"Cannot resolve {name!r}: {e}") from e
    guidance = _old_registered_guidance(name)
    if guidance is not None:
        raise ValidationError(
            f"Unknown name: {name!r}. {name!r} has been renamed; {guidance}. "
            f"Registered names: {_registered_names()}"
        )
    raise ValidationError(
        f"Unknown name: {name!r}. Registered names: {_registered_names()}"
    )


_LITERAL_DICT_TYPE = "$literal"
_LITERAL_DICT_VALUE_KEY = "value"
_LITERAL_DICT_KEYS = frozenset({"type", "callable"})


def _is_spec(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and "type" in value
        and _literal_dict_payload(value) is None
    )


def _is_callable_ref(value: Any) -> bool:
    return isinstance(value, dict) and "callable" in value and "type" not in value


def _literal_dict_payload(value: Any) -> dict[str, Any] | None:
    if (
        isinstance(value, dict)
        and set(value) == {"type", _LITERAL_DICT_VALUE_KEY}
        and value["type"] == _LITERAL_DICT_TYPE
        and isinstance(value[_LITERAL_DICT_VALUE_KEY], dict)
    ):
        return value[_LITERAL_DICT_VALUE_KEY]
    return None


def _contains_literal_dict(value: Any) -> bool:
    if _literal_dict_payload(value) is not None:
        return True
    if isinstance(value, Mapping):
        return any(_contains_literal_dict(item) for item in value.values())
    if isinstance(value, list | tuple):
        return any(_contains_literal_dict(item) for item in value)
    return False


def _build_value(value: Any) -> Any:
    payload = _literal_dict_payload(value)
    if payload is not None:
        return {key: _build_value(item) for key, item in payload.items()}
    if _is_callable_ref(value) or _is_spec(value):
        return build(value)
    if isinstance(value, list):
        return [_build_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_build_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _build_value(item) for key, item in value.items()}
    return value


_DEFAULT_MANAGER_METADATA = "_default_surrogate_manager"
_DEFAULT_TARGETS_METADATA = "_default_surrogate_targets"


def _with_default_manager_metadata(
    spec: dict[str, Any],
    *,
    default: bool = True,
    targets: bool = False,
) -> dict[str, Any]:
    """Return ``spec`` marked with framework-default manager metadata."""
    metadata: dict[str, Any] = {}
    if default:
        metadata[_DEFAULT_MANAGER_METADATA] = True
    if targets:
        metadata[_DEFAULT_TARGETS_METADATA] = True
    marked = dict(spec)
    marked["_registry_stage_metadata"] = metadata
    return marked


def _restore_metadata(result: Any, metadata: Any, type_name: str) -> Any:
    if metadata is None:
        return result
    for name, value in metadata.items():
        try:
            setattr(result, name, value)
        except Exception as exc:
            raise ValidationError(
                f"Cannot restore {name!r} metadata for {type_name!r}: {exc}"
            ) from exc
    return result


def _construct_from_params(cls: Any, type_name: str, params: Any) -> Any:
    """Restore one spec's arguments and construct its class from them."""
    if isinstance(params, list):
        args = [_build_value(v) for v in params]
        try:
            return cls(*args)
        except TypeError as e:
            raise ValidationError(f"Cannot construct {type_name!r}: {e}") from e
    built_params = {k: _build_value(v) for k, v in params.items()}
    try:
        return cls(**built_params)
    except TypeError as e:
        raise ValidationError(f"Cannot construct {type_name!r}: {e}") from e


def build(spec: Any) -> Any:
    """Recursively construct an object from a spec; non-spec values pass through.

    A ``{"callable": "dotted.path"}`` node resolves to the referenced
    function/builtin itself, without calling it.
    """
    payload = _literal_dict_payload(spec)
    if payload is not None:
        return {key: _build_value(item) for key, item in payload.items()}
    if _is_callable_ref(spec):
        return get(spec["callable"])
    if isinstance(spec, str):
        return get(spec)()
    if _is_spec(spec):
        type_name = spec["type"]
        cls = get(type_name)
        params = spec.get("params", {})
        metadata = spec.get("_registry_stage_metadata")
        result = _construct_from_params(cls, type_name, params)
        restore = metadata
        marked = False
        marked_targets = False
        if isinstance(metadata, Mapping):
            restore = dict(metadata)
            marked = restore.pop(_DEFAULT_MANAGER_METADATA, False) is True
            marked_targets = restore.pop(_DEFAULT_TARGETS_METADATA, False) is True
        result = _with_built_setting(
            _restore_metadata(result, restore, type_name), spec
        )
        if marked:
            from saealib.surrogate._manager import (
                _mark_default_manager,
                _matches_default_manager_settings,
            )

            if _matches_default_manager_settings(result):
                _mark_default_manager(result)
        if marked_targets:
            from saealib.surrogate._manager import (
                _mark_library_targets,
                _matches_library_targets,
            )

            if _matches_library_targets(result):
                _mark_library_targets(result)
        return result
    if isinstance(spec, (list, tuple, dict)):
        return _build_value(spec)
    return spec


def _dotted_path(obj: Any) -> str:
    return _object_path(obj)


def _find_registered_name(cls: Any) -> str | None:
    for name, registered_cls in _REGISTRY.items():
        if registered_cls is cls:
            return name
    return None


def _path_text(path: tuple[object, ...], root: str = "value") -> str:
    return root + "".join(f"[{part!r}]" for part in path)


_LONGDOUBLE_DTYPE = np.dtype(np.longdouble)


def _numpy_plain_kind(dtype: np.dtype) -> bool:
    """Return whether a NumPy dtype holds numbers, bools, or strings."""
    return dtype.kind in "biufU"


def _numpy_array_is_plain(value: np.ndarray) -> bool:
    """Return whether ``tolist()`` gives only Python numbers, bools, and strings."""
    return _numpy_plain_kind(value.dtype) and value.dtype != _LONGDOUBLE_DTYPE


def _numpy_array_values(
    value: np.ndarray, path: tuple[object, ...] = (), root: str = "value"
) -> list[Any]:
    """Return the array as a list, refusing dtypes with no plain elements."""
    dtype = value.dtype
    if dtype.kind != "O" and not _numpy_plain_kind(dtype):
        raise _UnrepresentableSpecError(
            f"Cannot serialize {_path_text(path, root)} "
            f"(numpy.ndarray of dtype {dtype}): a NumPy array must hold numbers, "
            "bools, or strings"
        )
    return value.tolist()


def _numpy_scalar_value(
    value: np.generic, path: tuple[object, ...] = (), root: str = "value"
) -> bool | int | float | str:
    """Return the Python value of a NumPy scalar, or refuse its kind."""
    dtype = value.dtype
    if not _numpy_plain_kind(dtype):
        raise _UnrepresentableSpecError(
            f"Cannot serialize {_path_text(path, root)} "
            f"({_class_path(type(value))}): a NumPy scalar "
            "must be a number, bool, or string"
        )
    kind = dtype.kind
    if kind == "b":
        return bool(value)
    if kind in "iu":
        return int(value)
    if kind == "f":
        return float(value)
    return str(value)


def _attribute_position(position: Position | None, name: str) -> Position | None:
    if position is None:
        return None
    if name.isidentifier():
        return position.child_attribute(name)
    return position.child_key(name)


def _mapping_position(position: Position | None, key: object) -> Position | None:
    if position is None:
        return None
    if type(key) in (str, int):
        return position.child_key(cast(str | int, key))
    return position


def _index_position(position: Position | None, index: int) -> Position | None:
    return None if position is None else position.child_index(index)


def _shadowed_instance_member(obj: Any, parameter_names: set[str]) -> str | None:
    attributes = getattr(obj, "__dict__", None)
    if not isinstance(attributes, dict):
        return None
    for name, value in attributes.items():
        if name.startswith("_") or name in parameter_names:
            continue
        if callable(value) and getattr(type(obj), name, None) is not None:
            return name
    return None


def _validate_importable_type(
    cls: type, path: tuple[object, ...], root: str = "value"
) -> None:
    if _find_registered_name(cls) is not None:
        return
    type_path = _dotted_path(cls)
    try:
        importable = get(type_path) is cls
    except ValidationError:
        importable = False
    if not importable:
        raise ValidationError(
            f"Cannot serialize {_path_text(path, root)}: "
            f"type {_component_name(cls)!r} is not importable"
        )


_MISSING = object()
_RESERVED = object()


class _UnrepresentableSpecError(ValidationError):
    """A configuration that must be refused even when unknown markers are allowed."""


def _shared_not_serializable(
    location: str, entry: str, detail: str, resolution: str
) -> ConfigurationError:
    """Return the refusal to write one shared start value."""
    return ConfigurationError(
        f"Cannot serialize shared value {entry!r} at {location}: {detail} "
        f"(shared_values_not_serializable); {resolution}",
        code="shared_values_not_serializable",
    )


def _wide_shared_dtype(dtype: np.dtype) -> bool:
    """Return whether a float or complex dtype is wider than the Python type."""
    if dtype.kind == "f":
        return dtype.itemsize > np.dtype(np.float64).itemsize
    if dtype.kind == "c":
        return dtype.itemsize > np.dtype(np.complex128).itemsize
    return False


def _shared_array_entries(value: np.ndarray) -> Any:
    """Return array values as YAML data with complex entries as buildable specs."""

    def convert(item: Any) -> Any:
        if isinstance(item, list):
            return [convert(part) for part in item]
        if type(item) is complex:
            return {"type": "builtins.complex", "params": [item.real, item.imag]}
        return item

    return convert(value.tolist())


def _shared_string_spec(value: str) -> dict[str, Any]:
    """Return a string as buildable data so a marker name cannot capture it."""
    return {"type": "builtins.str", "params": [value]}


def _shared_value_spec(
    value: Any, entry: str, location: str, *, inside_tuple: bool = False
) -> Any:
    """Return one shared start value in a form the registry can build after YAML."""
    if type(value) is str:
        return _shared_string_spec(value) if inside_tuple else value
    if value is None or type(value) in (bool, int, float):
        return value
    if type(value) is complex:
        return {
            "type": "builtins.complex",
            "params": [value.real, value.imag],
        }
    if type(value) is tuple:
        return {
            "type": "builtins.tuple",
            "params": [
                [
                    _shared_value_spec(part, entry, location, inside_tuple=True)
                    for part in value
                ]
            ],
        }
    if type(value) is np.ndarray:
        dtype = value.dtype
        if _wide_shared_dtype(dtype):
            raise _shared_not_serializable(
                location,
                entry,
                f"an array of dtype {dtype} cannot be written",
                "convert it with astype(...) to a dtype with a plain Python value",
            )
        if np.array(value.tolist(), dtype=dtype.str).shape != value.shape:
            return {
                "type": "numpy.zeros",
                "params": {"shape": list(value.shape), "dtype": dtype.str},
            }
        return {
            "type": "numpy.array",
            "params": {"object": _shared_array_entries(value), "dtype": dtype.str},
        }
    raise _shared_not_serializable(
        location,
        entry,
        f"a {_component_name(value)} cannot be written",
        "use a number, string, None, numeric array, or tuple of them",
    )


def _shared_mapping_spec(values: Mapping[str, Any], location_prefix: str) -> Any:
    """Return the ``shared`` argument of an optimizer as buildable data."""
    converted = {
        name: _shared_value_spec(value, name, f"{location_prefix}[{name!r}]")
        for name, value in values.items()
    }
    if type(converted.get("unknown")) is str:
        converted["unknown"] = _shared_string_spec(converted["unknown"])
    if any(type(key) is str and key in _LITERAL_DICT_KEYS for key in converted):
        return {"type": _LITERAL_DICT_TYPE, _LITERAL_DICT_VALUE_KEY: converted}
    return converted


_SHARED_ARGUMENT = object()


def _same_shared_float(left: float, right: float) -> bool:
    """Compare floats with NaNs equal and signed zeros distinct."""
    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)
    if left == 0.0 and right == 0.0:
        return math.copysign(1.0, left) == math.copysign(1.0, right)
    return left == right


def _same_shared_float_array(left: np.ndarray, right: np.ndarray) -> bool:
    if not np.array_equal(left, right, equal_nan=True):
        return False
    zeros = (left == 0) & (right == 0)
    if not bool(np.any(zeros)):
        return True
    zero_indexes = zeros.reshape(-1)
    return bool(
        np.array_equal(
            np.signbit(left.reshape(-1)[zero_indexes]),
            np.signbit(right.reshape(-1)[zero_indexes]),
        )
    )


def _same_shared_value(left: Any, right: Any) -> bool:
    """Compare two shared start values by type, dtype, shape, and value."""
    if type(left) is not type(right):
        return False
    if type(left) is np.ndarray:
        if left.dtype != right.dtype or left.shape != right.shape:
            return False
        if left.dtype.kind == "f":
            return _same_shared_float_array(left, right)
        if left.dtype.kind == "c":
            return _same_shared_float_array(
                left.real, right.real
            ) and _same_shared_float_array(left.imag, right.imag)
        return bool(np.array_equal(left, right))
    if type(left) is tuple:
        return len(left) == len(right) and all(
            _same_shared_value(a, b) for a, b in zip(left, right, strict=True)
        )
    if type(left) is complex:
        return _same_shared_float(left.real, right.real) and _same_shared_float(
            left.imag, right.imag
        )
    if type(left) is float:
        return _same_shared_float(left, right)
    return left == right


def _same_shared_values(left: Any, right: Any) -> bool:
    """Compare two shared start-value mappings."""
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return False
    return set(left) == set(right) and all(
        _same_shared_value(left[name], right[name]) for name in left
    )


def _optimizer_shared_value(obj: Any, recorded_value: Any, location: str) -> Any:
    """Return the value to write for an optimizer's shared argument.

    ``_SHARED_ARGUMENT`` means write it as any other constructor argument.
    """
    held = getattr(obj, "_shared_values", _MISSING)
    if held is _MISSING:
        return None
    if (
        getattr(obj, "_branch_shared_override", False) is True
        and isinstance(held, Mapping)
        and held
    ):
        return _shared_mapping_spec(held, location)
    if not isinstance(recorded_value, dict):
        return _SHARED_ARGUMENT
    from saealib.component._shared import _shared_values

    try:
        normalized = _shared_values(recorded_value)
    except ValidationError:
        return _SHARED_ARGUMENT
    return _shared_mapping_spec(normalized, location)


def _policy_unknown_writes(policy: Any) -> int:
    count = getattr(policy, "_unknown_writes", 0)
    return count if type(count) is int else 0


def _require_same_shared_values(
    obj: Any,
    params: Any,
    location: str,
    unknown_written: bool = False,
    policy: Any = None,
) -> None:
    """Refuse ``params`` unless its construction gives ``obj``'s shared values."""
    held = getattr(obj, "_shared_values", None)
    if not isinstance(held, Mapping) or not held:
        return
    cls = type(obj)
    if unknown_written:
        warn = (
            None
            if policy is None
            else getattr(policy, "shared_values_not_checked", None)
        )
        if callable(warn):
            warn(_component_name(cls), location)
        return
    type_name = _find_registered_name(cls) or _dotted_path(cls)
    try:
        again = _construct_from_params(cls, type_name, params)
    except Exception as error:
        refusal = ConfigurationError(
            f"Cannot serialize {location}: constructing {_component_name(cls)} from "
            "the arguments to write failed "
            f"({type(error).__name__}: {error}); its shared start values would "
            "not be reproduced (shared_values_not_serializable); pass the "
            "shared values through the shared argument unchanged or define "
            "_registry_spec",
            code="shared_values_not_serializable",
        )
        raise refusal from error
    if not _same_shared_values(getattr(again, "_shared_values", None), held):
        raise ConfigurationError(
            f"Cannot serialize {location}: constructing {_component_name(cls)} from "
            "the arguments to write gives other shared start values "
            "(shared_values_not_serializable); pass the shared values through "
            "the shared argument unchanged or define _registry_spec",
            code="shared_values_not_serializable",
        )


def _constructor_value(obj: Any, name: str) -> Any:
    if (
        name in _RESERVED_DESCRIPTORS
        and inspect.getattr_static(obj, name, _MISSING) is _RESERVED_DESCRIPTORS[name]
    ):
        return _RESERVED
    if name == "direction" and isinstance(obj, _Directed):
        return _MISSING
    try:
        return getattr(obj, name)
    except AttributeError:
        return _MISSING


def _recorded_arguments(obj: Any) -> dict[str, Any] | None:
    from saealib.component.config import _construction_of

    record = _construction_of(obj)
    if record is None:
        return None
    return {argument.name: argument for argument in record.arguments}


def _with_setting_spec(
    spec: dict[str, Any],
    obj: Any,
    path: tuple[object, ...],
    active: set[int],
    seen: dict[int, tuple[Any, str]],
    root: str,
) -> dict[str, Any]:
    """Return ``spec`` with what ``with_transform`` stored on ``obj``."""
    setting = _own_setting(obj)
    if setting is not None:
        spec["transform"] = {
            name: _to_spec(list(steps), (*path, "transform"), active, seen, root)
            for name, steps in _given_steps(setting).items()
        }
    return spec


def _with_built_setting(result: Any, spec: Mapping[str, Any]) -> Any:
    if "transform" in spec:
        result.with_transform(**_build_value(spec["transform"]))
    return result


def _constructor_spec(
    obj: Any,
    path: tuple[object, ...],
    active: set[int],
    seen: dict[int, tuple[Any, str]],
    root: str,
    *,
    position: Position | None = None,
    policy: Any = None,
) -> dict[str, Any]:
    from saealib.execution.optimizer import Optimizer as _Optimizer

    cls = type(obj)
    type_name = _find_registered_name(cls) or _dotted_path(cls)
    is_optimizer = isinstance(obj, _Optimizer)
    if cls.__init__ is object.__init__:
        spec = {"type": type_name, "params": {}}
        return _with_setting_spec(spec, obj, path, active, seen, root)

    parameters = [
        parameter
        for name, parameter in signature(cls.__init__).parameters.items()
        if name != "self"
    ]
    recorded = None
    if isinstance(obj, Component):
        recorded = _recorded_arguments(obj)
        if recorded is None:
            raise ValidationError(
                f"Cannot serialize {_path_text(path, root)}: "
                f"{_component_name(obj)} has no construction record"
            )
    if policy is not None:
        hook = _shadowed_instance_member(
            obj, {parameter.name for parameter in parameters}
        )
        if hook is not None:
            hook_position = _attribute_position(position, hook)
            return policy.unknown_component(
                obj,
                position,
                f"its instance state at {hook_position} cannot be written.",
            )

    def unavailable(name: str, required: bool) -> None:
        raise ValidationError(
            f"Cannot serialize {_path_text(path, root)} ({type_name!r}): "
            f"no attribute {name!r} matching "
            f"{'required' if required else 'optional'} constructor parameter."
        )

    def parameter_value(parameter: inspect.Parameter) -> tuple[Any, bool]:
        name = parameter.name
        live = _constructor_value(obj, name)
        reserved = live is _RESERVED
        if not reserved and live is not _MISSING:
            return live, False
        if recorded is None or name not in recorded:
            return _MISSING, reserved
        argument = recorded[name]
        if not argument.recorded:
            raise ValidationError(
                f"Cannot serialize {_path_text(path, root)} ({type_name!r}): "
                f"the recorded value of parameter {name!r} is unavailable"
            )
        value = argument.value
        if reserved:
            from saealib.problem._problem import Problem

            if isinstance(value, Problem):
                return _MISSING, True
        if (
            not reserved
            and parameter.default is not parameter.empty
            and value is parameter.default
            and type(value) is object
        ):
            return _MISSING, False
        return value, reserved

    def parameter_spec(parameter: inspect.Parameter, value: Any, reserved: bool) -> Any:
        value_path = (*path, parameter.name)
        value_position = _attribute_position(position, parameter.name)
        if is_optimizer and parameter.name == "shared":
            location = _path_text(value_path, root)
            written = _optimizer_shared_value(obj, value, location)
            if written is not _SHARED_ARGUMENT:
                return written
        try:
            return _to_spec(
                value,
                value_path,
                active,
                seen,
                root,
                position=value_position,
                policy=None if reserved else policy,
            )
        except ValidationError as error:
            if not reserved:
                raise
            raise _UnrepresentableSpecError(
                f"Cannot serialize {_path_text(value_path, root)} ({type_name!r}): "
                f"the recorded value of parameter {parameter.name!r} cannot be "
                f"represented: {error}"
            ) from error

    variable_positional = next(
        (p for p in parameters if p.kind is p.VAR_POSITIONAL), None
    )
    unknown_writes_before = _policy_unknown_writes(policy)
    spec: dict[str, Any]
    if variable_positional is not None:
        parameter = variable_positional
        for other in parameters:
            if other is parameter or other.kind is other.VAR_KEYWORD:
                continue
            other_value, _ = parameter_value(other)
            if policy is not None and policy.skip_parameter(
                other.name, other_value, obj
            ):
                continue
            if other_value is _MISSING and other.default is not other.empty:
                continue
            raise ValidationError(
                f"Cannot serialize {_path_text(path, root)}[{other.name!r}]: "
                "constructor parameter cannot be represented alongside "
                f"*{parameter.name}; define _registry_spec."
            )
        value, _ = parameter_value(parameter)
        if value is _MISSING:
            unavailable(parameter.name, True)
        variable_keyword = next(
            (p for p in parameters if p.kind is p.VAR_KEYWORD), None
        )
        if variable_keyword is not None:
            mapping, _ = parameter_value(variable_keyword)
            if isinstance(mapping, Mapping) and mapping:
                raise ValidationError(
                    f"Cannot serialize "
                    f"{_path_text(path, root)} ({type_name!r})"
                    f"[{variable_keyword.name!r}]: "
                    f"*{parameter.name} cannot represent the "
                    f"{len(mapping)} keyword setting(s) held in "
                    f"**{variable_keyword.name}; define _registry_spec."
                )
        spec = {
            "type": type_name,
            "params": [
                _to_spec(
                    item,
                    (*path, parameter.name, index),
                    active,
                    seen,
                    root,
                    position=_index_position(position, index),
                    policy=policy,
                )
                for index, item in enumerate(value)
            ],
        }
    else:
        params: dict[str, Any] = {}
        for parameter in parameters:
            name = parameter.name
            value, reserved = parameter_value(parameter)
            if policy is not None and policy.skip_parameter(name, value, obj):
                continue
            if parameter.kind is parameter.VAR_KEYWORD:
                if value is _MISSING:
                    unavailable(name, True)
                if not isinstance(value, Mapping):
                    raise ValidationError(
                        f"Cannot serialize {_path_text(path, root)} ({type_name!r}): "
                        f"attribute {name!r} matching **{name} constructor "
                        "parameter is not a mapping."
                    )
                recorded_kwargs: Mapping[str, Any] | None = None
                if recorded is not None:
                    argument = recorded.get(name)
                    if (
                        argument is not None
                        and argument.recorded
                        and isinstance(argument.value, Mapping)
                    ):
                        recorded_kwargs = argument.value
                for key, item in value.items():
                    if policy is not None and policy.skip_parameter(
                        str(key), item, obj
                    ):
                        continue
                    if key in params:
                        raise ValidationError(
                            f"Cannot serialize {_path_text(path, root)}[{key!r}]: "
                            f"**{name} key collides with a constructor parameter"
                        )
                    if is_optimizer and key == "shared":
                        location = _path_text((*path, key), root)
                        recorded_item = (
                            recorded_kwargs.get("shared", _MISSING)
                            if recorded_kwargs is not None
                            else _MISSING
                        )
                        candidate = (
                            recorded_item if recorded_item is not _MISSING else item
                        )
                        written = _optimizer_shared_value(obj, candidate, location)
                        if written is not _SHARED_ARGUMENT:
                            params[key] = written
                            continue
                        if recorded_item is not _MISSING:
                            item = recorded_item
                    params[key] = _to_spec(
                        item,
                        (*path, key),
                        active,
                        seen,
                        root,
                        position=_attribute_position(position, str(key)),
                        policy=policy,
                    )
                continue
            if value is _MISSING:
                if parameter.default is not parameter.empty:
                    continue
                unavailable(name, True)
            params[name] = parameter_spec(parameter, value, reserved)
        spec = {"type": type_name, "params": params}

    if is_optimizer and cls.__init__ is not _Optimizer.__init__:
        unknown_written = _policy_unknown_writes(policy) != unknown_writes_before
        _require_same_shared_values(
            obj,
            spec["params"],
            _path_text(path, root),
            unknown_written,
            policy,
        )
    spec = _with_setting_spec(spec, obj, path, active, seen, root)
    try:
        from saealib.surrogate._manager import (
            _has_library_targets,
            _is_default_manager,
        )
    except Exception:
        _is_default_manager = None
        _has_library_targets = None
    if "_registry_stage_metadata" not in spec:
        marked = _is_default_manager is not None and _is_default_manager(obj)
        marked_targets = _has_library_targets is not None and _has_library_targets(obj)
        if marked or marked_targets:
            spec = _with_default_manager_metadata(
                spec, default=marked, targets=marked_targets
            )
    return spec


def _to_spec(
    obj: Any,
    path: tuple[object, ...],
    active: set[int],
    seen: dict[int, tuple[Any, str]],
    root: str = "value",
    *,
    position: Position | None = None,
    policy: Any = None,
) -> Any:
    """Serialize one value while walking a declaration or component graph.

    Primitives, ``None``, lists/tuples, and dicts pass through structurally
    (numpy arrays become lists); a dictionary whose keys could be read as a
    spec marker is wrapped in ``{"type": "$literal", "value": mapping}``. Functions and
    builtins become a ``{"callable": "dotted.path"}`` marker.
    Components prefer a same-named attribute over their recorded construction
    arguments, and an explicit ``_registry_spec`` attribute overrides the
    generic walk; other objects are reflected via their constructor signature.
    A ``*args`` parameter becomes a params list, while a ``**kwargs``
    parameter's same-named mapping is merged into params. Cycles and shared
    object instances raise
    :exc:`ValidationError`; ``active`` tracks cycles and ``seen`` retains strong
    references throughout traversal. ``root`` names the source of the reported
    path.
    """
    if isinstance(obj, np.generic):
        return _numpy_scalar_value(obj, path, root)
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, np.ndarray):
        if _numpy_array_is_plain(obj):
            return obj.tolist()
        return _to_spec(
            _numpy_array_values(obj, path, root),
            path,
            active,
            seen,
            root,
            position=position,
            policy=policy,
        )
    if isinstance(obj, list | tuple | dict):
        identity = id(obj)
        if identity in active:
            raise ValidationError(
                f"Cannot serialize {_path_text(path, root)}: reference cycle detected"
            )
        active.add(identity)
        try:
            if isinstance(obj, dict):
                items = []
                wrapped = False
                for k, v in obj.items():
                    key = (
                        _numpy_scalar_value(k, (*path, k), root)
                        if isinstance(k, np.generic)
                        else k
                    )
                    if type(key) is str and key in _LITERAL_DICT_KEYS:
                        wrapped = True
                    items.append((key, v))
                value_path = (*path, _LITERAL_DICT_VALUE_KEY) if wrapped else path
                value_position = (
                    _mapping_position(position, _LITERAL_DICT_VALUE_KEY)
                    if wrapped
                    else position
                )
                converted = {}
                for key, v in items:
                    converted[key] = _to_spec(
                        v,
                        (*value_path, key),
                        active,
                        seen,
                        root,
                        position=_mapping_position(value_position, key),
                        policy=policy,
                    )
                if wrapped:
                    return {
                        "type": _LITERAL_DICT_TYPE,
                        _LITERAL_DICT_VALUE_KEY: converted,
                    }
                return converted
            return [
                _to_spec(
                    v,
                    (*path, index),
                    active,
                    seen,
                    root,
                    position=_index_position(position, index),
                    policy=policy,
                )
                for index, v in enumerate(obj)
            ]
        finally:
            active.remove(identity)
    if inspect.isfunction(obj) or inspect.isbuiltin(obj):
        callable_path = _dotted_path(obj)
        try:
            resolved = get(callable_path)
        except ValidationError:
            resolved = None
        if resolved is not obj:
            if policy is not None:
                return policy.unknown_value(obj, position)
            raise ValidationError(
                f"Cannot serialize {_path_text(path, root)} ({obj!r}) as "
                f"{callable_path!r}: lambdas and nested "
                "functions cannot be serialized; use a module-level function."
            )
        return {"callable": callable_path}

    if policy is not None and not policy.is_component_object(obj):
        return policy.unknown_value(obj, position)

    if hasattr(obj, "_registry_spec"):
        identity = id(obj)
        if identity in seen:
            raise ValidationError(
                f"Cannot serialize {_path_text(path, root)}: shares an object with "
                f"{seen[identity][1]}; use separate instances."
            )
        seen[identity] = (obj, _path_text(path, root))
        spec = obj._registry_spec
        if spec is None:
            if policy is not None:
                return policy.unknown_component(
                    obj,
                    position,
                    "it has no recorded registry specification.",
                )
            raise ValidationError(
                f"Cannot serialize {_path_text(path, root)}: {_component_name(obj)} "
                "instance has no recorded spec and "
                "cannot be serialized."
            )
        return spec

    try:
        _validate_importable_type(type(obj), path, root)
    except ValidationError as error:
        if policy is not None:
            return policy.unknown_component(obj, position, str(error))
        raise

    identity = id(obj)
    if identity in active:
        raise ValidationError(
            f"Cannot serialize {_path_text(path, root)}: reference cycle detected"
        )
    if identity in seen:
        raise ValidationError(
            f"Cannot serialize {_path_text(path, root)}: shares an object with "
            f"{seen[identity][1]}; use separate instances."
        )
    active.add(identity)
    seen[identity] = (obj, _path_text(path, root))
    try:
        try:
            return _to_spec_reflected(
                obj, path, active, seen, root, position=position, policy=policy
            )
        except _UnrepresentableSpecError:
            raise
        except ValidationError as error:
            if policy is not None:
                return policy.unknown_component(obj, position, str(error))
            raise
    finally:
        active.remove(identity)


def _to_spec_reflected(
    obj: Any,
    path: tuple[object, ...],
    active: set[int],
    seen: dict[int, tuple[Any, str]],
    root: str = "value",
    *,
    position: Position | None = None,
    policy: Any = None,
) -> Any:
    return _constructor_spec(
        obj,
        path,
        active,
        seen,
        root,
        position=position,
        policy=policy,
    )


def _to_spec_with_unknown(obj: Any, *, position: Position, policy: Any) -> Any:
    """Serialize ``obj`` with a policy that records unwritable values."""
    return _to_spec(obj, (), set(), {}, "value", position=position, policy=policy)


def to_spec(obj: Any) -> Any:
    """Serialize a component or declaration into a registry spec.

    Values are represented with nested type/parameter mappings. Built-in
    strategy specs retain their constructor parameters. Callable references
    and structural values are preserved when they can be rebuilt from an
    importable path.

    Parameters
    ----------
    obj : Any
        A component, strategy declaration, callable, or supported container.

    Returns
    -------
    Any
        A registry spec or a structurally serialized value.

    Raises
    ------
    ValidationError
        If a value cannot be reconstructed or the declaration graph contains
        a reference cycle or shared component instance.

    Notes
    -----
    A component's arguments come from the live value of a same-named attribute
    when one exists, otherwise from its construction record; an object without
    a record follows its constructor signature and same-named attributes.
    ``*args`` are represented as a list and ``**kwargs`` are merged into the
    parameter mapping. With ``*args``, other constructor
    parameters cannot be represented; define ``_registry_spec``. The
    ``_registry_spec`` attribute overrides generic serialization. Plain
    dictionaries that contain a marker key are wrapped as ``{"type": "$literal",
    "value": mapping}``. Non-importable local classes and shared instances are rejected
    with a location. For an ``Optimizer`` its shared start values are written as
    buildable data that preserves tuples and array dtypes and shapes through
    YAML; arrays of ``longdouble`` or ``clongdouble`` dtype are refused with
    ``ConfigurationError``.
    """
    return _to_spec(obj, (), set(), {}, "value")


def _strip_params(spec: Any, *names: str) -> Any:
    """Return a copy of ``spec`` with the given param names removed recursively.

    Non-spec values (including lists of specs, encountered while descending
    into ``params``) pass through structurally. ``spec`` itself is not
    mutated.
    """
    if isinstance(spec, list):
        return [_strip_params(v, *names) for v in spec]
    if not _is_spec(spec):
        return spec
    params = spec.get("params", {})
    if isinstance(params, list):
        new_params: Any = [_strip_params(v, *names) for v in params]
    else:
        new_params = {
            k: _strip_params(v, *names) for k, v in params.items() if k not in names
        }
    return {**spec, "params": new_params}


def _inject_params(spec: Any, **overrides: Any) -> Any:
    """Return a copy of ``spec`` with ``overrides`` injected recursively.

    For each ``{"type", "params": dict}`` node, an override is injected only
    if the target's signature accepts it as a parameter name and it is not
    already present in ``params``. ``spec`` itself is not mutated.
    """
    if isinstance(spec, list):
        return [_inject_params(spec_item, **overrides) for spec_item in spec]
    if not _is_spec(spec):
        return spec
    params = spec.get("params", {})
    if isinstance(params, list):
        new_params: Any = [_inject_params(v, **overrides) for v in params]
        return {**spec, "params": new_params}

    target = get(spec["type"])
    target_signature = signature(target.__init__ if inspect.isclass(target) else target)
    accepted = target_signature.parameters
    new_params = {k: _inject_params(v, **overrides) for k, v in params.items()}
    for name, value in overrides.items():
        if name in accepted and name not in new_params:
            new_params[name] = value
    return {**spec, "params": new_params}
