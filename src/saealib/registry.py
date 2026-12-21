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

``to_spec()`` is the reverse operation: it serializes a live instance back
into a spec by reflecting its constructor signature and reading same-named
attributes. Classes that inherit ``object.__init__`` have no constructor
parameters and serialize with empty ``params``. A ``*args`` parameter is
read from the same-named attribute; a ``**kwargs`` parameter's same-named
mapping attribute is merged into ``params`` key by key. A class opts out of
this generic reflection by exposing a ``_registry_spec`` attribute (a spec,
or ``None`` if it cannot be serialized) which ``to_spec()`` uses directly
instead.

Custom components are registered the same way as builtins, which lets them be
referenced by a short name from preset YAML files just like ``GA`` or
``RBFSurrogate``:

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
from collections.abc import Callable, Mapping
from typing import Any, Protocol, TypeVar, cast

import numpy as np

from saealib.component.base import _RESERVED_DESCRIPTORS
from saealib.component.position import Position
from saealib.exceptions import ValidationError

_REGISTRY: dict[str, Any] = {}


class _Named(Protocol):
    __name__: str


T = TypeVar("T", bound=_Named)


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
    """

    def _decorator(cls: T) -> T:
        _REGISTRY[name or cls.__name__] = cls
        return cls

    return _decorator


def get(name: str) -> Any:
    """Resolve ``name`` to a class/function via the registry, or a dotted path."""
    if name in _REGISTRY:
        return _REGISTRY[name]
    if "." in name:
        module_path, _, cls_name = name.rpartition(".")
        try:
            module = importlib.import_module(module_path)
            return getattr(module, cls_name)
        except (ImportError, AttributeError) as e:
            raise ValidationError(f"Cannot resolve {name!r}: {e}") from e
    raise ValidationError(
        f"Unknown name: {name!r}. Registered names: {sorted(_REGISTRY)}"
    )


def _is_spec(value: Any) -> bool:
    return isinstance(value, dict) and "type" in value


def _is_callable_ref(value: Any) -> bool:
    return isinstance(value, dict) and "callable" in value and "type" not in value


def _build_value(value: Any) -> Any:
    if _is_callable_ref(value) or _is_spec(value):
        return build(value)
    if isinstance(value, list):
        return [_build_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_build_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _build_value(item) for key, item in value.items()}
    return value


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


def build(spec: Any) -> Any:
    """Recursively construct an object from a spec; non-spec values pass through.

    A ``{"callable": "dotted.path"}`` node resolves to the referenced
    function/builtin itself, without calling it.
    """
    if _is_callable_ref(spec):
        return get(spec["callable"])
    if isinstance(spec, str):
        return get(spec)()
    if _is_spec(spec):
        cls = get(spec["type"])
        params = spec.get("params", {})
        metadata = spec.get("_registry_stage_metadata")
        if isinstance(params, list):
            args = [_build_value(v) for v in params]
            try:
                result = cls(*args)
            except TypeError as e:
                raise ValidationError(f"Cannot construct {spec['type']!r}: {e}") from e
            return _restore_metadata(result, metadata, spec["type"])
        built_params = {k: _build_value(v) for k, v in params.items()}
        try:
            result = cls(**built_params)
        except TypeError as e:
            raise ValidationError(f"Cannot construct {spec['type']!r}: {e}") from e
        return _restore_metadata(result, metadata, spec["type"])
    if isinstance(spec, (list, tuple, dict)):
        return _build_value(spec)
    return spec


def _dotted_path(obj: Any) -> str:
    return f"{obj.__module__}.{obj.__qualname__}"


def _find_registered_name(cls: Any) -> str | None:
    for name, registered_cls in _REGISTRY.items():
        if registered_cls is cls:
            return name
    return None


def _path_text(path: tuple[object, ...], root: str = "value") -> str:
    return root + "".join(f"[{part!r}]" for part in path)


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
            f"type {type_path!r} is not importable"
        )


_MISSING = object()
_OMIT = object()


def _constructor_value(
    obj: Any,
    name: str,
    parameter_names: set[str],
    *,
    allow_private: bool,
) -> Any:
    if (
        name in _RESERVED_DESCRIPTORS
        and inspect.getattr_static(obj, name, _MISSING) is _RESERVED_DESCRIPTORS[name]
    ):
        return _MISSING
    try:
        return getattr(obj, name)
    except AttributeError:
        pass
    if allow_private:
        instance_values = getattr(obj, "__dict__", {})
        private_name = f"_{name}"
        return instance_values.get(private_name, _MISSING)
    return _MISSING


def _constructor_spec(
    obj: Any,
    path: tuple[object, ...],
    active: set[int],
    seen: dict[int, tuple[Any, str]],
    root: str,
    *,
    strict: bool,
    position: Position | None = None,
    policy: Any = None,
) -> dict[str, Any]:
    cls = type(obj)
    type_name = _find_registered_name(cls) or _dotted_path(cls)
    if cls.__init__ is object.__init__:
        return {"type": type_name, "params": {}}

    parameters = [
        parameter
        for name, parameter in inspect.signature(cls.__init__).parameters.items()
        if name != "self"
    ]
    parameter_names = {
        p.name for p in parameters if p.kind not in {p.VAR_KEYWORD, p.VAR_POSITIONAL}
    }
    allow_private = strict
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
        if strict:
            raise ValidationError(
                f"Cannot serialize {_path_text(path, root)}[{name!r}]: "
                "constructor value is unavailable"
            )
        raise ValidationError(
            f"Cannot serialize {_path_text(path, root)} ({type_name!r}): "
            f"no attribute {name!r} matching "
            f"{'required' if required else 'optional'} constructor parameter."
        )

    variable_positional = next(
        (p for p in parameters if p.kind is p.VAR_POSITIONAL), None
    )
    spec: dict[str, Any]
    if variable_positional is not None:
        parameter = variable_positional
        identity_fields: set[str] = set()
        for other in parameters:
            if other is parameter or other.kind is other.VAR_KEYWORD:
                continue
            if (
                other.kind is other.KEYWORD_ONLY
                and other.name in identity_fields
                and other.default is not other.empty
            ):
                continue
            other_value = _constructor_value(
                obj,
                other.name,
                parameter_names,
                allow_private=allow_private,
            )
            if other_value is _OMIT:
                continue
            if policy is not None and policy.skip_parameter(other.name, other_value):
                continue
            if (
                other_value is _MISSING
                and not strict
                and other.default is not other.empty
            ):
                continue
            raise ValidationError(
                f"Cannot serialize {_path_text(path, root)}[{other.name!r}]: "
                "constructor parameter cannot be represented alongside "
                f"*{parameter.name}; define _registry_spec."
            )
        value = _constructor_value(
            obj,
            parameter.name,
            parameter_names,
            allow_private=allow_private,
        )
        if value is _MISSING or value is _OMIT:
            unavailable(parameter.name, True)
        variable_keyword = next(
            (p for p in parameters if p.kind is p.VAR_KEYWORD), None
        )
        if variable_keyword is not None:
            mapping = _constructor_value(
                obj,
                variable_keyword.name,
                parameter_names,
                allow_private=allow_private,
            )
            if strict and (mapping is _MISSING or not isinstance(mapping, Mapping)):
                unavailable(variable_keyword.name, True)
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
            value = _constructor_value(
                obj,
                name,
                parameter_names,
                allow_private=allow_private,
            )
            if value is _OMIT:
                continue
            if policy is not None and policy.skip_parameter(name, value):
                continue
            if parameter.kind is parameter.VAR_KEYWORD:
                if value is _MISSING:
                    unavailable(name, True)
                if not isinstance(value, Mapping):
                    if strict:
                        unavailable(name, True)
                    raise ValidationError(
                        f"Cannot serialize {_path_text(path, root)} ({type_name!r}): "
                        f"attribute {name!r} matching **{name} constructor "
                        "parameter is not a mapping."
                    )
                for key, item in value.items():
                    if policy is not None and policy.skip_parameter(str(key), item):
                        continue
                    if key in params:
                        raise ValidationError(
                            f"Cannot serialize {_path_text(path, root)}[{key!r}]: "
                            f"**{name} key collides with a constructor parameter"
                        )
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
                if not strict and parameter.default is not parameter.empty:
                    continue
                unavailable(name, parameter.default is parameter.empty)
            params[name] = _to_spec(
                value,
                (*path, name),
                active,
                seen,
                root,
                position=_attribute_position(position, name),
                policy=policy,
            )
        spec = {"type": type_name, "params": params}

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
    (numpy arrays become lists). Functions/builtins become a
    ``{"callable": "dotted.path"}`` marker.
    Other objects are reflected via their constructor signature. A ``*args``
    parameter becomes a params list, while a ``**kwargs`` parameter's
    same-named mapping is merged into params. Cycles and shared object
    instances raise :exc:`ValidationError`; ``active`` tracks cycles and
    ``seen`` retains strong references throughout traversal. ``root`` names
    the source of the reported path.
    """
    if policy is not None and isinstance(obj, np.generic):
        return _to_spec(
            obj.item(),
            path,
            active,
            seen,
            root,
            position=position,
            policy=policy,
        )
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, list | tuple | dict):
        identity = id(obj)
        if identity in active:
            raise ValidationError(
                f"Cannot serialize {_path_text(path, root)}: reference cycle detected"
            )
        active.add(identity)
        try:
            if isinstance(obj, dict):
                return {
                    k: _to_spec(
                        v,
                        (*path, k),
                        active,
                        seen,
                        root,
                        position=_mapping_position(position, k),
                        policy=policy,
                    )
                    for k, v in obj.items()
                }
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
                f"Cannot serialize {_path_text(path, root)}: {type(obj).__name__} "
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
        strict=False,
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
    Reflection follows the actual constructor signature. ``*args`` are
    represented as a list and ``**kwargs`` are merged into the parameter
    mapping. With ``*args``, other constructor parameters are supported only
    as keyword-only identity fields; otherwise, define ``_registry_spec``.
    ``_registry_spec`` overrides reflection. Overridden constructors must store
    their arguments unchanged in same-named attributes, or define ``_registry_spec``.
    Non-importable local classes and shared instances are rejected with a
    location.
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
    signature = inspect.signature(
        target.__init__ if inspect.isclass(target) else target
    )
    accepted = signature.parameters
    new_params = {k: _inject_params(v, **overrides) for k, v in params.items()}
    for name, value in overrides.items():
        if name in accepted and name not in new_params:
            new_params[name] = value
    return {**spec, "params": new_params}
