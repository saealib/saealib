"""Read and write reusable optimizer presets."""

from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from saealib.acquisition.pof import ProbabilityOfFeasibility
from saealib.component._direction import _Directed
from saealib.component.base import Component
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.registry import (
    _contains_literal_dict,
    _find_registered_name,
    _numpy_array_is_plain,
    _numpy_array_values,
    _numpy_scalar_value,
    _shared_mapping_spec,
    _strip_params,
    _to_spec_with_unknown,
    build,
)

_PRESET_TOP_LEVEL_KEYS = (
    "strategy",
    "initializer",
    "termination",
    "comparator",
    "repair",
    "violation_aggregator",
    "shared",
)
_PASSTHROUGH_TOP_LEVEL_KEYS = tuple(
    key
    for key in _PRESET_TOP_LEVEL_KEYS
    if key not in ("strategy", "initializer", "termination")
)
_FLAT_CHILD_KEYS = (
    "algorithm",
    "surrogate_manager",
    "acquisition",
    "evaluation_planner",
    "feedback_builder",
)
_FLAT_PRESET_KEYS = frozenset(
    {
        "schema_version",
        "strategy",
        "termination",
        *_PASSTHROUGH_TOP_LEVEL_KEYS,
        *_FLAT_CHILD_KEYS,
    }
)
_NESTED_PRESET_KEYS = frozenset(
    {"schema_version", "optimizer", *_PRESET_TOP_LEVEL_KEYS}
)
_STRIPPED_PARAMS = ("dim",)


class _PresetWritePolicy:
    """Policy turning unwritable values into located unknown markers."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self._unwritten_events: list[str] = []
        self._unknown_writes = 0

    @staticmethod
    def _is_problem(value: object) -> bool:
        from saealib.problem import Problem

        return isinstance(value, Problem)

    @staticmethod
    def _position_text(position: Position | None) -> str:
        return "value" if position is None else str(position)

    def is_component_object(self, value: object) -> bool:
        """Return whether ``value`` is a component-like value to serialize."""
        if self._is_problem(value):
            return False
        if isinstance(value, Component):
            return not getattr(value, "_pending_strategy_children", None)
        if hasattr(value, "_registry_spec"):
            return True
        cls = type(value)
        if _find_registered_name(cls) is not None:
            return True
        from saealib.comparators import Comparator

        return isinstance(value, Comparator)

    def skip_parameter(
        self, name: str, value: object, component: object | None = None
    ) -> bool:
        """Return whether a constructor parameter is left out of the file."""
        if name == "direction" and isinstance(component, _Directed):
            return True
        if name == "obj_idx" and isinstance(component, ProbabilityOfFeasibility):
            return not component._obj_idx_given and component.obj_idx == 0
        return name in _STRIPPED_PARAMS or self._is_problem(value)

    def _placeholder(self, type_name: str) -> dict[str, str]:
        self._unknown_writes += 1
        return {"unknown": type_name}

    def shared_values_not_checked(self, type_name: str, location: str) -> None:
        """Record that an unwritable argument kept shared values unchecked."""
        self.events.append(
            f"The shared values of {type_name} at {location} were not checked "
            "and may differ after loading: an argument that could not be written "
            "is among the arguments to write; supply the missing argument with "
            "fill, keyed by the marker's position."
        )

    def unknown_value(self, value: object, position: Position | None) -> dict[str, str]:
        """Record an unwritable value and return its unknown marker."""
        type_name = type(value).__name__
        where = self._position_text(position)
        message = (
            f"Cannot write the value at {where} ({type_name}); wrote "
            f'{{unknown: "{type_name}"}}.'
        )
        self.events.append(message)
        self._unwritten_events.append(message)
        return self._placeholder(type_name)

    def unknown_component(
        self, obj: object, position: Position | None, reason: str
    ) -> dict[str, str]:
        """Record an unwritable component and return its unknown marker."""
        type_name = type(obj).__name__
        where = self._position_text(position)
        self.events.append(
            f"Cannot write the component at {where} ({type_name}): {reason} Wrote "
            f'{{unknown: "{type_name}"}} without that component\'s settings; '
            "rebuild the component and supply it with fill, keyed by this position."
        )
        self._unwritten_events.append(
            f"Cannot write the component at {where} ({type_name}): {reason} Wrote "
            f'{{unknown: "{type_name}"}}.'
        )
        return self._placeholder(type_name)


def _bundled_default_strategy(strategy_position: Position, problem: Any) -> Any:
    """Instantiate the bundled composition's default strategy for ``problem``."""
    from saealib._defaults.builtin import _default_composition
    from saealib.registry import _inject_params

    spec = copy.deepcopy(_default_composition().get("strategy"))
    if spec is None:
        raise ValidationError(
            f"Cannot write pending strategy children at {strategy_position}: the "
            "bundled composition has no strategy specification."
        )
    if problem is not None and isinstance(spec, Mapping):
        spec = _inject_params(spec, dim=problem.dim)
    try:
        return build(spec)
    except (ConfigurationError, ValidationError) as error:
        raise ValidationError(
            f"Cannot write pending strategy children at {strategy_position}: {error}"
        ) from error


def _add_deferred_surrogate(
    spec: Any,
    deferred: Mapping[str, Any],
    strategy_position: Position,
    policy: _PresetWritePolicy,
) -> Any:
    """Write a deferred bare surrogate as the minimal default manager spec."""
    if not deferred:
        return spec
    if set(deferred) != {"surrogate"}:
        raise ValidationError(
            f"Cannot write pending strategy children at {strategy_position}: "
            f"unsupported deferred child arguments {sorted(deferred)}."
        )
    bare = deferred["surrogate"]
    from saealib._defaults.builtin import _default_composition

    default = _default_composition().get("surrogate_manager")
    manager_position = strategy_position.child_attribute("surrogate_manager")
    if not isinstance(default, Mapping) or not isinstance(default.get("type"), str):
        raise ValidationError(
            f"Cannot write deferred surrogate at {manager_position}: the bundled "
            "default surrogate manager is not a component specification."
        )
    surrogate_spec = _to_spec_with_unknown(
        bare,
        position=manager_position.child_attribute("surrogate"),
        policy=policy,
    )
    raw_params = spec.get("params") if isinstance(spec, Mapping) else None
    if _is_unknown(spec) or not isinstance(raw_params, Mapping):
        raise ValidationError(
            f"Cannot write pending strategy children at {strategy_position}: "
            "the strategy cannot be serialized as a component specification."
        )
    params = dict(raw_params)
    params["surrogate_manager"] = {
        "type": default["type"],
        "params": {"surrogate": surrogate_spec},
        "_registry_stage_metadata": {"_deferred_default_surrogate": True},
    }
    return {**spec, "params": params}


def _carry_deferred_surrogate_marker(spec: Any, strategy: Any) -> Any:
    """Keep the deferred default manager marker when saving a loaded preset."""
    manager = getattr(strategy, "surrogate_manager", None)
    if not getattr(manager, "_deferred_default_surrogate", False):
        return spec
    if not isinstance(spec, Mapping):
        return spec
    params = spec.get("params")
    if not isinstance(params, Mapping):
        return spec
    manager_spec = params.get("surrogate_manager")
    if not isinstance(manager_spec, Mapping):
        return spec
    marked = {
        **manager_spec,
        "_registry_stage_metadata": {"_deferred_default_surrogate": True},
    }
    return {**spec, "params": {**params, "surrogate_manager": marked}}


def _placed_strategy_children(
    strategy: Any, deferred: Mapping[str, Any]
) -> list[tuple[str, Any, bool]]:
    """Return the strategy children the saved form must reproduce."""
    children: list[tuple[str, Any, bool]] = []
    for slot in ("algorithm", "surrogate_manager", "acquisition"):
        value = getattr(strategy, slot, None)
        if value is not None:
            children.append((slot, value, False))
    if "surrogate" in deferred:
        children.append(("surrogate_manager", deferred["surrogate"], True))
    return children


def _contains_spec_node(node: Any, expected: Any) -> bool:
    """Return whether a saved specification contains an expected node."""
    if node == expected:
        return True
    if isinstance(node, Mapping):
        return any(_contains_spec_node(value, expected) for value in node.values())
    if isinstance(node, (list, tuple)):
        return any(_contains_spec_node(value, expected) for value in node)
    return False


def _missing_strategy_child(
    child_position: Position,
    strategy: Any,
    child: Any,
    deferred: bool,
) -> ValidationError:
    """Return the refusal for a placed child the saved strategy does not reproduce."""
    kind = "surrogate" if deferred else "child"
    return ValidationError(
        f"Cannot write the strategy {kind} at {child_position} "
        f"({type(child).__name__}): the saved {type(strategy).__name__} "
        "specification does not reproduce it"
    )


def _require_saved_strategy_children(
    strategy: Any,
    deferred: Mapping[str, Any],
    spec: Any,
    strategy_position: Position,
) -> None:
    """Refuse a saved strategy that does not reproduce its placed children."""
    children = _placed_strategy_children(strategy, deferred)
    if not children:
        return
    params = spec.get("params") if isinstance(spec, Mapping) else None
    unknown = _contains_unknown(spec)
    rebuilt: Any = None
    rebuild_error: Exception | None = None
    if not unknown:
        try:
            rebuilt = build(spec)
        except Exception as error:
            rebuild_error = error
    for slot, child, deferred_child in children:
        child_position = strategy_position.child_attribute(slot)
        expected = _to_spec_with_unknown(
            child,
            position=child_position,
            policy=_PresetWritePolicy(),
        )
        if unknown:
            if isinstance(params, Mapping) and _contains_spec_node(params, expected):
                continue
            raise _missing_strategy_child(
                child_position, strategy, child, deferred_child
            )
        if rebuild_error is not None:
            raise _missing_strategy_child(
                child_position, strategy, child, deferred_child
            ) from rebuild_error
        rebuilt_child = getattr(rebuilt, slot, None)
        if deferred_child and rebuilt_child is not None:
            rebuilt_child = getattr(rebuilt_child, "surrogate", None)
        if rebuilt_child is None:
            raise _missing_strategy_child(
                child_position, strategy, child, deferred_child
            )
        actual = _to_spec_with_unknown(
            rebuilt_child,
            position=child_position,
            policy=_PresetWritePolicy(),
        )
        if actual != expected:
            raise _missing_strategy_child(
                child_position, strategy, child, deferred_child
            )


def _optimizer_params(
    opt: Any, position: Position, policy: _PresetWritePolicy
) -> dict[str, Any]:
    """Serialize one plain optimizer's top-level component parameters."""
    omitted = getattr(opt, "_omitted_components", None)
    omitted_names = omitted if isinstance(omitted, set) else set()
    has_omitted = isinstance(omitted, set)
    pending_raw = getattr(opt, "_pending_strategy_children", None)
    pending = dict(pending_raw) if isinstance(pending_raw, Mapping) else {}
    params: dict[str, Any] = {}
    for name in _PRESET_TOP_LEVEL_KEYS:
        if name == "shared":
            continue
        if name == "strategy":
            strategy = getattr(opt, "strategy", None)
            strategy_position = position.child_attribute(name)
            if strategy is None:
                if not pending:
                    if has_omitted and name not in omitted_names:
                        params[name] = None
                    continue
                if not (has_omitted and name in omitted_names):
                    raise ValidationError(
                        f"Cannot write pending strategy children at "
                        f"{strategy_position}: the optimizer has no strategy "
                        "to hold them."
                    )
                strategy = _bundled_default_strategy(
                    strategy_position,
                    getattr(opt, "_requested_problem", None),
                )
            if pending:
                from saealib.execution._bindings import _place_strategy_children

                try:
                    placed, deferred = _place_strategy_children(
                        strategy, pending, problem=None
                    )
                except ConfigurationError as error:
                    raise ValidationError(
                        f"Cannot write pending strategy children at "
                        f"{strategy_position}: {error}"
                    ) from error
                spec = _to_spec_with_unknown(
                    placed, position=strategy_position, policy=policy
                )
                spec = _add_deferred_surrogate(
                    spec, deferred, strategy_position, policy
                )
                _require_saved_strategy_children(
                    placed, deferred, spec, strategy_position
                )
            else:
                spec = _to_spec_with_unknown(
                    strategy, position=strategy_position, policy=policy
                )
                _require_saved_strategy_children(strategy, {}, spec, strategy_position)
            spec = _carry_deferred_surrogate_marker(spec, strategy)
            params[name] = _strip_params(spec, *_STRIPPED_PARAMS)
            continue
        value = getattr(opt, name, None)
        if value is None:
            if (
                name in {"initializer", "termination"}
                and has_omitted
                and name not in omitted_names
            ):
                params[name] = None
            continue
        spec = _to_spec_with_unknown(
            value,
            position=position.child_attribute(name),
            policy=policy,
        )
        stripped = () if name == "comparator" else _STRIPPED_PARAMS
        params[name] = _strip_params(spec, *stripped)
    shared_values = getattr(opt, "_shared_values", None)
    if isinstance(shared_values, Mapping) and shared_values:
        params["shared"] = _shared_mapping_spec(
            shared_values, f"{str(position) or 'value'}['shared']"
        )
    return params


def save_preset(opt: Any, path: str | Path) -> Path:
    """Write the components the user configured on ``opt`` to a YAML preset.

    Parameters
    ----------
    opt : Optimizer
        Optimizer whose configured ``strategy``, ``initializer``,
        ``termination``, ``comparator``, ``repair``, ``violation_aggregator``,
        and ``shared`` start values are written.  Omitted or filled components
        are not written.
    path : str or Path
        Destination file path.  The ``.yaml`` extension is added if absent.

    Returns
    -------
    Path
        The path the preset was written to.

    Notes
    -----
    Values that cannot be represented as constructors are written as
    ``{"unknown": "TypeName"}`` with a warning naming their position; supply the
    missing value under that position with ``load_preset(..., fill=...)``.
    Shared start values, never running values, are written for an optimiser; an
    ``Optimizer`` subclass with its own constructor is checked by rebuilding it
    from the written arguments, except when ``shared`` is empty or an argument
    that could not be written is among the arguments (the shared values may then
    differ after loading).  Arrays of ``longdouble`` or ``clongdouble`` dtype
    raise ``ConfigurationError`` with code ``shared_values_not_serializable``
    before the file is written.
    """
    preset: dict[str, Any] = {}
    policy = _PresetWritePolicy()
    from saealib.execution.driving import Optimizer as _DrivenOptimizer

    if type(opt) is not _DrivenOptimizer:
        root_spec = _to_spec_with_unknown(
            opt,
            position=Position.root(),
            policy=policy,
        )
        root_spec = _serialize_spec_values(root_spec, Position.root(), policy)
        if (
            _is_unknown(root_spec)
            or not _is_component_spec(root_spec)
            or _contains_unknown(root_spec)
        ):
            if policy._unwritten_events:
                reason = policy._unwritten_events[-1]
            elif policy.events:
                reason = policy.events[-1]
            else:
                reason = f"cannot serialize {type(opt).__name__}"
            raise ValidationError(
                f"Cannot save preset for root optimizer {type(opt).__name__}: {reason}"
            )
        preset["optimizer"] = _strip_params(root_spec, *_STRIPPED_PARAMS)
    else:
        preset.update(_optimizer_params(opt, Position.root(), policy))
        preset = _serialize_spec_values(preset, Position.root(), policy)
        for message in policy.events:
            warnings.warn(message, UserWarning, stacklevel=2)
    version = 3 if _contains_literal_dict(preset) else 2
    preset = {"schema_version": version, **preset}
    destination = Path(path)
    if not destination.suffix:
        destination = destination.with_suffix(".yaml")
    destination.write_text(
        yaml.safe_dump(preset, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return destination


def _optimizer_to_spec(
    opt: Any, position: Position, policy: _PresetWritePolicy
) -> dict[str, Any]:
    """Serialize a plain ``Optimizer`` node to its registry spec."""
    return {
        "type": type(opt).__name__,
        "params": _optimizer_params(opt, position, policy),
    }


def _serialize_spec_values(
    node: Any, position: Position, policy: _PresetWritePolicy
) -> Any:
    """Recursively serialize any live components nested inside a ``_registry_spec``."""
    from saealib.execution.driving import Optimizer as _DrivenOptimizer

    if isinstance(node, Mapping):
        if _is_component_spec(node) and "params" in node:
            params = node["params"]
            if isinstance(params, Mapping):
                return {
                    **node,
                    "params": {
                        key: _serialize_spec_values(
                            val, _param_position(position, key), policy
                        )
                        for key, val in params.items()
                    },
                }
            if isinstance(params, list | tuple):
                return {
                    **node,
                    "params": [
                        _serialize_spec_values(val, position.child_index(idx), policy)
                        for idx, val in enumerate(params)
                    ],
                }
        return {
            key: _serialize_spec_values(val, _dict_position(position, key), policy)
            for key, val in node.items()
        }
    if isinstance(node, list | tuple):
        return [
            _serialize_spec_values(val, position.child_index(idx), policy)
            for idx, val in enumerate(node)
        ]
    if type(node) is _DrivenOptimizer:
        return _optimizer_to_spec(node, position, policy)
    if policy.is_component_object(node):
        spec = _to_spec_with_unknown(node, position=position, policy=policy)
        return _serialize_spec_values(spec, position, policy)
    if isinstance(node, np.generic):
        return _numpy_scalar_value(node, (), str(position) or "value")
    if isinstance(node, np.ndarray):
        if _numpy_array_is_plain(node):
            return node.tolist()
        return _serialize_spec_values(
            _numpy_array_values(node, (), str(position) or "value"), position, policy
        )
    return node


def _read_mapping(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, str | Path):
        loaded = yaml.safe_load(Path(source).read_text("utf-8"))
    elif isinstance(source, Mapping):
        loaded = dict(source)
    else:
        raise ValidationError(f"Preset must be a mapping, got {type(source).__name__}.")
    if not isinstance(loaded, dict):
        raise ValidationError(f"Preset must be a mapping, got {type(loaded).__name__}.")
    return loaded


def _default_strategy_spec() -> dict[str, Any]:
    from saealib._defaults.builtin import ga_rbf_ib

    return copy.deepcopy(ga_rbf_ib()["strategy"])


def _nested_from_flat_keys(
    flat: Mapping[str, Any],
    nested: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Map flat component keys into one nested strategy mapping."""
    merged = dict(nested or {})
    children = {
        key: flat[key]
        for key in _FLAT_CHILD_KEYS
        if key in flat and flat[key] is not None
    }
    if "termination" in flat:
        merged["termination"] = flat["termination"]
    strategy = merged.get("strategy")
    if isinstance(strategy, str):
        strategy = {"type": strategy, "params": {}}
    existing_children: dict[str, Any] = {}
    if isinstance(strategy, Mapping) and not _is_unknown(strategy):
        params = strategy.get("params")
        if isinstance(params, Mapping):
            for key in _FLAT_CHILD_KEYS:
                if key in params:
                    existing_children[key] = params[key]
    if "strategy" in flat and flat["strategy"] is not None:
        replacement = flat["strategy"]
        if isinstance(replacement, str):
            replacement = {"type": replacement, "params": {}}
        if isinstance(replacement, Mapping) and not _is_unknown(replacement):
            if "params" in replacement and not isinstance(
                replacement["params"], Mapping
            ):
                if existing_children or children:
                    raise ValidationError(
                        "Cannot add flat component keys to a positional strategy "
                        "specification."
                    )
            else:
                params = dict(replacement.get("params", {}))
                for key, value in existing_children.items():
                    if params.get(key) is None:
                        params[key] = value
                replacement = {**replacement, "params": params}
        strategy = replacement
    elif strategy is None and (children or existing_children):
        strategy = _default_strategy_spec()
    if isinstance(strategy, Mapping) and not _is_unknown(strategy):
        if "params" in strategy and not isinstance(strategy["params"], Mapping):
            if children:
                raise ValidationError(
                    "Cannot add flat component keys to a positional strategy "
                    "specification."
                )
        else:
            params = dict(strategy.get("params", {}))
            params.update(children)
            strategy = {**strategy, "params": params}
    elif children:
        raise ValidationError(
            "Cannot place flat component keys under a strategy that is not a "
            "component specification."
        )
    if strategy is not None:
        merged["strategy"] = strategy
    for key in _PASSTHROUGH_TOP_LEVEL_KEYS:
        if key in flat and flat[key] is not None:
            merged[key] = flat[key]
    return merged


def _read_nested(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    data = _read_mapping(source)
    version = data.get("schema_version", 1)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValidationError(f"Unsupported preset schema_version: {version!r}.")
    if version == 1:
        unknown = set(data) - _FLAT_PRESET_KEYS
        if unknown:
            raise ValidationError(
                f"Unknown preset key(s): {sorted(unknown)}. Allowed keys: "
                f"{sorted(_FLAT_PRESET_KEYS)}."
            )
        flat = {key: value for key, value in data.items() if key != "schema_version"}
        return _nested_from_flat_keys(flat)
    if version in (2, 3):
        unknown = set(data) - _NESTED_PRESET_KEYS
        if unknown:
            raise ValidationError(
                f"Unknown preset key(s): {sorted(unknown)}. Allowed keys: "
                f"{sorted(_NESTED_PRESET_KEYS)}."
            )
        if "optimizer" in data:
            extra = sorted(set(data) & set(_PRESET_TOP_LEVEL_KEYS))
            if extra:
                raise ValidationError(
                    "Preset with top-level 'optimizer' must not also specify "
                    f"{extra}; put the root optimizer's arguments inside "
                    "'optimizer.params'."
                )
            opt_spec = data["optimizer"]
            if not _is_component_spec(opt_spec):
                raise ValidationError(
                    "Preset 'optimizer' must be a component spec mapping with "
                    "'type' and optional 'params'."
                )
            return {"optimizer": opt_spec}
        return {key: data[key] for key in _PRESET_TOP_LEVEL_KEYS if key in data}
    raise ValidationError(f"Unsupported preset schema_version: {version!r}.")


def _contains_unknown(node: Any) -> bool:
    if _is_unknown(node):
        return True
    if isinstance(node, Mapping):
        return any(_contains_unknown(value) for value in node.values())
    if isinstance(node, list | tuple):
        return any(_contains_unknown(value) for value in node)
    return False


def _is_unknown(node: Any) -> bool:
    return (
        isinstance(node, Mapping)
        and set(node) == {"unknown"}
        and isinstance(node["unknown"], str)
    )


def _is_component_spec(node: Any) -> bool:
    return (
        isinstance(node, Mapping)
        and isinstance(node.get("type"), str)
        and set(node) <= {"type", "params", "_registry_stage_metadata"}
    )


def _param_position(position: Position, key: Any) -> Position:
    if isinstance(key, str) and key.isidentifier():
        return position.child_attribute(key)
    if type(key) in (str, int):
        return position.child_key(key)
    return position


def _dict_position(position: Position, key: Any) -> Position:
    if type(key) in (str, int):
        return position.child_key(key)
    return position


def _apply_fills(
    node: Any,
    position: Position,
    fills: Mapping[Position, Any],
    matched: set[Position],
    available: set[Position],
    unknowns: list[tuple[Position, str]],
) -> Any:
    available.add(position)
    if position in fills:
        matched.add(position)
        return fills[position]
    if _is_unknown(node):
        unknowns.append((position, node["unknown"]))
        return node
    if isinstance(node, Mapping):
        if _is_component_spec(node):
            result = dict(node)
            if "params" in node:
                params = node["params"]
                if isinstance(params, Mapping):
                    result["params"] = {
                        key: _apply_fills(
                            value,
                            _param_position(position, key),
                            fills,
                            matched,
                            available,
                            unknowns,
                        )
                        for key, value in params.items()
                    }
                elif isinstance(params, list | tuple):
                    result["params"] = [
                        _apply_fills(
                            value,
                            position.child_index(index),
                            fills,
                            matched,
                            available,
                            unknowns,
                        )
                        for index, value in enumerate(params)
                    ]
            return result
        return {
            key: _apply_fills(
                value,
                _dict_position(position, key),
                fills,
                matched,
                available,
                unknowns,
            )
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [
            _apply_fills(
                value,
                position.child_index(index),
                fills,
                matched,
                available,
                unknowns,
            )
            for index, value in enumerate(node)
        ]
    if isinstance(node, tuple):
        return tuple(
            _apply_fills(
                value,
                position.child_index(index),
                fills,
                matched,
                available,
                unknowns,
            )
            for index, value in enumerate(node)
        )
    return node


def _serialize_flat_components(
    components: Mapping[str, Any],
) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    policy = _PresetWritePolicy()
    for name, value in components.items():
        if value is None:
            continue
        flat[name] = _to_spec_with_unknown(
            value,
            position=Position().child_attribute(name),
            policy=policy,
        )
    for message in policy.events:
        warnings.warn(message, UserWarning, stacklevel=3)
    return flat


def _refuse_unavailable_fidelity(value: Any) -> None:
    """Refuse a loaded configuration that contains a fidelity planner."""
    from saealib.planning import _fidelity_planner_error

    error = _fidelity_planner_error(value)
    if error is not None:
        raise error


def _load_preset_kwargs(
    nested: Mapping[str, Any],
    *,
    fill: Mapping[str, Any] | None = None,
    components: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    tree: dict[str, Any] = dict(nested)
    if components:
        tree = _nested_from_flat_keys(_serialize_flat_components(components), tree)
    loaded = {key: build(value) for key, value in _checked_specs(tree, fill).items()}
    _refuse_unavailable_fidelity(loaded)
    return loaded


def _checked_specs(
    nested: Mapping[str, Any],
    fill: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if fill is None:
        fill_values: dict[Position, Any] = {}
    elif isinstance(fill, Mapping):
        fill_values = {}
        for key, value in fill.items():
            if not isinstance(key, str):
                raise ValidationError("Preset fill keys must be position strings.")
            try:
                position = Position.parse(key)
            except ValidationError as error:
                raise ValidationError(
                    f"Invalid preset fill position {key!r}: {error}"
                ) from error
            if position in fill_values:
                raise ValidationError(f"Preset fill position {key!r} is repeated.")
            fill_values[position] = value
    else:
        raise ValidationError(
            f"Preset fill must be a mapping, got {type(fill).__name__}."
        )
    ordered = sorted(fill_values)
    for index, position in enumerate(ordered):
        for later in ordered[index + 1 :]:
            if position.is_ancestor_of(later):
                raise ValidationError(
                    f"Preset fill positions overlap: {position} and {later}."
                )
    matched: set[Position] = set()
    available: set[Position] = set()
    unknowns: list[tuple[Position, str]] = []
    transformed: dict[str, Any] = {}
    for key, value in nested.items():
        position = Position().child_attribute(key)
        transformed[key] = _apply_fills(
            value,
            position,
            fill_values,
            matched,
            available,
            unknowns,
        )
    unmatched = sorted(
        str(position) for position in fill_values if position not in matched
    )
    if unmatched:
        positions = sorted(str(position) for position in available)
        raise ValidationError(
            f"Cannot apply preset fill: no position matches {unmatched}. "
            f"Available positions: {positions}."
        )
    if unknowns:
        listed = ", ".join(
            f"{position} ({type_name})" for position, type_name in unknowns
        )
        raise ValidationError(
            f"Cannot load preset: unwritable value(s) remain at {listed}. Pass "
            "them with fill={...}, keyed by these positions."
        )
    return transformed


def _bind_preset_optimizer(
    problem: Any,
    spec: Mapping[str, Any],
    given: tuple[str, ...],
) -> Any:
    """Build an optimizer-form preset spec bound to ``problem``.

    Raises :class:`ValidationError` when *given* names any overlapping argument
    or component variable, or when the preset spec itself passes ``problem``.
    """
    if given:
        names = ", ".join(repr(name) for name in given)
        raise ValidationError(
            f"Cannot combine optimizer-form preset with {names}; "
            "configure them inside 'optimizer.params'."
        )
    spec = _checked_specs({"optimizer": spec}, None)["optimizer"]
    params = dict(spec.get("params") or {})
    if "problem" in params:
        raise ValidationError(
            "Optimizer-form preset must not specify 'problem' inside "
            "'optimizer.params'; the entry point supplies it."
        )
    bound_spec = dict(spec)
    bound_spec["params"] = {**params, "problem": problem}
    built = build(bound_spec)
    _refuse_unavailable_fidelity(built)
    return built


def load_preset(
    source: str | Path | Mapping[str, Any],
    *,
    fill: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a preset file into keyword arguments for ``Optimizer``.

    Parameters
    ----------
    source : str, Path, or Mapping
        Path to a YAML preset file, or an already loaded preset mapping.
        Versions 2 and 3 use the nested component form. Version 3 wraps
        dictionaries containing spec keys as literal values.
        Version 1 flat files are mapped into that form before
        loading.
    fill : mapping of str to object, optional
        Values or whole components keyed by positions such as
        ``"strategy.algorithm.pymoo_algorithm"``.  A value replaces the node at
        its position before any component is built.  For an ``{"unknown": ...}``
        marker left by ``save_preset``, pass the original value or component as
        the fill value under the marker's position string, not the marker itself.

    Returns
    -------
    dict
        Either keyword arguments for ``Optimizer`` for the components in the
        preset, or ``{"optimizer": root}`` when the preset uses top-level
        ``optimizer:`` form (with ``root`` built without ``problem``).

    Raises
    ------
    ValidationError
        If the preset is not valid, a fill position matches nothing, or an
        unwritable ``{"unknown": ...}`` value remains unfilled.
    ConfigurationError
        If the preset contains ``FidelityEvaluation`` or ``FidelityPromotion``.
    """
    return _load_preset_kwargs(_read_nested(source), fill=fill)
