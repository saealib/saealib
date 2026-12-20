"""Composition-dependent component and value selection."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import copy, deepcopy
from dataclasses import dataclass
from math import ceil
from typing import Any

from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.conversion import _merge_records


@dataclass(frozen=True)
class _Candidate:
    value: object
    source: str
    reason: str


def _default_acquisition_spec(manager_type: str | type | None, direction) -> dict:
    """Return the default acquisition specification for a surrogate manager."""
    from saealib.registry import get

    if isinstance(manager_type, type):
        manager_cls = manager_type
    else:
        try:
            manager_cls = get(manager_type) if manager_type is not None else None
        except ValidationError:
            manager_cls = None
    from saealib.surrogate.manager import PairwiseSurrogateManager

    if isinstance(manager_cls, type) and issubclass(
        manager_cls, PairwiseSurrogateManager
    ):
        return {"type": "WinRateAcquisition", "params": {}}
    return {"type": "MeanPrediction", "params": {"direction": direction}}


def _build_components_from_spec_static(
    spec: dict, dim: int, direction, *, surrogate: object | None = None
) -> tuple[Any, Any]:
    """Build a surrogate manager and its paired acquisition from a spec."""
    from saealib.registry import _inject_params, build
    from saealib.surrogate.rbf_kernels import GaussianKernel

    manager_spec = deepcopy(spec)
    params = manager_spec.setdefault("params", {})
    if surrogate is None:
        params.setdefault(
            "surrogate",
            {
                "type": "RBFSurrogate",
                "params": {"kernel": GaussianKernel()},
            },
        )
    else:
        params["surrogate"] = surrogate
    acquisition_spec = params.pop("acquisition", None)
    if acquisition_spec is None:
        acquisition_spec = _default_acquisition_spec(
            manager_spec.get("type"), direction
        )
    manager_spec = _inject_params(manager_spec, dim=dim, direction=direction)
    acquisition_spec = _inject_params(acquisition_spec, dim=dim, direction=direction)
    return build(manager_spec), build(acquisition_spec)


def _default_comparator(problem: object) -> object:
    """Build the comparator chosen by the problem's objective count."""
    from saealib.comparators import default_comparator

    return default_comparator(
        int(getattr(problem, "n_obj")),
        getattr(problem, "direction", None),
        eps_cv=float(getattr(problem, "eps_cv", 0.0)),
        eps_obj=float(getattr(problem, "eps_obj", 1e-6)),
    )


def _clone_default(value: object) -> object:
    try:
        return deepcopy(value)
    except Exception:
        try:
            return copy(value)
        except Exception as error:
            raise ConfigurationError(
                f"Cannot create a plan-owned {type(value).__name__} default"
            ) from error


def _strategy_default(strategy: object, value: object) -> object:
    """Keep strategy-owned component objects supplied on the instance."""
    instance_values = getattr(strategy, "__dict__", {})
    if isinstance(instance_values, dict) and any(
        component is value for component in instance_values.values()
    ):
        return value
    return _clone_default(value)


def _preset_candidates(
    build_spec: Callable[[str, object], tuple[object, object | None]],
    preset: Mapping[str, object],
    source: str,
    label: str,
    slots: set[str],
) -> dict[str, _Candidate]:
    result: dict[str, _Candidate] = {}
    for slot in (
        "algorithm",
        "surrogate_manager",
        "strategy",
        "evaluation_planner",
        "feedback_builder",
        "termination",
    ):
        if slot not in slots:
            continue
        value, acquisition = build_spec(slot, preset[slot])
        result[slot] = _Candidate(
            value, source, f"Selected from {label} for the {slot} slot."
        )
        if slot == "surrogate_manager" and acquisition is not None:
            result["acquisition"] = _Candidate(
                acquisition,
                source,
                f"Selected with the surrogate_manager specification in {label}.",
            )
    return result


def _feature_encoder_default_diagnostic(
    space: object,
    encoder: object,
    *,
    source: str,
    reason: str,
    path: ContractPath,
) -> Diagnostic:
    """Return the diagnostic of a framework-default FeatureEncoder choice."""
    space_kind = getattr(getattr(space, "representation", None), "kind", "")
    if space_kind == "vector":
        message = (
            "FeatureEncoder selected identity encoding from framework "
            f"default. Source: {source}. Reason: {reason}"
        )
        severity = Severity.INFO
    else:
        message = (
            "A default encoder was selected. Encoding affects what the "
            "surrogate learns; an explicit choice is recommended. "
            f"Selected {type(encoder).__name__} from {source}: {reason}"
        )
        severity = Severity.WARNING
    return Diagnostic(
        severity=severity,
        code="feature_encoder_default_selected",
        message=message,
        path=path,
    )


def _feature_encoder_default(space: object) -> tuple[object, str] | None:
    from saealib.space.permutation import (
        PermutationSpace,
        _PermutationFeatureEncoder,
    )
    from saealib.space.sequence import SequenceSpace, _SequenceFeatureEncoder
    from saealib.space.vector import VectorSpace, _VectorFeatureEncoder

    if isinstance(space, VectorSpace):
        return (
            _VectorFeatureEncoder(),
            "Identity encoding preserves dense vector values.",
        )
    if isinstance(space, PermutationSpace):
        return (
            _PermutationFeatureEncoder(),
            "The default preserves permutation positions as numeric features.",
        )
    if isinstance(space, SequenceSpace):
        return (
            _SequenceFeatureEncoder(space.alphabet, space.max_length),
            "The default represents sequence elements with padded positional features.",
        )
    return None


def _spec_builder(
    problem: Any,
) -> Callable[[str, object], tuple[object, object | None]]:
    """Return the spec builder for one problem."""

    def build_spec(slot: str, spec: Any) -> tuple[object, object | None]:
        from saealib.registry import _inject_params, build

        if slot == "surrogate_manager":
            return _build_components_from_spec_static(
                spec, problem.dim, problem.direction
            )
        if slot in {"algorithm", "strategy", "termination"}:
            spec = _inject_params(spec, dim=problem.dim, direction=problem.direction)
        return build(spec), None

    return build_spec


def _resolve_composition(
    problem: Any,
    strategy: object | None,
    slots: Mapping[str, object],
    build_spec: Callable[[str, object], tuple[object, object | None]],
    *,
    comparator: object,
) -> dict[str, _Candidate]:
    from saealib.defaults.builtin import _default_composition
    from saealib.execution.initializer import LHSInitializer
    from saealib.termination import Termination, max_fe

    preset = _default_composition()
    available = {slot for slot in preset if slots.get(slot) is None}
    if strategy is not None:
        available.difference_update(
            ("strategy", "evaluation_planner", "feedback_builder")
        )
    candidates = _preset_candidates(
        build_spec, preset, "bundled preset", "the ga_rbf_ib bundled preset", available
    )
    resolved_strategy = (
        strategy if strategy is not None else candidates["strategy"].value
    )
    strategy_defaults: Mapping[str, object] = {}
    default_components = getattr(resolved_strategy, "_default_components", None)
    if callable(default_components):
        try:
            strategy_defaults = default_components()
        except Exception as error:
            raise ConfigurationError(
                f"{type(resolved_strategy).__name__}._default_components() failed: "
                f"{type(error).__name__}: {error}"
            ) from error
    for slot, value in strategy_defaults.items():
        if value is not None and slot not in candidates and slots.get(slot) is None:
            candidates[slot] = _Candidate(
                _strategy_default(resolved_strategy, value),
                "strategy default",
                f"Provided by {type(resolved_strategy).__name__} for the {slot} slot.",
            )
    manager = slots.get("surrogate_manager")
    if (
        manager is not None
        and slots.get("acquisition") is None
        and "acquisition" not in candidates
    ):
        from saealib.registry import build

        candidates["acquisition"] = _Candidate(
            build(_default_acquisition_spec(type(manager), problem.direction)),
            "strategy default",
            "Selected from the configured surrogate manager's prediction mode.",
        )
    dim = problem.dim
    reference_points = getattr(comparator, "reference_points", None)
    if reference_points is not None and getattr(
        comparator, "aligns_population_to_reference_points", False
    ):
        population = 4 * ceil(len(reference_points) / 4)
    else:
        population = 4 * dim
    if slots.get("initializer") is None:
        candidates["initializer"] = _Candidate(
            LHSInitializer(
                n_init_archive=max(5 * dim, population), n_init_population=population
            ),
            "composition rule",
            "Uses the resolved population and archive sizes.",
        )
    if slots.get("termination") is None and "termination" not in candidates:
        candidates["termination"] = _Candidate(
            Termination(max_fe(200 * dim)),
            "composition rule",
            "Uses the resolved maximum evaluation count.",
        )
    return candidates


def _selected(candidates: Mapping[str, _Candidate], name: str) -> Any:
    candidate = candidates.get(name)
    return candidate.value if candidate is not None else None


def _raw_comparator(component: object) -> object:
    comparator = getattr(component, "comparator", None)
    if comparator is None:
        return None
    return getattr(comparator, "comparator", comparator)


def _origin_record(
    name: str, origin: _Candidate | None, value: object
) -> tuple[str, str, str, int] | None:
    if origin is None or value is None:
        return None
    return (name, origin.source, origin.reason, id(value))


def _prepare_comparator(component: object, problem: object) -> None:
    if getattr(component, "comparator", None) is not None:
        return
    prepare = getattr(component, "_prepare_comparator", None)
    if callable(prepare):
        prepare(problem)


def _children_copy(strategy: object) -> dict[str, Any]:
    children = getattr(strategy, "children", None)
    return dict(children) if isinstance(children, Mapping) else {}


def _strategy_slots(
    children: Mapping[str, object], component: Any
) -> dict[str, object]:
    slots = dict(children)
    slots["initializer"] = getattr(component, "initializer", None)
    slots["termination"] = getattr(component, "termination", None)
    return slots


def _fill_optimization_defaults(
    component: Any, problem: object, position: Any, *, outer: bool
) -> None:
    from saealib.component.tree import _is_component

    omitted = getattr(component, "_omitted_components", None)
    if not isinstance(omitted, set):
        omitted = set()
    strategy = getattr(component, "strategy", None)
    strategy_omitted = strategy is None and "strategy" in omitted
    has_driver_children = (
        strategy is not None
        and not _is_component(strategy)
        and callable(getattr(strategy, "_for_driver", None))
    )
    build_spec = _spec_builder(problem)
    composition: dict[str, _Candidate] | None = None

    def compose(
        strategy_argument: object | None, slots: Mapping[str, object]
    ) -> dict[str, _Candidate]:
        nonlocal composition
        if composition is None:
            comparator = _raw_comparator(component)
            if comparator is None:
                comparator = _default_comparator(problem)
            composition = _resolve_composition(
                problem,
                strategy_argument,
                slots,
                build_spec,
                comparator=comparator,
            )
        return composition

    if strategy_omitted:
        _prepare_comparator(component, problem)
        resolved = compose(None, _strategy_slots({}, component))
        selected = _selected(resolved, "strategy")
        if selected is not None:
            if _is_component(selected):
                copied = selected
                record = _origin_record("strategy", resolved.get("strategy"), copied)
                _merge_records(component, (record,) if record is not None else ())
            else:
                names = tuple(getattr(selected, "_DRIVER_CHILD_NAMES", ()))
                children = _children_copy(selected)
                records: list[tuple[str, str, str, int]] = []
                for name in names:
                    value = _selected(resolved, name)
                    if value is None:
                        continue
                    children[name] = value
                    record = _origin_record(name, resolved.get(name), value)
                    if record is not None:
                        records.append(record)
                copied = copy(selected)
                object.__setattr__(copied, "children", children)
                _merge_records(copied, tuple(records))
                record = _origin_record("strategy", resolved.get("strategy"), copied)
                _merge_records(component, (record,) if record is not None else ())
            component.strategy = copied
            strategy = copied
        _prepare_comparator(component, problem)
    elif has_driver_children:
        _prepare_comparator(component, problem)
        names = tuple(getattr(strategy, "_DRIVER_CHILD_NAMES", ()))
        original_children = _children_copy(strategy)
        children = dict(original_children)
        missing = [
            name
            for name in names
            if name not in original_children
            and name not in ("evaluation_planner", "feedback_builder")
        ]
        records = []
        if missing:
            resolved = compose(strategy, _strategy_slots(original_children, component))
            for name in missing:
                value = _selected(resolved, name)
                if value is None:
                    continue
                children[name] = value
                record = _origin_record(name, resolved.get(name), value)
                if record is not None:
                    records.append(record)
        copied = copy(strategy)
        object.__setattr__(copied, "children", children)
        _merge_records(copied, tuple(records))
        component.strategy = copied
        strategy = copied
    elif strategy is not None:
        from saealib.strategies.direct import DirectStrategy

        if isinstance(strategy, DirectStrategy):
            _prepare_comparator(component, problem)
            updates: list[tuple[str, Any]] = []
            records = []
            direct_slots = {
                name: getattr(strategy, name, None)
                for name in strategy._required_children
                if getattr(strategy, name, None) is not None
            }
            if getattr(strategy, "algorithm", None) is None:
                resolved = compose(strategy, _strategy_slots(direct_slots, component))
                value = _selected(resolved, "algorithm")
                if value is not None:
                    updates.append(("algorithm", value))
                    record = _origin_record(
                        "algorithm", resolved.get("algorithm"), value
                    )
                    if record is not None:
                        records.append(record)
            if updates:
                copied = copy(strategy)
                for name, value in updates:
                    object.__setattr__(copied, name, value)
                _merge_records(copied, tuple(records))
                component.strategy = copied
                strategy = copied
        else:
            _prepare_comparator(component, problem)

    strategy_present = strategy is not None

    missing_init = (
        outer
        and strategy_present
        and "initializer" in omitted
        and getattr(component, "initializer", None) is None
    )
    missing_term = (
        outer
        and strategy_present
        and "termination" in omitted
        and getattr(component, "termination", None) is None
    )
    if missing_init or missing_term:
        if composition is None:
            _prepare_comparator(component, problem)
            if has_driver_children:
                slots = _strategy_slots(_children_copy(strategy), component)
            else:
                from saealib.strategies.direct import DirectStrategy

                if isinstance(strategy, DirectStrategy):
                    slots = _strategy_slots(
                        {
                            name: getattr(strategy, name, None)
                            for name in strategy._required_children
                            if getattr(strategy, name, None) is not None
                        },
                        component,
                    )
                else:
                    slots = {}
            resolved = compose(strategy, slots)
        else:
            resolved = composition
        if missing_init:
            initializer = _selected(resolved, "initializer")
            if initializer is not None:
                component.initializer = initializer
                record = _origin_record(
                    "initializer", resolved.get("initializer"), initializer
                )
                _merge_records(component, (record,) if record is not None else ())
        if missing_term:
            termination = _selected(resolved, "termination")
            if termination is not None:
                component.termination = termination
                record = _origin_record(
                    "termination", resolved.get("termination"), termination
                )
                _merge_records(component, (record,) if record is not None else ())

    if not outer and strategy_present:
        missing_required = [
            name
            for name in ("initializer", "termination")
            if name in omitted and getattr(component, name, None) is None
        ]
        if missing_required:
            names = " and ".join(missing_required)
            raise ConfigurationError(
                f"{position}: the inner optimization omits {names}; an inner "
                "optimization with a strategy needs both an initializer and a "
                "termination"
            )

    if isinstance(getattr(component, "_omitted_components", None), set):
        getattr(component, "_omitted_components").clear()


def _fill_defaults(optimizer: Any, problem: Any) -> Any:
    """Fill omitted parts of ``optimizer`` for ``problem`` in place.

    Components are selected from the bundled
    preset and strategy defaults; the result is converted by the conversion
    function separately.  Strategy children are filled for every optimization
    that has a strategy; default initializer and termination are filled only
    for the outermost optimization.  Inner optimizations that have a strategy
    and omitted them are refused with their position.
    """
    from saealib.component.tree import build_tree
    from saealib.execution._optimization_parts import (
        _optimization_parts,
        position_problems,
    )

    tree = build_tree(optimizer)
    problems = position_problems(tree, problem)
    parts = _optimization_parts(tree)
    for position in sorted(parts, key=lambda part_position: len(part_position.parts)):
        part = parts[position]
        component = part.tree[position]
        _fill_optimization_defaults(
            component,
            problems[position],
            position,
            outer=position == tree.root_position,
        )
    return optimizer
