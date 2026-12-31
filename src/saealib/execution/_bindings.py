"""Composition-dependent component and value selection."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import copy, deepcopy
from dataclasses import dataclass
from math import ceil
from typing import Any

from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError


def _merge_records(component: Any, records: tuple[Any, ...]) -> None:
    """Append provenance records to ``component``, avoiding duplicates."""
    if not records:
        return
    existing = tuple(getattr(component, "_default_component_provenance", ()))
    merged = list(existing)
    for record in records:
        if record not in merged:
            merged.append(record)
    if merged != list(existing):
        object.__setattr__(component, "_default_component_provenance", tuple(merged))


@dataclass(frozen=True)
class _Candidate:
    value: object
    source: str
    reason: str


def _default_acquisition_spec(manager_type: str | type | None) -> dict:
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
    return {"type": "MeanPrediction", "params": {}}


def _build_components_from_spec_static(
    spec: dict,
    dim: int,
    *,
    surrogate: object | None = None,
    problem: object | None = None,
    default: bool = False,
) -> tuple[Any, Any]:
    """Build a surrogate manager and its paired acquisition from a spec."""
    from saealib.registry import _inject_params, build
    from saealib.surrogate.rbf_kernels import GaussianKernel

    manager_spec = deepcopy(spec)
    params = manager_spec.setdefault("params", {})
    used_default_targets = False
    if (
        default
        and problem is not None
        and getattr(problem, "constraints", None)
        and "targets" not in params
    ):
        params.pop("training_set", None)
        params["targets"] = ["f", "g"]
        used_default_targets = True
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
        acquisition_spec = _default_acquisition_spec(manager_spec.get("type"))
    manager_spec = _inject_params(manager_spec, dim=dim)
    acquisition_spec = _inject_params(acquisition_spec, dim=dim)
    manager = build(manager_spec)
    if used_default_targets:
        object.__setattr__(manager, "_default_learning_targets", True)
    return manager, build(acquisition_spec)


def _default_comparator(problem: object) -> object:
    """Build the comparator chosen by the problem's objective count."""
    from saealib.comparators import default_comparator

    return default_comparator(int(getattr(problem, "n_obj")))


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
                spec, problem.dim, problem=problem, default=True
            )
        if slot in {"algorithm", "strategy", "termination"}:
            spec = _inject_params(spec, dim=problem.dim)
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
    from saealib._defaults.builtin import _default_composition
    from saealib.initializers import LHSInitializer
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
            build(_default_acquisition_spec(type(manager))),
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


def _ensure_comparator(component: Any, problem: Any) -> None:
    """Ensure an optimizer component carries its own Comparator."""
    from saealib.comparators.comparators import (
        _is_framework_default_comparator,
        _mark_framework_default_comparator,
    )
    from saealib.component._bindings import _binding_of
    from saealib.execution.driving import (
        _declare_required_comparator,
        _set_comparator_default_provenance,
        _written_comparator_parameters,
    )

    if not hasattr(component, "comparator"):
        return

    def _own_copy(comparator: Any) -> Any:
        copied = copy(comparator)
        rule = getattr(comparator, "constraint_rule", None)
        if rule is not None:
            copied.constraint_rule = deepcopy(rule)
        return copied

    published = getattr(component, "comparator", None)
    if published is None and getattr(component, "strategy", None) is None:
        return
    if published is None or _is_framework_default_comparator(published):
        selected = _default_comparator(problem)
        placed = _own_copy(selected)
        written = _written_comparator_parameters(published)
        if written:
            placed.set_params(**written)
        if published is not None:
            rule = getattr(published, "constraint_rule", None)
            if rule is not None and hasattr(placed, "constraint_rule"):
                object.__setattr__(placed, "constraint_rule", deepcopy(rule))
        _mark_framework_default_comparator(placed)
        component.comparator = placed
        _set_comparator_default_provenance(component, problem, selected)
    elif _binding_of(published) is None:
        component.comparator = _own_copy(published)
    if getattr(component, "comparator", None) is not None:
        _declare_required_comparator(component)


def _strategy_child_slots(strategy: object) -> dict[str, object]:
    """Return the non-None child attributes of a strategy component."""
    slots: dict[str, object] = {}
    for name in (
        "algorithm",
        "surrogate_manager",
        "acquisition",
        "evaluation_planner",
        "feedback_builder",
        "feature_encoder",
    ):
        value = getattr(strategy, name, None)
        if value is not None:
            slots[name] = value
    return slots


def _strategy_accepts_slot(strategy: object, slot: str) -> bool:
    """Return whether ``strategy`` exposes the named child position."""
    annotations = getattr(type(strategy), "__annotations__", {})
    required = getattr(strategy, "_required_children", ())
    return slot in required or slot in annotations or hasattr(strategy, slot)


def _wrap_surrogate_argument(surrogate: object, problem: object) -> Any:
    """Wrap a bare ``Surrogate`` in the default surrogate manager."""
    from saealib._defaults.builtin import _default_composition

    preset = _default_composition()
    manager, _ = _build_components_from_spec_static(
        preset["surrogate_manager"],
        int(getattr(problem, "dim")),
        surrogate=surrogate,
        problem=problem,
        default=True,
    )
    return manager


def _place_strategy_children(
    strategy: Any,
    children: Mapping[str, Any],
    *,
    problem: object | None,
) -> tuple[Any, dict[str, Any]]:
    """Place explicit child arguments on a shallow copy of ``strategy``.

    Returns ``(copied_strategy, deferred)``.  ``surrogate`` values that are
    bare ``Surrogate`` instances are deferred when ``problem`` is ``None`` so
    the default manager can be built during preparation.
    """
    from saealib.algorithms.base import _require_role
    from saealib.surrogate.base import Surrogate
    from saealib.surrogate.manager import SurrogateManager

    strategy_name = type(strategy).__name__
    slot_for_arg = {
        "algorithm": ("algorithm", "algorithm"),
        "acquisition": ("acquisition", "acquisition"),
        "surrogate": ("surrogate_manager", "surrogate_manager"),
    }
    updates: list[tuple[str, Any]] = []
    deferred: dict[str, Any] = {}

    for arg, value in children.items():
        slot, role = slot_for_arg[arg]
        if not _strategy_accepts_slot(strategy, slot):
            raise ConfigurationError(
                f"{strategy_name} has no {slot!r} position and {arg} cannot be "
                f"added to {strategy_name}; its children are given when it is "
                f"built; pass a strategy that accepts {arg} or drop {arg}."
            )
        if getattr(strategy, slot, None) is not None:
            article = "an" if slot[0] in "aeiou" else "a"
            raise ConfigurationError(
                f"{strategy_name}: {arg} was given and the strategy already has "
                f"{article} {slot} child; pass one of them."
            )
        if arg == "surrogate":
            if isinstance(value, SurrogateManager):
                updates.append((slot, value))
            elif isinstance(value, Surrogate):
                if problem is None:
                    deferred[arg] = value
                else:
                    updates.append((slot, _wrap_surrogate_argument(value, problem)))
            else:
                raise ConfigurationError(
                    f"surrogate must be a Surrogate or SurrogateManager instance "
                    f"for {strategy_name}, got {type(value).__name__}."
                )
        else:
            checked = _require_role(value, role, owner=f"Optimizer({strategy_name})")
            updates.append((slot, checked))

    copied = copy(strategy)
    for slot, value in updates:
        object.__setattr__(copied, slot, value)
    return copied, deferred


def _strategy_slots(
    children: Mapping[str, object], component: Any
) -> dict[str, object]:
    slots = dict(children)
    slots["initializer"] = getattr(component, "initializer", None)
    slots["termination"] = getattr(component, "termination", None)
    return slots


def _is_untouched_default_manager(manager: Any) -> bool:
    """Return whether ``manager`` still has the bundled default configuration."""
    from saealib._defaults.builtin import _default_composition
    from saealib.component._transforms import _own_setting
    from saealib.surrogate.base import ComparisonSurrogate
    from saealib.surrogate.manager import SurrogateManager

    default = _default_composition().get("surrogate_manager")
    if not isinstance(default, Mapping) or not isinstance(manager, SurrogateManager):
        return False
    if type(manager).__name__ != default.get("type"):
        return False
    params = default["params"]
    if _own_setting(manager) is not None:
        return False
    if isinstance(getattr(manager, "surrogate", None), ComparisonSurrogate):
        return False
    if getattr(manager, "_target_declarations", None) is not None:
        return False
    if getattr(manager, "accuracy_evaluator", None) is not None:
        return False
    if getattr(manager, "surrogate", None) is None:
        return False
    training_set = getattr(manager, "training_set", None)
    default_set = params["training_set"]
    if type(training_set).__name__ != default_set["type"]:
        return False
    if (
        getattr(training_set, "n_neighbors", None)
        != default_set["params"]["n_neighbors"]
    ):
        return False
    return _own_setting(training_set) is None


def _fill_optimization_defaults(
    component: Any, problem: object, position: Any, *, outer: bool
) -> None:
    omitted = getattr(component, "_omitted_components", None)
    if not isinstance(omitted, set):
        omitted = set()
    pending_children = getattr(component, "_pending_strategy_children", None)
    pending: dict[str, Any] = (
        dict(pending_children) if isinstance(pending_children, Mapping) else {}
    )
    if hasattr(component, "violation_aggregator") and (
        getattr(component, "violation_aggregator", None) is None
    ):
        from saealib.problem.constraint import ViolationAggregator

        component.violation_aggregator = ViolationAggregator()
    strategy = getattr(component, "strategy", None)
    if strategy is not None and problem is not None:
        manager = getattr(strategy, "surrogate_manager", None)
        if getattr(problem, "constraints", None) and _is_untouched_default_manager(
            manager
        ):
            surrogate = getattr(manager, "surrogate", None)
            if surrogate is not None:
                copied = copy(strategy)
                copied.surrogate_manager = _wrap_surrogate_argument(surrogate, problem)
                component.strategy = copied
                strategy = copied
    strategy_omitted = strategy is None and "strategy" in omitted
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
        _ensure_comparator(component, problem)
        from saealib.surrogate.manager import SurrogateManager

        given = pending.get("surrogate")
        children = (
            {"surrogate_manager": given} if isinstance(given, SurrogateManager) else {}
        )
        resolved = compose(None, _strategy_slots(children, component))
        selected = _selected(resolved, "strategy")
        if selected is not None:
            copied = copy(selected)
            records: list[tuple[str, str, str, int]] = []
            if pending:
                copied, remaining = _place_strategy_children(
                    copied, pending, problem=problem
                )
                object.__setattr__(component, "_pending_strategy_children", remaining)
                pending = remaining
            child_names = (
                "algorithm",
                "surrogate_manager",
                "acquisition",
                "evaluation_planner",
                "feedback_builder",
                "feature_encoder",
            )
            for name in child_names:
                if not _strategy_accepts_slot(copied, name):
                    continue
                if (
                    name
                    in (
                        "algorithm",
                        "surrogate_manager",
                        "acquisition",
                        "feature_encoder",
                    )
                    and getattr(copied, name, None) is not None
                ):
                    continue
                value = _selected(resolved, name)
                if value is None:
                    continue
                object.__setattr__(copied, name, value)
                record = _origin_record(name, resolved.get(name), value)
                if record is not None:
                    records.append(record)
            _merge_records(copied, tuple(records))
            record = _origin_record("strategy", resolved.get("strategy"), copied)
            _merge_records(component, (record,) if record is not None else ())
            component.strategy = copied
            strategy = copied
        _ensure_comparator(component, problem)
    elif strategy is not None:
        _ensure_comparator(component, problem)
        if pending:
            strategy, remaining = _place_strategy_children(
                strategy, pending, problem=problem
            )
            object.__setattr__(component, "_pending_strategy_children", remaining)
            component.strategy = strategy
            pending = remaining
        from saealib.strategies.base import OptimizationStrategy

        if isinstance(strategy, OptimizationStrategy) and getattr(
            strategy, "_required_children", ()
        ):
            present_slots = _strategy_child_slots(strategy)
            missing = [
                name
                for name in (
                    "algorithm",
                    "surrogate_manager",
                    "acquisition",
                    "feature_encoder",
                )
                if _strategy_accepts_slot(strategy, name) and name not in present_slots
            ]
            if missing:
                resolved = compose(strategy, _strategy_slots(present_slots, component))
                updates: list[tuple[str, Any]] = []
                records = []
                for name in missing:
                    value = _selected(resolved, name)
                    if value is None:
                        continue
                    updates.append((name, value))
                    record = _origin_record(name, resolved.get(name), value)
                    if record is not None:
                        records.append(record)
                if updates:
                    copied = copy(strategy)
                    for name, value in updates:
                        object.__setattr__(copied, name, value)
                    _merge_records(copied, tuple(records))
                    component.strategy = copied
                    strategy = copied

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
            _ensure_comparator(component, problem)
            slots = _strategy_slots(_strategy_child_slots(strategy), component)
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
    preset and strategy defaults.  Strategy children are filled for every optimization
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
