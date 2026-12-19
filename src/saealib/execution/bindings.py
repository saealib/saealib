"""Composition-dependent component and value selection."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import copy, deepcopy
from dataclasses import dataclass
from math import ceil
from typing import Any, cast

from saealib.defaults.keys import INITIAL_ARCHIVE_SIZE, MAX_EVALUATIONS, POPULATION_SIZE
from saealib.defaults.model import DefaultResolution, ResolvedDefault
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.conversion import _merge_records

BINDING_SLOTS = (
    "algorithm",
    "strategy",
    "surrogate_manager",
    "acquisition",
    "evaluation_planner",
    "feedback_builder",
    "evaluator",
    "cbmanager",
    "comparator",
)

_COMPONENT_SLOTS = (*BINDING_SLOTS, "initializer", "termination")

# The comparator is resolved from its own sources: it has no preset entry and
# no strategy default, and the default population size depends on it.
_SELECTION_SLOTS = tuple(slot for slot in _COMPONENT_SLOTS if slot != "comparator")


@dataclass(frozen=True)
class _ComponentOrigin:
    value: object
    source: str
    reason: str
    signature: str


@dataclass(frozen=True)
class _ComponentResolution:
    components: Mapping[str, object]
    bindings: Mapping[str, object]
    origins: Mapping[str, _ComponentOrigin]
    defaults: DefaultResolution
    bundled_preset: str
    feature_encoder: object | None
    feature_encoder_origin: _ComponentOrigin | None
    feature_encoder_space: object | None


@dataclass(frozen=True)
class _Composition:
    components: Mapping[str, object]
    origins: Mapping[str, _ComponentOrigin]
    defaults: DefaultResolution
    bundled_preset: str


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


def _signature(value: object) -> str:
    from saealib.registry import to_spec

    try:
        return repr(to_spec(value))
    except Exception:
        state = getattr(value, "__dict__", None)
        return repr((type(value), state))


def _feature_encoder_signature(value: object) -> str:
    from saealib.registry import to_spec

    try:
        return repr(to_spec(value))
    except Exception:
        return ""


def _comparator_signature(value: object) -> str:
    """Identify a comparator by its plan-relevant settings.

    The constraint and objective tolerances are rewritten during a run and do
    not change the prepared plan, so they stay out of the signature.
    """
    from saealib.registry import _strip_params, to_spec

    try:
        return repr(_strip_params(to_spec(value), "eps_cv", "eps_obj"))
    except Exception:
        return _signature(value)


def _bind_comparator_direction(comparator: object, problem: object) -> None:
    """Give a comparator without a direction the problem's direction."""
    if getattr(comparator, "direction", None) is not None:
        return
    direction = getattr(problem, "direction", None)
    if direction is not None:
        cast(Any, comparator).direction = direction


def _default_comparator(problem: object) -> object:
    """Build the comparator chosen by the problem's objective count."""
    from saealib.comparators import default_comparator

    return default_comparator(
        int(getattr(problem, "n_obj")),
        getattr(problem, "direction", None),
        eps_cv=float(getattr(problem, "eps_cv", 0.0)),
        eps_obj=float(getattr(problem, "eps_obj", 1e-6)),
    )


def _resolve_comparator(
    optimizer: object, problem: object
) -> tuple[object, _ComponentOrigin]:
    """Resolve the comparator slot, falling back to the objective-count default."""
    assigned = getattr(optimizer, "comparator", None)
    origin = _stored_origin(
        getattr(optimizer, "_component_origins", {}), "comparator", assigned
    )
    if assigned is not None and (
        origin is None or origin.source != "framework default"
    ):
        source = origin.source if origin is not None else "direct assignment"
        reason = (
            origin.reason
            if origin is not None
            else "Assigned directly to the optimizer."
        )
        _bind_comparator_direction(assigned, problem)
        return assigned, _ComponentOrigin(
            assigned, source, reason, _comparator_signature(assigned)
        )

    cached = getattr(optimizer, "_comparator_default", None)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] is problem:
        comparator = cached[1]
    else:
        comparator = _default_comparator(problem)
    _bind_comparator_direction(comparator, problem)
    n_obj = int(getattr(problem, "n_obj"))
    selected = "SingleObjectiveComparator" if n_obj == 1 else "NSGA2Comparator"
    return comparator, _ComponentOrigin(
        comparator,
        "framework default",
        f"Selected from the number of objectives: n_obj = {n_obj} uses {selected}.",
        _comparator_signature(comparator),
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


def _stored_origin(
    component_origins: Mapping[str, _ComponentOrigin] | object,
    slot: str,
    value: object,
) -> _ComponentOrigin | None:
    origins = component_origins
    origin = origins.get(slot) if isinstance(origins, Mapping) else None
    return (
        origin
        if isinstance(origin, _ComponentOrigin) and origin.value is value
        else None
    )


def _assigned_candidate(
    component_origins: Mapping[str, _ComponentOrigin] | object,
    slot: str,
    value: object,
) -> tuple[_Candidate | None, _ComponentOrigin | None]:
    if value is None:
        return None, None
    origin = _stored_origin(component_origins, slot, value)
    if origin is None:
        return _Candidate(
            value, "direct assignment", "Assigned directly to the optimizer."
        ), None
    if origin.source in {"setter", "direct assignment"}:
        return _Candidate(value, origin.source, origin.reason), origin
    if origin.source == "framework default":
        return None, origin
    return None, origin


def _build_spec(
    optimizer: object, slot: str, spec: object
) -> tuple[object, object | None]:
    from saealib.registry import _inject_params, build

    problem = getattr(optimizer, "problem")
    dim = problem.dim
    direction = problem.direction
    if slot == "surrogate_manager":
        manager, acquisition = cast(Any, optimizer)._build_components_from_spec(spec)
        return manager, acquisition
    if slot in {"algorithm", "strategy", "termination"}:
        spec = _inject_params(spec, dim=dim, direction=direction)
    return build(spec), None


def _preset_acquisition_spec(spec: object) -> object | None:
    """Return the acquisition a preset manager specification declares itself."""
    if not isinstance(spec, Mapping):
        return None
    params = spec.get("params")
    if not isinstance(params, Mapping):
        return None
    return params.get("acquisition")


def _preset_candidates(
    build_spec: Callable[[str, object], tuple[object, object | None]],
    preset: Mapping[str, object] | None,
    source: str,
    label: str,
    slots: set[str] | None = None,
) -> dict[str, _Candidate]:
    if preset is None:
        return {}
    result: dict[str, _Candidate] = {}
    for slot in (
        "algorithm",
        "surrogate_manager",
        "strategy",
        "evaluation_planner",
        "feedback_builder",
        "termination",
    ):
        if slot not in preset or (slots is not None and slot not in slots):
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


def _resolve_defaults_for(problem: Any, comparator: Any) -> DefaultResolution:
    dim = problem.dim
    reference_points = getattr(comparator, "reference_points", None)
    aligns_to_reference_points = getattr(
        comparator, "aligns_population_to_reference_points", False
    )
    if reference_points is None or not aligns_to_reference_points:
        population = 4 * dim
        population_reason = f"Four individuals per dimension: 4 * {dim} = {population}."
    else:
        n_reference_points = len(reference_points)
        population = 4 * ceil(n_reference_points / 4)
        population_reason = (
            "Population aligned to the available reference points: "
            f"4 * ceil({n_reference_points} / 4) = {population}."
        )
    archive = 5 * dim
    archive_reason = f"Five archive entries per dimension: 5 * {dim} = {archive}."
    if archive < population:
        archive = population
        archive_reason = f"Raised to match the resolved population size: {population}."
    evaluations = 200 * dim
    return DefaultResolution(
        values={
            POPULATION_SIZE: population,
            INITIAL_ARCHIVE_SIZE: archive,
            MAX_EVALUATIONS: evaluations,
        },
        resolved={
            POPULATION_SIZE: ResolvedDefault(
                POPULATION_SIZE,
                population,
                "composition rule",
                population_reason,
            ),
            INITIAL_ARCHIVE_SIZE: ResolvedDefault(
                INITIAL_ARCHIVE_SIZE,
                archive,
                "composition rule",
                archive_reason,
            ),
            MAX_EVALUATIONS: ResolvedDefault(
                MAX_EVALUATIONS,
                evaluations,
                "composition rule",
                f"Two hundred evaluations per dimension: 200 * {dim} = {evaluations}.",
            ),
        },
    )


def _resolve_defaults(optimizer: object, comparator: object) -> DefaultResolution:
    return _resolve_defaults_for(getattr(optimizer, "problem"), comparator)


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


def _resolve_feature_encoder(
    optimizer: object, space: object | None
) -> tuple[object | None, _ComponentOrigin | None]:
    if space is None:
        return None, None
    explicit, origin = _resolve_explicit_feature_encoder(optimizer, space)
    if explicit is not None:
        return explicit, origin

    cached = getattr(optimizer, "_feature_encoder_default", None)
    if (
        isinstance(cached, tuple)
        and len(cached) == 3
        and cached[0] is space
        and cached[1] is not None
    ):
        encoder, reason = cached[1], cached[2]
    else:
        default = _feature_encoder_default(space)
        if default is None:
            return None, None
        encoder, reason = default
    return encoder, _ComponentOrigin(
        encoder,
        "framework default",
        reason,
        f"{id(space)}:{_feature_encoder_signature(encoder)}",
    )


def _resolve_explicit_feature_encoder(
    optimizer: object, space: object | None
) -> tuple[object | None, _ComponentOrigin | None]:
    if space is None:
        return None, None
    services = getattr(space, "services", None)
    getter = getattr(services, "get", None)
    explicit = getter("FeatureEncoder") if callable(getter) else None
    if explicit is None:
        return None, None
    restored_origins = getattr(optimizer, "_component_origins", {})
    restored = (
        restored_origins.get("feature_encoder")
        if isinstance(restored_origins, dict)
        else None
    )
    registration_count = getattr(services, "_feature_encoder_registration_count", None)
    if (
        isinstance(restored, _ComponentOrigin)
        and restored.source == "persisted"
        and restored.value is explicit
        and registration_count is None
    ):
        return explicit, _ComponentOrigin(
            explicit,
            restored.source,
            restored.reason,
            _feature_encoder_signature(explicit),
        )
    return explicit, _ComponentOrigin(
        explicit,
        "explicit SearchSpace configuration",
        "Provided by the configured SearchSpace.",
        _feature_encoder_signature(explicit),
    )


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
    comparator: object | None = None,
    comparator_origin: _ComponentOrigin | None = None,
    component_origins: Mapping[str, _ComponentOrigin] | object = None,
    user_preset: Mapping[str, object] | None = None,
    seed: object = None,
) -> _Composition:
    """Resolve one composition from a problem, strategy, slots and spec builder."""
    raw = {slot: slots.get(slot) for slot in _COMPONENT_SLOTS}
    raw["strategy"] = strategy
    if comparator is None:
        comparator = _default_comparator(problem)
    if not isinstance(component_origins, Mapping):
        component_origins = {}

    explicit: dict[str, _Candidate] = {}
    materialized: dict[str, _ComponentOrigin | None] = {}
    framework: dict[str, _Candidate] = {}
    for slot in _SELECTION_SLOTS:
        candidate, origin = _assigned_candidate(component_origins, slot, raw.get(slot))
        if candidate is not None:
            explicit[slot] = candidate
        elif origin is not None and origin.source == "framework default":
            framework[slot] = _Candidate(
                origin.value,
                "strategy default",
                origin.reason,
            )
        else:
            materialized[slot] = origin

    user_slots = {
        slot
        for slot in _SELECTION_SLOTS
        if user_preset is not None and slot in user_preset
    }
    user_slots.difference_update(explicit)
    persisted_candidates = {
        slot: _Candidate(raw[slot], "persisted", origin.reason)
        for slot, origin in materialized.items()
        if slot in raw and origin is not None and origin.source == "persisted"
    }
    preset_manager_spec = (
        user_preset.get("surrogate_manager")
        if isinstance(user_preset, Mapping)
        else None
    )
    preset_manager_displaced = (
        "surrogate_manager" in explicit or "surrogate_manager" in persisted_candidates
    )
    # A preset surrogate manager supplies the acquisition it is paired with only
    # while that manager is still selected from the preset.  A manager selected by
    # a higher-priority source keeps the acquisition the preset declares itself,
    # but not the acquisition derived from the unselected manager.
    if preset_manager_displaced:
        if (
            preset_manager_spec is not None
            and "acquisition" not in explicit
            and _preset_acquisition_spec(preset_manager_spec) is not None
        ):
            user_slots.add("surrogate_manager")
        else:
            user_slots.discard("surrogate_manager")
    user_candidates = _preset_candidates(
        build_spec,
        user_preset,
        "user preset",
        "the user preset",
        user_slots,
    )

    algorithm = explicit.get("algorithm")
    if algorithm is None:
        algorithm = persisted_candidates.get("algorithm")
    if algorithm is None:
        algorithm = user_candidates.get("algorithm")
    if algorithm is None and materialized.get("algorithm") is not None:
        algorithm = _Candidate(raw.get("algorithm"), "bundled preset", "")

    from saealib.defaults import load_defaults
    from saealib.defaults.loader import select_preset_name

    defaults = load_defaults()
    algorithm_name = None if algorithm is None else type(algorithm.value).__name__
    bundled_name = select_preset_name(defaults, problem, algorithm_name)
    bundled_preset = defaults["presets"][bundled_name]
    selected_strategy = (
        explicit.get("strategy")
        or persisted_candidates.get("strategy")
        or user_candidates.get("strategy")
    )
    bundled_strategy_selected = (
        selected_strategy is None and "strategy" in bundled_preset
    )
    bundled_slots = {
        slot
        for slot in bundled_preset
        if slot in _SELECTION_SLOTS
        and slot not in explicit
        and slot not in persisted_candidates
        and slot not in user_candidates
        and (
            slot not in {"evaluation_planner", "feedback_builder"}
            or bundled_strategy_selected
        )
    }
    bundled_candidates = _preset_candidates(
        build_spec,
        bundled_preset,
        "bundled preset",
        f"the {bundled_name} bundled preset",
        bundled_slots,
    )

    strategy_candidate = selected_strategy or bundled_candidates.get("strategy")
    resolved_strategy = (
        strategy_candidate.value if strategy_candidate is not None else None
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
    persisted_strategy_defaults: dict[str, _Candidate] = {}
    if "strategy" in persisted_candidates:
        for slot in ("evaluation_planner", "feedback_builder"):
            value = strategy_defaults.get(slot)
            if raw.get(slot) is None and value is not None:
                persisted_strategy_defaults[slot] = _Candidate(
                    _strategy_default(resolved_strategy, value),
                    "strategy default",
                    f"Provided by {type(resolved_strategy).__name__} "
                    f"for the {slot} slot.",
                )

    candidates: dict[str, _Candidate] = {}
    for slot in _SELECTION_SLOTS:
        if slot in explicit:
            candidates[slot] = explicit[slot]
        elif slot in persisted_candidates:
            candidates[slot] = persisted_candidates[slot]
        elif slot in user_candidates:
            candidates[slot] = user_candidates[slot]
        elif slot in persisted_strategy_defaults:
            candidates[slot] = persisted_strategy_defaults[slot]
        elif slot in bundled_candidates:
            candidates[slot] = bundled_candidates[slot]
        elif slot in framework:
            candidates[slot] = framework[slot]
        elif slot in strategy_defaults and strategy_defaults[slot] is not None:
            candidates[slot] = _Candidate(
                _strategy_default(resolved_strategy, strategy_defaults[slot]),
                "strategy default",
                f"Provided by {type(resolved_strategy).__name__} for the {slot} slot.",
            )

    if (
        "acquisition" not in candidates
        and candidates.get("surrogate_manager") is not None
    ):
        manager = candidates["surrogate_manager"].value
        from saealib.registry import build

        candidates["acquisition"] = _Candidate(
            build(_default_acquisition_spec(type(manager), problem.direction)),
            "strategy default",
            "Selected from the configured surrogate manager's prediction mode.",
        )

    from saealib.callback import CallbackManager
    from saealib.execution.evaluator import SerialEvaluator
    from saealib.execution.initializer import LHSInitializer
    from saealib.termination import Termination, max_fe

    candidates.setdefault(
        "evaluator",
        _Candidate(
            SerialEvaluator(), "bundled preset", "Uses serial objective evaluation."
        ),
    )
    if raw.get("cbmanager") is None and "cbmanager" not in candidates:
        candidates["cbmanager"] = _Candidate(
            CallbackManager(), "bundled preset", "Uses the optimizer callback manager."
        )
    elif "cbmanager" not in candidates and raw.get("cbmanager") is not None:
        origin = materialized.get("cbmanager")
        if origin is not None:
            candidates["cbmanager"] = _Candidate(
                raw["cbmanager"], origin.source, origin.reason
            )

    defaults_resolution = _resolve_defaults_for(problem, comparator)
    if "initializer" not in explicit:
        if "initializer" in user_candidates:
            candidates["initializer"] = user_candidates["initializer"]
        elif "initializer" in bundled_candidates:
            candidates["initializer"] = bundled_candidates["initializer"]
        elif (
            raw.get("initializer") is None
            or materialized.get("initializer") is not None
        ):
            candidates["initializer"] = _Candidate(
                LHSInitializer(
                    n_init_archive=defaults_resolution.get(INITIAL_ARCHIVE_SIZE),
                    n_init_population=defaults_resolution.get(POPULATION_SIZE),
                    seed=seed,
                ),
                "composition rule",
                "Uses the resolved population and archive sizes.",
            )

    if "termination" not in explicit and "termination" not in candidates:
        if "termination" in user_candidates:
            candidates["termination"] = user_candidates["termination"]
        elif "termination" in bundled_candidates:
            candidates["termination"] = bundled_candidates["termination"]
        elif (
            raw.get("termination") is None
            or materialized.get("termination") is not None
        ):
            candidates["termination"] = _Candidate(
                Termination(max_fe(defaults_resolution.get(MAX_EVALUATIONS))),
                "composition rule",
                "Uses the resolved maximum evaluation count.",
            )

    origins: dict[str, _ComponentOrigin] = {}
    resolved_values: dict[str, object] = {"comparator": comparator}
    if comparator_origin is not None:
        origins["comparator"] = comparator_origin
    reuse_origins = component_origins
    for slot in _SELECTION_SLOTS:
        candidate = candidates.get(slot)
        if candidate is None:
            resolved_values[slot] = raw.get(slot)
            old = (
                reuse_origins.get(slot) if isinstance(reuse_origins, Mapping) else None
            )
            if (
                isinstance(old, _ComponentOrigin)
                and old.source == "persisted"
                and raw.get(slot) is not None
            ):
                origins[slot] = old
            continue
        signature = _signature(candidate.value)
        old = reuse_origins.get(slot) if isinstance(reuse_origins, Mapping) else None
        current = raw.get(slot)
        if (
            isinstance(old, _ComponentOrigin)
            and old.source == "persisted"
            and old.value is current
        ):
            value = current
            reason = old.reason
            source = "persisted"
            signature = old.signature
        elif (
            isinstance(old, _ComponentOrigin)
            and old.value is current
            and old.signature == signature
            and old.source == candidate.source
        ):
            value = current
            reason = old.reason
            source = candidate.source
        else:
            value = candidate.value
            reason = candidate.reason
            source = candidate.source
        resolved_values[slot] = value
        origins[slot] = _ComponentOrigin(value, source, reason, signature)

    for slot in ("initializer", "termination"):
        candidate = candidates.get(slot)
        if candidate is None:
            resolved_values[slot] = raw.get(slot)
            old = (
                reuse_origins.get(slot) if isinstance(reuse_origins, Mapping) else None
            )
            if (
                isinstance(old, _ComponentOrigin)
                and old.source == "persisted"
                and raw.get(slot) is not None
            ):
                origins[slot] = old
            continue
        signature = _signature(candidate.value)
        old = reuse_origins.get(slot) if isinstance(reuse_origins, Mapping) else None
        current = raw.get(slot)
        if (
            isinstance(old, _ComponentOrigin)
            and old.source == "persisted"
            and old.value is current
        ):
            value = current
            reason = old.reason
            source = "persisted"
            signature = old.signature
        elif (
            isinstance(old, _ComponentOrigin)
            and old.value is current
            and old.signature == signature
            and old.source == candidate.source
        ):
            value = current
            reason = old.reason
            source = candidate.source
        else:
            value = candidate.value
            reason = candidate.reason
            source = candidate.source
        resolved_values[slot] = value
        origins[slot] = _ComponentOrigin(value, source, reason, signature)

    defaults_resolution = DefaultResolution(
        values=defaults_resolution.values,
        resolved=defaults_resolution.resolved,
    )
    return _Composition(
        components=resolved_values,
        origins=origins,
        defaults=defaults_resolution,
        bundled_preset=bundled_name,
    )


def resolve_components(
    optimizer: object,
    configured: Mapping[str, object] | None = None,
) -> _ComponentResolution:
    """Resolve one optimizer composition without changing its configuration."""
    raw = {slot: getattr(optimizer, slot, None) for slot in _COMPONENT_SLOTS}
    if configured is not None:
        raw.update(
            {slot: configured[slot] for slot in BINDING_SLOTS if slot in configured}
        )
    problem = getattr(optimizer, "problem")
    comparator, comparator_origin = _resolve_comparator(optimizer, problem)
    feature_encoder_space = getattr(problem, "space", None)
    feature_encoder, feature_encoder_origin = _resolve_explicit_feature_encoder(
        optimizer, feature_encoder_space
    )
    composition = _resolve_composition(
        problem,
        raw.get("strategy"),
        {slot: raw[slot] for slot in _COMPONENT_SLOTS if slot != "strategy"},
        lambda slot, spec: _build_spec(optimizer, slot, spec),
        comparator=comparator,
        comparator_origin=comparator_origin,
        component_origins=getattr(optimizer, "_component_origins", {}),
        user_preset=getattr(optimizer, "_preset", None),
        seed=getattr(optimizer, "seed", None),
    )
    return _ComponentResolution(
        components=composition.components,
        bindings={slot: composition.components.get(slot) for slot in BINDING_SLOTS},
        origins=composition.origins,
        defaults=composition.defaults,
        bundled_preset=composition.bundled_preset,
        feature_encoder=feature_encoder,
        feature_encoder_origin=feature_encoder_origin,
        feature_encoder_space=feature_encoder_space,
    )


def _raw_comparator(component: object) -> object:
    comparator = getattr(component, "comparator", None)
    if comparator is None:
        return None
    return getattr(comparator, "comparator", comparator)


def _origin_record(
    name: str, origin: _ComponentOrigin | None, value: object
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
    slots = {
        name: value for name, value in children.items() if name in _SELECTION_SLOTS
    }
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
    is_old_strategy = (
        strategy is not None
        and not _is_component(strategy)
        and callable(getattr(strategy, "_for_driver", None))
    )
    build_spec = _spec_builder(problem)
    composition: _Composition | None = None

    def compose(
        strategy_argument: object | None, slots: Mapping[str, object]
    ) -> _Composition:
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
        selected = resolved.components.get("strategy")
        if selected is not None:
            if _is_component(selected):
                copied = selected
                record = _origin_record(
                    "strategy", resolved.origins.get("strategy"), copied
                )
                _merge_records(component, (record,) if record is not None else ())
            else:
                names = tuple(getattr(selected, "_DRIVER_CHILD_NAMES", ()))
                children = _children_copy(selected)
                records: list[tuple[str, str, str, int]] = []
                for name in names:
                    value = resolved.components.get(name)
                    if value is None:
                        continue
                    children[name] = value
                    record = _origin_record(name, resolved.origins.get(name), value)
                    if record is not None:
                        records.append(record)
                copied = copy(selected)
                object.__setattr__(copied, "children", children)
                _merge_records(copied, tuple(records))
                record = _origin_record(
                    "strategy", resolved.origins.get("strategy"), copied
                )
                _merge_records(component, (record,) if record is not None else ())
            component.strategy = copied
            strategy = copied
        _prepare_comparator(component, problem)
    elif is_old_strategy:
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
                value = resolved.components.get(name)
                if value is None:
                    continue
                children[name] = value
                record = _origin_record(name, resolved.origins.get(name), value)
                if record is not None:
                    records.append(record)
        copied = copy(strategy)
        object.__setattr__(copied, "children", children)
        _merge_records(copied, tuple(records))
        component.strategy = copied
        strategy = copied
    elif strategy is not None:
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
            if is_old_strategy or (
                not _is_component(strategy)
                and callable(getattr(strategy, "_for_driver", None))
            ):
                slots = _strategy_slots(_children_copy(strategy), component)
            else:
                slots = {}
            resolved = compose(strategy, slots)
        else:
            resolved = composition
        if missing_init:
            initializer = resolved.components.get("initializer")
            if initializer is not None:
                component.initializer = initializer
                record = _origin_record(
                    "initializer", resolved.origins.get("initializer"), initializer
                )
                _merge_records(component, (record,) if record is not None else ())
        if missing_term:
            termination = resolved.components.get("termination")
            if termination is not None:
                component.termination = termination
                record = _origin_record(
                    "termination", resolved.origins.get("termination"), termination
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

    Components are filled in the old-style classes resolved from the bundled
    preset and strategy defaults; the result is converted by the conversion
    function separately.  Strategy children are filled for every optimization
    that has a strategy; default initializer and termination are filled only
    for the outermost optimization.  Inner optimizations that have a strategy
    and omitted them are refused with their position.
    """
    from saealib.component.tree import build_tree
    from saealib.execution._optimization_parts import (
        _optimization_parts,
        _position_problems,
    )

    tree = build_tree(optimizer)
    problems = _position_problems(tree, problem)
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
