"""Saved presets from earlier schema versions and component names."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import yaml
from _support.invariants import checked_public_entry
from _support.values import recorded_problem

from saealib import (
    Optimizer,
    Problem,
    TerminationCondition,
    load_preset,
    max_fe,
    minimize,
    save_preset,
)
from saealib.acquisition import MeanPrediction
from saealib.component import Component
from saealib.crossover import SBX
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.registry import to_spec
from saealib.strategy import Direct, GenerationBased

_migration = importlib.import_module("saealib._migration")
_registry = importlib.import_module("saealib.registry")


def _old_registered_names() -> dict[str, str]:
    pairs = {}
    for old, new in _migration._OLD_TO_NEW.items():
        old_name = old.removeprefix("saealib.")
        new_name = new.removeprefix("saealib.")
        if "." in old_name or new_name not in _registry._BUILTIN_REGISTRY:
            continue
        pairs[old_name] = new_name
    return pairs


def _old_ga_document() -> dict:
    return {
        "type": "GA",
        "params": {
            "crossover": {
                "type": "CrossoverBLXAlpha",
                "params": {"prob": 0.7, "alpha": 0.4},
            },
            "mutation": {
                "type": "MutationUniform",
                "params": {"prob_var": 0.3},
            },
            "parent_selection": {"type": "SequentialSelection"},
            "survivor_selection": {"type": "TruncationSelection"},
        },
    }


_NON_MIGRATED_REGISTERED_NAMES = frozenset(
    {
        "algorithm.DE",
        "algorithm.EnsembleDE",
        "algorithm.GDE3",
        "algorithm.de.BestBase",
        "algorithm.de.CoDEAllocation",
        "algorithm.de.CoDEControl",
        "algorithm.de.CurrentToBestBase",
        "algorithm.de.CurrentToPBestBase",
        "algorithm.de.CurrentToRandomBase",
        "algorithm.de.DominanceReplacement",
        "algorithm.de.JADEControl",
        "algorithm.de.JDEControl",
        "algorithm.de.MidpointToParentMutantRepair",
        "algorithm.de.OneToOneReplacement",
        "algorithm.de.RandomBase",
        "algorithm.de.RandomToBestBase",
        "algorithm.de.SHADEControl",
        "algorithm.de.SaDEAllocation",
        "algorithm.de.SaDEControl",
        "algorithm.de.Variant",
        "crossover.Binomial",
        "crossover.Exponential",
        "crossover.NoCrossover",
    }
)


def test_old_registered_names_cover_the_current_builtin_registry() -> None:
    pairs = _old_registered_names()
    assert len(pairs) == 62
    migrated = set(pairs.values())
    assert migrated.isdisjoint(_NON_MIGRATED_REGISTERED_NAMES)
    assert migrated | _NON_MIGRATED_REGISTERED_NAMES == set(_registry._BUILTIN_REGISTRY)
    assert frozenset(pairs) == _migration._OLD_REGISTERED_NAMES


@pytest.mark.parametrize("version", [None, 1, 2, 3])
def test_every_old_registered_name_converts_to_the_current_registered_name(
    version: int | None,
) -> None:
    for old_name, new_name in _old_registered_names().items():
        document = {}
        if version is not None:
            document["schema_version"] = version
        document["termination"] = {"type": old_name, "params": {}}
        expected = {
            "schema_version": 4,
            "termination": {"type": new_name, "params": {}},
        }
        converted = _migration._converted_preset_document(document)
        assert converted == expected
        assert _migration._converted_preset_document(expected) == expected


@pytest.mark.parametrize("version", [1, 2, 3])
def test_old_preset_with_feedback_builder_keyword_loads(version: int) -> None:
    if version == 1:
        document = {
            "schema_version": 1,
            "algorithm": _old_ga_document(),
            "strategy": {
                "type": "IndividualBasedStrategy",
                "params": {"evaluation_ratio": 0.2},
            },
            "feedback_builder": {"type": "TrueOnlyFeedback", "params": {}},
            "termination": {"type": "max_fe", "params": {"value": 12}},
        }
    else:
        document = {
            "schema_version": version,
            "strategy": {
                "type": "IndividualBasedStrategy",
                "params": {
                    "evaluation_ratio": 0.2,
                    "algorithm": _old_ga_document(),
                    "feedback_builder": {
                        "type": "TrueOnlyFeedback",
                        "params": {},
                    },
                },
            },
            "termination": {"type": "max_fe", "params": {"value": 12}},
        }

    loaded = load_preset(document)

    assert type(loaded["strategy"]).__name__ == "IndividualBased"
    assert loaded["strategy"].evaluation_ratio == pytest.approx(0.2)
    assert type(loaded["strategy"].feedback).__name__ == "TrueOnly"
    algorithm = loaded["strategy"].algorithm
    assert type(algorithm).__name__ == "GA"
    assert type(algorithm.crossover).__name__ == "BLXAlpha"
    assert type(algorithm.mutation).__name__ == "Uniform"
    assert type(algorithm.parent_selection).__name__ == "Sequential"
    assert type(algorithm.survivor_selection).__name__ == "Truncation"
    assert isinstance(loaded["termination"], TerminationCondition)


def test_current_preset_keeps_user_registered_component_name() -> None:
    class User(Component):
        def __init__(self, k: int = 5) -> None:
            self.k = k

    name = "PresetUserComponent"
    missing = object()
    previous = _registry._REGISTRY.get(name, missing)
    try:
        _registry.register(name)(User)
        spec = to_spec(User())
        assert spec == {"type": name, "params": {"k": 5}}

        loaded = load_preset({"schema_version": 4, "strategy": spec})

        assert type(loaded["strategy"]) is User
        assert loaded["strategy"].k == 5
    finally:
        if previous is missing:
            _registry._REGISTRY.pop(name, None)
        else:
            _registry._REGISTRY[name] = previous


def test_registering_an_earlier_registered_short_name_is_refused() -> None:
    class Custom(Component):
        pass

    for old_name, new_name in _old_registered_names().items():
        with pytest.raises(ValidationError) as raised:
            _registry.register(old_name)(Custom)
        message = str(raised.value)
        assert old_name in message
        assert new_name in message
        assert old_name not in _registry._REGISTRY


def test_earlier_preset_keeps_custom_registered_name_matching_renamed() -> None:
    class MutationPolynomial(Component):
        def __init__(self, prob_var: float = 0.3, eta: float = 20.0) -> None:
            self.prob_var = prob_var
            self.eta = eta

    name = "MutationPolynomial"
    missing = object()
    previous = _registry._REGISTRY.get(name, missing)
    try:
        _registry.register()(MutationPolynomial)
        document = {
            "schema_version": 3,
            "strategy": {
                "type": name,
                "params": {"prob_var": 0.25, "eta": 15.0},
            },
        }

        converted = _migration._converted_preset_document(document)
        assert converted["strategy"]["type"] == name
        loaded = load_preset(document)
        assert type(loaded["strategy"]) is MutationPolynomial
        assert loaded["strategy"].prob_var == pytest.approx(0.25)
        assert loaded["strategy"].eta == pytest.approx(15.0)
    finally:
        if previous is missing:
            _registry._REGISTRY.pop(name, None)
        else:
            _registry._REGISTRY[name] = previous


def test_earlier_preset_keeps_custom_module_dotted_path_matching_a_renamed_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("algorithms")

    class PSO(Component):
        def __init__(self, size: int = 5) -> None:
            self.size = size

    PSO.__module__ = module.__name__
    setattr(module, "PSO", PSO)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    document = {
        "schema_version": 3,
        "strategy": {
            "type": "algorithms.PSO",
            "params": {"size": 7},
        },
    }

    converted = _migration._converted_preset_document(document)
    assert converted["strategy"]["type"] == "algorithms.PSO"
    loaded = load_preset(document)
    assert type(loaded["strategy"]) is PSO
    assert loaded["strategy"].size == 7


@pytest.mark.parametrize("version", [1, 3, 4])
def test_registered_component_keeps_feedback_builder_parameter_in_presets(
    version: int,
) -> None:
    class Custom(Component):
        def __init__(self, feedback_builder: int = 0) -> None:
            self.feedback_builder = feedback_builder

    name = "PresetFeedbackParameter"
    missing = object()
    previous = _registry._REGISTRY.get(name, missing)
    try:
        _registry.register(name)(Custom)
        if version == 1:
            document = {
                "schema_version": version,
                "strategy": {"type": name, "params": {}},
                "feedback_builder": 3,
            }
        else:
            document = {
                "schema_version": version,
                "strategy": {
                    "type": name,
                    "params": {"feedback_builder": 3},
                },
            }

        loaded = load_preset(document)

        strategy = loaded["strategy"]
        assert type(strategy) is Custom
        assert strategy.feedback_builder == 3
    finally:
        if previous is missing:
            _registry._REGISTRY.pop(name, None)
        else:
            _registry._REGISTRY[name] = previous


def test_registered_component_keeps_both_feedback_parameters_when_given() -> None:
    class Custom(Component):
        def __init__(self, feedback_builder: int = 0, feedback: int = 0) -> None:
            self.feedback_builder = feedback_builder
            self.feedback = feedback

    name = "PresetBothFeedbackParameters"
    missing = object()
    previous = _registry._REGISTRY.get(name, missing)
    try:
        _registry.register(name)(Custom)
        loaded = load_preset(
            {
                "schema_version": 3,
                "strategy": {
                    "type": name,
                    "params": {"feedback_builder": 3, "feedback": 4},
                },
            }
        )

        strategy = loaded["strategy"]
        assert strategy.feedback_builder == 3
        assert strategy.feedback == 4
    finally:
        if previous is missing:
            _registry._REGISTRY.pop(name, None)
        else:
            _registry._REGISTRY[name] = previous


def test_colliding_feedback_parameter_keys_keep_both_entries() -> None:
    document = {
        "schema_version": 3,
        "termination": {"type": "max_fe", "params": {"value": 12}},
        "strategy": {
            "type": "IndividualBasedStrategy",
            "params": {
                "evaluation_ratio": 0.2,
                "feedback_builder": {"type": "TrueOnlyFeedback", "params": {}},
                "feedback": 3,
            },
        },
    }

    converted = _migration._converted_preset_document(document)
    params = converted["strategy"]["params"]

    assert params["feedback_builder"] == {
        "type": "feedback.TrueOnly",
        "params": {},
    }
    assert params["feedback"] == 3
    with pytest.raises(ValidationError, match="feedback_builder"):
        load_preset(document)


def test_old_optimizer_form_preset_converts_names_and_keyword() -> None:
    old = {
        "schema_version": 3,
        "optimizer": {
            "type": "Optimizer",
            "params": {
                "strategy": {
                    "type": "IndividualBasedStrategy",
                    "params": {
                        "evaluation_ratio": 0.2,
                        "feedback_builder": {
                            "type": "TrueOnlyFeedback",
                            "params": {},
                        },
                    },
                },
            },
        },
    }

    converted = _migration._converted_preset_document(old)

    optimizer = converted["optimizer"]
    assert optimizer["type"] == "execution.optimizer.Optimizer"
    strategy = optimizer["params"]["strategy"]
    assert strategy["type"] == "strategy.IndividualBased"
    assert strategy["params"]["feedback"] == {
        "type": "feedback.TrueOnly",
        "params": {},
    }
    assert "feedback_builder" not in strategy["params"]


def test_old_public_driving_paths_convert_to_the_split_modules() -> None:
    assert (
        _migration._migrated_path("saealib.execution.driving.Optimizer")
        == "saealib.execution.optimizer.Optimizer"
    )
    assert (
        _migration._migrated_path("saealib.execution.driving.StepStatus")
        == "saealib.execution.step_status.StepStatus"
    )
    old = {
        "schema_version": 3,
        "optimizer": {
            "type": "saealib.execution.driving.Optimizer",
            "params": {},
        },
    }
    converted = _migration._converted_preset_document(old)
    assert converted["optimizer"]["type"] == "execution.optimizer.Optimizer"
    unprefixed = {
        "schema_version": 3,
        "optimizer": {"type": "execution.driving.Optimizer", "params": {}},
    }
    assert (
        _migration._converted_preset_document(unprefixed)["optimizer"]["type"]
        == "execution.driving.Optimizer"
    )


def test_literal_user_data_and_shared_values_are_not_rewritten() -> None:
    literal = {
        "type": "CrossoverBLXAlpha",
        "feedback_builder": "CrossoverSBX",
        "nested": {"label": "MutationUniform"},
    }
    shared = {
        "note": "CrossoverBLXAlpha",
        "settings": {"feedback_builder": "GA"},
        "component": {"type": "GA"},
    }
    document = {
        "schema_version": 3,
        "strategy": {
            "type": "strategy.Direct",
            "params": {
                "settings": {"type": "$literal", "value": literal},
            },
        },
        "shared": shared,
    }

    converted = _migration._converted_preset_document(document)

    assert converted["strategy"]["params"]["settings"] == {
        "type": "$literal",
        "value": literal,
    }
    assert converted["shared"] == shared


def test_old_preset_with_removed_argument_still_raises_its_normal_error() -> None:
    old = {
        "schema_version": 2,
        "strategy": {
            "type": "DirectStrategy",
            "params": {
                "algorithm": {
                    "type": "GA",
                    "params": {
                        **_old_ga_document()["params"],
                        "crossover": {
                            "type": "CrossoverBLXAlpha",
                            "params": {"prob": 1.5, "alpha": 0.4},
                        },
                    },
                },
            },
        },
    }

    with pytest.raises(ValidationError, match="prob must be a probability"):
        load_preset(old)


def test_unknown_old_component_name_still_raises_normal_error() -> None:
    old = {
        "schema_version": 2,
        "termination": {"type": "MissingOldComponent", "params": {}},
    }

    with pytest.raises(ValidationError, match="Unknown name: 'MissingOldComponent'"):
        load_preset(old)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_saved_fidelity_component_name_still_refuses_to_load(version: int) -> None:
    if version == 1:
        old = {
            "schema_version": 1,
            "strategy": {
                "type": "DirectStrategy",
                "params": {"n_offspring": 2},
            },
            "evaluation_planner": {
                "type": "FidelityEvaluation",
                "params": {"fidelity": 2},
            },
            "termination": {"type": "max_gen", "params": {"value": 1}},
        }
    else:
        old = {
            "schema_version": version,
            "strategy": {
                "type": "DirectStrategy",
                "params": {
                    "n_offspring": 2,
                    "evaluation_planner": {
                        "type": "FidelityEvaluation",
                        "params": {"fidelity": 2},
                    },
                },
            },
            "termination": {"type": "max_gen", "params": {"value": 1}},
        }

    with pytest.raises(ConfigurationError) as raised:
        load_preset(old)
    assert raised.value.code == "fidelity_planner_unavailable"


@pytest.mark.parametrize("version", [0, 5, "2", True])
def test_unsupported_preset_schema_version_is_refused(version: object) -> None:
    with pytest.raises(ValidationError, match="Unsupported preset schema_version"):
        load_preset({"schema_version": version})


_SAVED_PRESETS = Path(__file__).parent / "fixtures" / "saved_presets"


def _saved_current_type(name: str) -> set[str]:
    old = name if name.startswith("saealib.") else f"saealib.{name}"
    mapped = _migration._replacement_for(old) or old
    return {mapped, mapped.removeprefix("saealib.")}


def _assert_saved_values(
    saved: Any,
    actual: Any,
    path: str,
    *,
    skip: frozenset[str] = frozenset(),
) -> None:
    if path in skip or path.removeprefix("converted.") in skip:
        return
    if isinstance(saved, dict):
        assert isinstance(actual, dict), path
        if "type" in saved:
            assert actual["type"] in _saved_current_type(saved["type"]), path
        for key, value in saved.items():
            if key == "type":
                continue
            actual_key = key
            if key not in actual and key == "feedback_builder":
                actual_key = "feedback"
            assert actual_key in actual, f"{path}.{key}"
            _assert_saved_values(value, actual[actual_key], f"{path}.{key}", skip=skip)
        return
    if isinstance(saved, list):
        assert isinstance(actual, list) and len(actual) == len(saved), path
        for index, (saved_item, actual_item) in enumerate(zip(saved, actual)):
            _assert_saved_values(saved_item, actual_item, f"{path}[{index}]", skip=skip)
        return
    assert actual == saved, f"{path}: {actual!r} != {saved!r}"


def _assert_saved_preset_values(
    path: Path, loaded: dict[str, Any], *, skip: frozenset[str] = frozenset()
) -> None:
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    converted = _migration._converted_preset_document(saved)
    for key, value in saved.items():
        if key == "schema_version":
            continue
        if key in ("algorithm", "feedback_builder"):
            actual_key = "feedback" if key == "feedback_builder" else key
            _assert_saved_values(
                value,
                converted["strategy"]["params"][actual_key],
                f"converted.strategy.{actual_key}",
                skip=skip,
            )
            actual = to_spec(loaded["strategy"])["params"][actual_key]
            _assert_saved_values(value, actual, f"strategy.{actual_key}", skip=skip)
        else:
            assert key in converted, key
            _assert_saved_values(value, converted[key], f"converted.{key}", skip=skip)
            assert key in loaded, key
            _assert_saved_values(value, to_spec(loaded[key]), key, skip=skip)


@pytest.mark.parametrize(
    ("file_name", "class_name"),
    [
        ("lhs_initializer.yaml", "LHS"),
        ("random_initializer.yaml", "Random"),
        ("sobol_initializer.yaml", "Sobol"),
        ("genome_initializer.yaml", "Genome"),
    ],
)
def test_saved_initializer_preset_files_load_with_current_names(
    file_name: str, class_name: str
) -> None:
    loaded = load_preset(_SAVED_PRESETS / file_name)
    _assert_saved_preset_values(_SAVED_PRESETS / file_name, loaded)

    initializer = loaded["initializer"]
    assert type(initializer).__name__ == class_name
    assert initializer.n_init_archive == 4
    assert initializer.n_init_population == 3
    assert initializer.seed is None


def test_saved_transform_preset_file_converts_nested_step_names() -> None:
    path = _SAVED_PRESETS / "rbf_log_transform.yaml"
    loaded = load_preset(path)
    _assert_saved_preset_values(path, loaded)

    surrogate = loaded["strategy"].surrogate_manager.surrogate
    assert type(surrogate).__name__ == "RBF"
    assert to_spec(surrogate)["transform"] == {
        "x": [{"type": "transform.Log", "params": {"columns": None}}]
    }


def test_saved_sklearn_surrogate_preset_file_loads_with_current_names() -> None:
    path = _SAVED_PRESETS / "sklearn_gpr_surrogate.yaml"
    loaded = load_preset(path)
    _assert_saved_preset_values(path, loaded)

    strategy = loaded["strategy"]
    assert type(strategy).__name__ == "IndividualBased"
    assert type(strategy.surrogate_manager).__name__ == "Local"
    surrogate = strategy.surrogate_manager.surrogate
    assert type(surrogate).__name__ == "SklearnGPR"
    assert surrogate.kwargs == {"random_state": 0}
    assert type(strategy.feedback).__name__ == "Mixed"
    assert type(strategy.evaluation_planner).__name__ == "_StrategyRatioPlanner"


def test_saved_torch_surrogate_preset_file_loads_with_fill() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 1)
    path = _SAVED_PRESETS / "torch_surrogate.yaml"
    loaded = load_preset(
        path,
        fill={"strategy.surrogate_manager.surrogate.model": model},
    )
    _assert_saved_preset_values(
        path,
        loaded,
        skip=frozenset(
            {"strategy.params.surrogate_manager.params.surrogate.params.model"}
        ),
    )

    surrogate = loaded["strategy"].surrogate_manager.surrogate
    assert type(surrogate).__name__ == "Torch"
    assert surrogate.epochs == 3
    assert isinstance(surrogate.model, torch.nn.Module)


def _saved_preset_problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * 3,
        ub=[5.0] * 3,
    )


def _assert_saved_preset_runs_a_generation(checked_runtime, loaded) -> None:
    wrapped, recorder = recorded_problem(_saved_preset_problem())
    optimizer = Optimizer(
        wrapped,
        **{**loaded, "termination": max_fe(40)},
    )
    with checked_runtime(optimizer, seed=0, recorder=recorder) as runtime:
        state = runtime.run()
        result = runtime.result()
    assert state.gen > 0
    assert state.fe > 15
    assert result.f is not None
    assert np.all(np.isfinite(result.f))


def test_saved_ga_preset_with_typed_operators_loads_values_and_runs(
    checked_runtime, monkeypatch
) -> None:
    path = _SAVED_PRESETS / "ga_typed_operators.yaml"
    loaded = load_preset(path)
    _assert_saved_preset_values(path, loaded)

    algorithm = loaded["strategy"].algorithm
    assert type(algorithm).__name__ == "GA"
    assert type(algorithm.crossover).__name__ == "BLXAlpha"
    assert algorithm.crossover.prob == pytest.approx(0.7)
    assert algorithm.crossover.alpha == pytest.approx(0.4)
    assert type(algorithm.mutation).__name__ == "Uniform"
    assert algorithm.mutation.prob == pytest.approx(0.3)
    assert type(algorithm.integer_crossover).__name__ == "IntegerSBX"
    assert algorithm.integer_crossover.prob == pytest.approx(0.7)
    assert algorithm.integer_crossover.eta == pytest.approx(20.0)
    assert algorithm.integer_crossover.prob_var == pytest.approx(0.5)
    assert type(algorithm.integer_mutation).__name__ == "IntegerUniform"
    assert algorithm.integer_mutation.prob == pytest.approx(1.0)
    assert algorithm.integer_mutation.prob_var is None
    assert type(algorithm.categorical_crossover).__name__ == "Categorical"
    assert algorithm.categorical_crossover.prob == pytest.approx(0.7)
    assert type(algorithm.categorical_mutation).__name__ == "Categorical"
    assert algorithm.categorical_mutation.prob == pytest.approx(1.0)
    assert algorithm.categorical_mutation.prob_var is None

    with checked_public_entry(monkeypatch):
        result = minimize(_saved_preset_problem(), preset=path, seed=0)
    assert result.fe >= 8
    assert result.x is not None
    assert result.f is not None
    assert np.all(np.isfinite(result.f))
    _assert_saved_preset_runs_a_generation(checked_runtime, loaded)


def test_saved_ga_preset_with_tournament_polynomial_loads_values_and_runs(
    checked_runtime, monkeypatch
) -> None:
    path = _SAVED_PRESETS / "ga_tournament_polynomial.yaml"
    loaded = load_preset(path)
    _assert_saved_preset_values(path, loaded)

    algorithm = loaded["strategy"].algorithm
    assert type(algorithm.crossover).__name__ == "SBX"
    assert algorithm.crossover.prob == pytest.approx(0.9)
    assert algorithm.crossover.eta == pytest.approx(15.0)
    assert algorithm.crossover.prob_var == pytest.approx(0.5)
    assert type(algorithm.mutation).__name__ == "Polynomial"
    assert algorithm.mutation.prob == pytest.approx(0.5)
    assert algorithm.mutation.eta == pytest.approx(20.0)
    assert type(algorithm.parent_selection).__name__ == "Tournament"
    assert algorithm.parent_selection.tournament_size == 2
    assert type(algorithm.integer_crossover).__name__ == "IntegerSBX"
    assert algorithm.integer_crossover.eta == pytest.approx(20.0)
    assert type(algorithm.categorical_crossover).__name__ == "Categorical"
    assert algorithm.categorical_crossover.prob == pytest.approx(0.9)

    with checked_public_entry(monkeypatch):
        result = minimize(_saved_preset_problem(), preset=path, seed=0)
    assert result.fe >= 8
    assert result.x is not None
    assert result.f is not None
    assert np.all(np.isfinite(result.f))
    _assert_saved_preset_runs_a_generation(checked_runtime, loaded)


def test_saved_individual_preset_keeps_feedback_and_runs(
    checked_runtime, monkeypatch
) -> None:
    path = _SAVED_PRESETS / "ga_individual_mixed_feedback.yaml"
    loaded = load_preset(path)
    _assert_saved_preset_values(path, loaded)

    strategy = loaded["strategy"]
    assert type(strategy).__name__ == "IndividualBased"
    assert strategy.evaluation_ratio == pytest.approx(0.5)
    assert type(strategy.feedback).__name__ == "Mixed"
    assert type(strategy.algorithm.integer_crossover).__name__ == "IntegerSBX"

    with checked_public_entry(monkeypatch):
        result = minimize(_saved_preset_problem(), preset=path, seed=0)
    assert result.fe >= 8
    assert result.x is not None
    assert result.f is not None
    assert np.all(np.isfinite(result.f))
    _assert_saved_preset_runs_a_generation(checked_runtime, loaded)


@pytest.mark.parametrize(
    ("old_type", "new_type"),
    [
        (
            "saealib.initializers.initializer.GenomeInitializer",
            "saealib.initializer.Genome",
        ),
        (
            "saealib.initializers.initializer.LHSInitializer",
            "saealib.initializer.LHS",
        ),
        (
            "saealib.initializers.initializer.RandomInitializer",
            "saealib.initializer.Random",
        ),
        (
            "saealib.initializers.initializer.SobolInitializer",
            "saealib.initializer.Sobol",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnClassificationSurrogate",
            "saealib.surrogate.SklearnClassificationSurrogate",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnGPRSurrogate",
            "saealib.surrogate.SklearnGPR",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnLGBMSurrogate",
            "saealib.surrogate.SklearnLGBM",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnNNSurrogate",
            "saealib.surrogate.SklearnNN",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnRFCClassificationSurrogate",
            "saealib.surrogate.SklearnRFCClassification",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnRFRSurrogate",
            "saealib.surrogate.SklearnRFR",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnSVCClassificationSurrogate",
            "saealib.surrogate.SklearnSVCClassification",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnSVMSurrogate",
            "saealib.surrogate.SklearnSVM",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnSurrogate",
            "saealib.surrogate.SklearnSurrogate",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnXGBSurrogate",
            "saealib.surrogate.SklearnXGB",
        ),
        (
            "saealib.surrogate.torch_surrogate.TorchSurrogate",
            "saealib.surrogate.Torch",
        ),
    ],
)
def test_saved_dotted_adapter_paths_convert_to_current_types(
    old_type: str, new_type: str
) -> None:
    converted = _migration._converted_preset_document(
        {
            "schema_version": 2,
            "termination": {"type": old_type, "params": {}},
        }
    )

    assert converted["termination"]["type"] == new_type


def test_transform_conversion_rewrites_nested_component_specs() -> None:
    old = {
        "schema_version": 2,
        "strategy": {
            "type": "DirectStrategy",
            "params": {
                "surrogate": {
                    "type": "RBFSurrogate",
                    "params": {
                        "kernel": {"type": "GaussianKernel", "params": {}},
                    },
                    "transform": {
                        "x": [
                            {"type": "LogTransform", "params": {"columns": [0]}},
                            {"type": "BoundsScaling", "params": {}},
                        ]
                    },
                    "_registry_stage_metadata": {"type": "keep-me"},
                }
            },
        },
    }

    converted = _migration._converted_preset_document(old)

    surrogate = converted["strategy"]["params"]["surrogate"]
    assert surrogate["transform"] == {
        "x": [
            {"type": "transform.Log", "params": {"columns": [0]}},
            {"type": "transform.BoundsScaling", "params": {}},
        ]
    }
    assert surrogate["_registry_stage_metadata"] == {"type": "keep-me"}


def test_literal_payload_keeps_keys_and_strings_but_migrates_nested_specs() -> None:
    literal = {
        "type": "opaque",
        "feedback_builder": "CrossoverSBX",
        "meta": {"type": "CrossoverSBX", "params": {"prob": 0.5}},
        "steps": [{"type": "LogTransform"}],
    }
    document = {
        "schema_version": 3,
        "strategy": {
            "type": "strategy.Direct",
            "params": {
                "settings": {"type": "$literal", "value": literal},
            },
        },
    }

    converted = _migration._converted_preset_document(document)

    payload = converted["strategy"]["params"]["settings"]["value"]
    assert payload == {
        "type": "opaque",
        "feedback_builder": "CrossoverSBX",
        "meta": {"type": "CrossoverSBX", "params": {"prob": 0.5}},
        "steps": [{"type": "transform.Log"}],
    }
    assert payload is not literal
    assert literal["meta"]["type"] == "CrossoverSBX"


def test_escaped_mapping_in_earlier_preset_loads_nested_component() -> None:
    operation = {
        "type": "saealib.crossover.crossover.CrossoverSBX",
        "params": {"prob": 0.9, "eta": 15, "prob_var": 0.5},
    }
    strategy = {
        "type": "$literal",
        "value": {"type": "opaque", "op": operation},
    }

    loaded = load_preset({"schema_version": 3, "strategy": strategy})

    value = loaded["strategy"]
    assert value["type"] == "opaque"
    assert isinstance(value["op"], SBX)
    assert value["op"].prob == pytest.approx(0.9)
    assert value["op"].eta == 15
    assert value["op"].prob_var == pytest.approx(0.5)


def test_saved_experiment_key_conversion_is_owned_by_migration_module() -> None:
    source = _migration._converted_saved_document(
        {"history_channels": ["front", "summary"], "n_workers": 2}
    )

    assert source == {"record": ["front", "summary"], "n_workers": 2}


@pytest.mark.parametrize(
    "document",
    [
        {"history_channels": ["front"], "record": ["summary"]},
        {"record": ["summary"], "history_channels": ["front"]},
    ],
    ids=["earlier-first", "current-first"],
)
def test_saved_experiment_document_refuses_both_earlier_and_current_keys(
    document: dict[str, list[str]],
) -> None:
    with pytest.raises(ValidationError) as raised:
        _migration._converted_saved_document(document)
    message = str(raised.value)
    assert "history_channels" in message
    assert "record" in message


def test_saved_preset_round_trips_components_accepting_retired_keywords(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ChannelMean(MeanPrediction):
        def __init__(self, channel: int = 0) -> None:
            super().__init__()
            self.index = channel

    class FeedbackBuilderStrategy(Direct):
        def __init__(
            self,
            feedback_builder: int = 0,
            *,
            algorithm: Any = None,
            evaluation_planner: Any = None,
            feedback: Any = None,
        ) -> None:
            super().__init__(
                None,
                algorithm=algorithm,
                evaluation_planner=evaluation_planner,
                feedback=feedback,
            )
            self.received = feedback_builder

    monkeypatch.setitem(_registry._REGISTRY, "PresetChannelMean", ChannelMean)
    monkeypatch.setitem(
        _registry._REGISTRY, "PresetFeedbackBuilderStrategy", FeedbackBuilderStrategy
    )
    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    acquisition_path = save_preset(
        Optimizer(
            problem,
            strategy=GenerationBased(0, acquisition=ChannelMean(channel=7)),
        ),
        tmp_path / "acquisition.yaml",
    )
    loaded_acquisition = load_preset(acquisition_path)
    acquisition = loaded_acquisition["strategy"].acquisition
    assert type(acquisition) is ChannelMean
    assert acquisition.index == 7

    strategy_path = save_preset(
        Optimizer(problem, strategy=FeedbackBuilderStrategy(feedback_builder=3)),
        tmp_path / "strategy.yaml",
    )
    loaded_strategy = load_preset(strategy_path)
    strategy = loaded_strategy["strategy"]
    assert type(strategy) is FeedbackBuilderStrategy
    assert strategy.received == 3
