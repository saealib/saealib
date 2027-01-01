"""Saved presets from earlier schema versions and component names."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from saealib import TerminationCondition, load_preset
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.registry import to_spec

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


def test_old_registered_names_cover_the_current_builtin_registry() -> None:
    pairs = _old_registered_names()
    assert len(pairs) == 62
    assert set(pairs.values()) == set(_registry._BUILTIN_REGISTRY)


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
        "optimizer": {"type": "execution.driving.Optimizer", "params": {}},
    }
    converted = _migration._converted_preset_document(old)
    assert converted["optimizer"]["type"] == "execution.optimizer.Optimizer"


def test_literal_user_data_and_shared_values_are_not_rewritten() -> None:
    literal = {
        "type": "CrossoverBLXAlpha",
        "feedback_builder": "CrossoverSBX",
        "nested": {"label": "MutationUniform"},
    }
    shared = {
        "note": "CrossoverBLXAlpha",
        "settings": {"feedback_builder": "GA"},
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

    initializer = loaded["initializer"]
    assert type(initializer).__name__ == class_name
    assert initializer.n_init_archive == 4
    assert initializer.n_init_population == 3
    assert initializer.seed is None


def test_saved_transform_preset_file_converts_nested_step_names() -> None:
    loaded = load_preset(_SAVED_PRESETS / "rbf_log_transform.yaml")

    surrogate = loaded["strategy"].surrogate_manager.surrogate
    assert type(surrogate).__name__ == "RBF"
    assert to_spec(surrogate)["transform"] == {
        "x": [{"type": "transform.Log", "params": {"columns": None}}]
    }


def test_saved_sklearn_surrogate_preset_file_loads_with_current_names() -> None:
    loaded = load_preset(_SAVED_PRESETS / "sklearn_gpr_surrogate.yaml")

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
    loaded = load_preset(
        _SAVED_PRESETS / "torch_surrogate.yaml",
        fill={"strategy.surrogate_manager.surrogate.model": model},
    )

    surrogate = loaded["strategy"].surrogate_manager.surrogate
    assert type(surrogate).__name__ == "Torch"
    assert surrogate.epochs == 3
    assert isinstance(surrogate.model, torch.nn.Module)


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


def test_literal_payload_with_nested_component_spec_is_not_rewritten() -> None:
    literal = {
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
    assert payload == literal
    assert payload is not literal
    assert literal["meta"]["type"] == "CrossoverSBX"


def test_saved_experiment_key_conversion_is_owned_by_migration_module() -> None:
    source = _migration._converted_saved_document(
        {"history_channels": ["front", "summary"], "n_workers": 2}
    )
    both = _migration._converted_saved_document(
        {"history_channels": ["front"], "record": ["summary"]}
    )

    assert source == {"record": ["front", "summary"], "n_workers": 2}
    assert both == {"record": ["summary"]}
