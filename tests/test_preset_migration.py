"""Saved presets from earlier schema versions and component names."""

from __future__ import annotations

import importlib

import pytest

from saealib import TerminationCondition, load_preset
from saealib.exceptions import ConfigurationError, ValidationError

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
