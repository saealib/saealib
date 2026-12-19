"""Bundled default compositions written as Python functions."""

from __future__ import annotations

from pathlib import Path

import saealib.defaults
from saealib.defaults import load_defaults
from saealib.defaults.builtin import bundled_defaults, ga_rbf_ib
from saealib.defaults.loader import select_preset_name


def test_bundled_composition_is_available_without_a_preset_file() -> None:
    package = Path(saealib.defaults.__file__).parent
    assert not (package / "presets.yaml").exists()

    composition = ga_rbf_ib()
    assert set(composition) == {
        "algorithm",
        "surrogate_manager",
        "strategy",
        "evaluation_planner",
        "feedback_builder",
    }
    assert composition["algorithm"]["type"] == "GA"
    assert composition["algorithm"]["params"]["crossover"]["params"] == {
        "prob": 0.7,
        "alpha": 0.4,
    }
    assert composition["strategy"] == {
        "type": "IndividualBasedStrategy",
        "params": {"evaluation_ratio": 0.1},
    }
    assert composition["surrogate_manager"]["params"]["training_set"]["params"] == {
        "n_neighbors": 50
    }
    assert composition["evaluation_planner"]["params"] == {
        "ratio": 0.1,
        "sanitize_nonfinite": True,
    }
    assert composition["feedback_builder"]["params"]["inner"]["type"] == (
        "MixedFeedback"
    )


def test_bundled_defaults_mapping_keeps_selection_rules() -> None:
    defaults = bundled_defaults()
    assert defaults["schema_version"] == 1
    assert defaults["fallback"] == "ga_rbf_ib"
    assert defaults["by_algorithm"] == {"GA": "ga_rbf_ib", "PSO": "ga_rbf_ib"}
    assert defaults["by_problem_shape"] == [
        {"when": {"n_obj": 1}, "preset": "ga_rbf_ib"}
    ]
    assert defaults["presets"]["ga_rbf_ib"] == ga_rbf_ib()


def test_load_defaults_and_selection_name_read_the_python_defaults() -> None:
    defaults = load_defaults()
    assert defaults is load_defaults()
    assert defaults == bundled_defaults()

    class _Problem:
        n_obj = 1

    assert select_preset_name(defaults, _Problem(), "GA") == "ga_rbf_ib"
    assert select_preset_name(defaults, _Problem(), "PSO") == "ga_rbf_ib"
    assert select_preset_name(defaults, _Problem(), None) == "ga_rbf_ib"
    assert select_preset_name(defaults, _Problem(), "Other") == "ga_rbf_ib"
