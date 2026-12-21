"""Bundled default compositions written as Python functions."""

from __future__ import annotations

from pathlib import Path

import saealib._defaults
from saealib._defaults.builtin import ga_rbf_ib


def test_bundled_composition_is_available_without_a_preset_file() -> None:
    package = Path(saealib._defaults.__file__).parent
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
