"""Bundled default component compositions."""

from __future__ import annotations

from typing import Any


def ga_rbf_ib() -> dict[str, Any]:
    """Return the bundled GA, RBF surrogate, and individual-based composition."""
    return {
        "algorithm": {
            "type": "GA",
            "params": {
                "crossover": {
                    "type": "BLXAlpha",
                    "params": {"prob": 0.7, "alpha": 0.4},
                },
                "mutation": {
                    "type": "Uniform",
                    "params": {"prob_var": 0.3},
                },
                "parent_selection": {"type": "Sequential"},
                "survivor_selection": {"type": "Truncation"},
            },
        },
        "surrogate_manager": {
            "type": "Local",
            "params": {
                "training_set": {
                    "type": "KNNObjective",
                    "params": {"n_neighbors": 50},
                },
            },
        },
        "strategy": {
            "type": "IndividualBased",
            "params": {"evaluation_ratio": 0.1},
        },
        "evaluation_planner": {
            "type": "Ratio",
            "params": {"ratio": 0.1, "sanitize_nonfinite": True},
        },
        "feedback_builder": {
            "type": "ComparatorWorstFallback",
            "params": {"inner": {"type": "Mixed"}},
        },
    }


def _default_composition() -> dict[str, Any]:
    """Return the bundled component composition for a problem."""
    return ga_rbf_ib()
