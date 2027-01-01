"""Bundled default component compositions."""

from __future__ import annotations

from typing import Any


def ga_rbf_ib() -> dict[str, Any]:
    """Return the bundled GA, RBF surrogate, and individual-based composition."""
    return {
        "algorithm": {
            "type": "algorithm.GA",
            "params": {
                "crossover": {
                    "type": "crossover.BLXAlpha",
                    "params": {"prob": 0.7, "alpha": 0.4},
                },
                "mutation": {
                    "type": "mutation.Uniform",
                    "params": {"prob_var": 0.3},
                },
                "parent_selection": {"type": "parent_selection.Sequential"},
                "survivor_selection": {"type": "survivor_selection.Truncation"},
            },
        },
        "surrogate_manager": {
            "type": "surrogate.manager.Local",
            "params": {
                "training_set": {
                    "type": "surrogate.training_set.KNNObjective",
                    "params": {"n_neighbors": 50},
                },
            },
        },
        "strategy": {
            "type": "strategy.IndividualBased",
            "params": {"evaluation_ratio": 0.1},
        },
        "evaluation_planner": {
            "type": "evaluation_planner.Ratio",
            "params": {"ratio": 0.1, "sanitize_nonfinite": True},
        },
        "feedback": {
            "type": "feedback.ComparatorWorstFallback",
            "params": {"inner": {"type": "feedback.Mixed"}},
        },
    }


def _default_composition() -> dict[str, Any]:
    """Return the bundled component composition for a problem."""
    return ga_rbf_ib()
