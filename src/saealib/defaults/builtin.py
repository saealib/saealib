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
        },
        "surrogate_manager": {
            "type": "LocalSurrogateManager",
            "params": {
                "training_set": {
                    "type": "KNNObjectiveSet",
                    "params": {"n_neighbors": 50},
                },
            },
        },
        "strategy": {
            "type": "IndividualBasedStrategy",
            "params": {"evaluation_ratio": 0.1},
        },
        "evaluation_planner": {
            "type": "RatioEvaluation",
            "params": {"ratio": 0.1, "sanitize_nonfinite": True},
        },
        "feedback_builder": {
            "type": "ComparatorWorstFallback",
            "params": {"inner": {"type": "MixedFeedback"}},
        },
    }


def _default_composition() -> dict[str, Any]:
    """Return the bundled component composition for a problem."""
    return ga_rbf_ib()


def bundled_defaults() -> dict[str, Any]:
    """Return the bundled defaults mapping with preset selection rules."""
    return {
        "schema_version": 1,
        "presets": {"ga_rbf_ib": ga_rbf_ib()},
        "by_algorithm": {"GA": "ga_rbf_ib", "PSO": "ga_rbf_ib"},
        "by_problem_shape": [{"when": {"n_obj": 1}, "preset": "ga_rbf_ib"}],
        "fallback": "ga_rbf_ib",
    }
