"""Integration tests: built-in components self-register and Registry.build
reproduces objects equivalent to the hardcoded resolvers in saealib.api."""

from typing import Any

import numpy as np
import pytest

from saealib.algorithm.ga import GA
from saealib.algorithm.pso import PSO
from saealib.crossover.crossover import BLXAlpha
from saealib.mutation.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.registry import build, get
from saealib.strategy.gb import GenerationBased
from saealib.strategy.ib import IndividualBased
from saealib.strategy.ps import PreSelection
from saealib.surrogate.manager import Local
from saealib.surrogate.rbf import RBF
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.surrogate.training_set import KNNObjective
from saealib.survivor_selection import Truncation


class TestBuiltinComponentsRegistered:
    @pytest.mark.parametrize(
        ("name", "cls"),
        [
            ("GA", GA),
            ("PSO", PSO),
            ("RBF", RBF),
            ("Local", Local),
            ("KNNObjective", KNNObjective),
            ("IndividualBased", IndividualBased),
            ("GenerationBased", GenerationBased),
            ("PreSelection", PreSelection),
            ("BLXAlpha", BLXAlpha),
            ("Uniform", Uniform),
            ("Sequential", Sequential),
            ("Truncation", Truncation),
        ],
    )
    def test_registered_under_class_name(self, name, cls):
        assert get(name) is cls


class TestBuildMatchesApiResolvers:
    """Each spec below mirrors a hardcoded resolver in saealib/api.py."""

    def test_ga_default_spec_matches_resolve_algorithm(self):
        spec = {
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
        }
        ga = build(spec)

        assert isinstance(ga, GA)
        assert isinstance(ga.crossover, BLXAlpha)
        assert ga.crossover.prob == 0.7
        assert ga.crossover.alpha == 0.4
        assert isinstance(ga.mutation, Uniform)
        assert ga.mutation.prob_var == 0.3
        assert isinstance(ga.parent_selection, Sequential)
        assert isinstance(ga.survivor_selection, Truncation)

    def test_rbf_surrogate_manager_spec_matches_resolve_surrogate(self):
        spec = {
            "type": "Local",
            "params": {
                "surrogate": {
                    "type": "RBF",
                    "params": {"kernel": Gaussian()},
                },
                "acquisition": {
                    "type": "MeanPrediction",
                    "params": {},
                },
                "training_set": {
                    "type": "KNNObjective",
                    "params": {"n_neighbors": 50},
                },
            },
        }
        manager_spec = {
            **spec,
            "params": {
                key: value
                for key, value in spec["params"].items()
                if key != "acquisition"
            },
        }
        manager = build(manager_spec)

        assert isinstance(manager, Local)
        assert isinstance(manager.surrogate, RBF)
        assert isinstance(manager.training_set, KNNObjective)
        assert manager.training_set.n_neighbors == 50

    @pytest.mark.parametrize(
        ("spec", "cls", "attrs"),
        [
            (
                {
                    "type": "IndividualBased",
                    "params": {"evaluation_ratio": 0.1},
                },
                IndividualBased,
                {"evaluation_ratio": 0.1},
            ),
            (
                {"type": "GenerationBased", "params": {"gen_ctrl": 5}},
                GenerationBased,
                {"gen_ctrl": 5},
            ),
            (
                {
                    "type": "PreSelection",
                    "params": {"n_candidates": 40, "n_select": 4},
                },
                PreSelection,
                {"n_candidates": 40, "n_select": 4},
            ),
        ],
    )
    def test_strategy_spec_matches_resolve_strategy(self, spec, cls, attrs):
        strategy = build(spec)
        assert isinstance(strategy, cls)
        for attr, expected in attrs.items():
            assert getattr(strategy, attr) == expected


def _normalize(value: Any) -> Any:
    """Normalize tuples/arrays to lists and sklearn objects to param dicts."""
    if isinstance(value, tuple | list | np.ndarray):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if hasattr(value, "get_params"):
        return {k: _normalize(v) for k, v in value.get_params().items()}
    return value


class TestSklearnSurrogateRoundTrip:
    def test_gpr_round_trip_preserves_estimator_params(self):
        pytest.importorskip("sklearn")
        from sklearn.gaussian_process.kernels import Matern

        from saealib.registry import to_spec
        from saealib.surrogate.sklearn_surrogate import SklearnGPR

        original = SklearnGPR(kernel=Matern(nu=2.5), normalize_y=True)
        rebuilt = build(to_spec(original))

        assert isinstance(rebuilt, SklearnGPR)
        original_estimator = original.estimator
        rebuilt_estimator = rebuilt.estimator
        original_params = original_estimator.get_params()
        rebuilt_params = rebuilt_estimator.get_params()
        assert set(rebuilt_params) == set(original_params)
        assert all(
            _normalize(rebuilt_params[key]) == _normalize(original_params[key])
            for key in original_params
        )
        assert isinstance(rebuilt_estimator.kernel, Matern)
        assert rebuilt_estimator.kernel.nu == 2.5
        assert rebuilt_estimator.normalize_y is True


class TestNSGA3ComparatorRoundTrip:
    def test_nsga3_round_trip_keeps_seed_and_dominator(self):
        from saealib.comparator import NSGA3
        from saealib.comparator.dominator import Pareto
        from saealib.registry import to_spec

        reference_points = np.eye(3)
        original = NSGA3(reference_points, seed=3)
        rebuilt = build(to_spec(original))

        assert isinstance(rebuilt, NSGA3)
        np.testing.assert_array_equal(rebuilt.reference_points, reference_points)
        assert rebuilt.seed == 3
        assert isinstance(rebuilt.dominator, Pareto)
        assert rebuilt.constraint_rule.eps_cv == original.constraint_rule.eps_cv
        assert rebuilt.eps_obj == original.eps_obj
