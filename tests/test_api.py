"""Unit tests for saealib.api: minimize/maximize preset support and _UnsetType."""

import copy
from typing import Any

import numpy as np
import pytest

import saealib.api as api
from saealib import (
    maximize,
    minimize,
)
from saealib.acquisition.winrate import WinRate
from saealib.algorithm.pso import PSO
from saealib.api import _UNSET, _UnsetType
from saealib.comparator import SingleObjective
from saealib.exceptions import ValidationError
from saealib.problem import Problem, ViolationAggregator
from saealib.repair import BoundReflect
from saealib.surrogate.manager import (
    Local,
    Pairwise,
)
from saealib.surrogate.rbf import RBF
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.surrogate.sklearn_surrogate import SklearnRFCClassification
from saealib.transform import BoundsScaling


class _ResolvedConfigurationError(Exception):
    pass


def _component_type(component: Any) -> str:
    from saealib.registry import _find_registered_name

    name = type(component).__name__
    aliases = {
        "_StrategyRatioPlanner": "evaluation_planner.Ratio",
        "_StrategyTopKPlanner": "evaluation_planner.TopK",
        "_MaxFe": "termination.max_fe",
        "_MaxGen": "termination.max_gen",
    }
    if name in aliases:
        return aliases[name]
    registered = _find_registered_name(type(component))
    if registered is not None:
        return registered
    if name.startswith("_") and name.endswith("Component"):
        return name[1:-9]
    return name


def _component_descriptor(component):
    if component is None:
        return None
    descriptor = {"type": _component_type(component)}
    for name in (
        "prob",
        "alpha",
        "prob_var",
        "w",
        "c1",
        "c2",
        "v_max",
        "randomize_ties",
        "n_neighbors",
        "direction",
        "evaluation_ratio",
        "gen_ctrl",
        "n_candidates",
        "n_select",
        "ratio",
        "sanitize_nonfinite",
    ):
        if hasattr(component, name):
            value = getattr(component, name)
            descriptor[name] = tuple(value) if isinstance(value, np.ndarray) else value
    if hasattr(component, "inner"):
        descriptor["inner"] = _component_descriptor(component.inner)
    if hasattr(component, "kernel"):
        descriptor["kernel"] = _component_descriptor(component.kernel)
    return descriptor


def _resolution_descriptor(optimizer):
    strategy = optimizer.strategy
    algorithm = _component_descriptor(strategy.algorithm)
    for name in (
        "crossover",
        "mutation",
        "parent_selection",
        "survivor_selection",
    ):
        algorithm[name] = _component_descriptor(getattr(strategy.algorithm, name, None))
    manager = _component_descriptor(strategy.surrogate_manager)
    if manager is not None:
        manager["training_set"] = _component_descriptor(
            strategy.surrogate_manager.training_set
        )
        manager["surrogate"] = _component_descriptor(
            strategy.surrogate_manager.surrogate
        )
    return {
        "algorithm": algorithm,
        "surrogate_manager": manager,
        "acquisition": _component_descriptor(strategy.acquisition),
        "strategy": _component_descriptor(strategy),
        "evaluation_planner": _component_descriptor(strategy.evaluation_planner),
        "feedback": _component_descriptor(strategy.feedback),
        "initializer": {
            "n_init_archive": optimizer.initializer.n_init_archive,
            "n_init_population": optimizer.initializer.n_init_population,
            "seed": optimizer.initializer.seed,
        },
        "termination": {"type": _component_type(optimizer.termination)},
    }


def _capture_optimizer(monkeypatch, runner, *args, **kwargs):
    captured: dict[str, Any] = {}
    original = api.Optimizer.create_runtime

    def create_runtime(self, *runtime_args, **runtime_kwargs):
        captured["constructed"] = self
        runtime = original(self, *runtime_args, **runtime_kwargs)
        captured["prepared"] = runtime.optimizer
        return runtime

    monkeypatch.setattr(api.Optimizer, "create_runtime", create_runtime)
    captured["result"] = runner(*args, **kwargs)
    return captured


def _prepared_optimizer(monkeypatch, runner, *args, **kwargs):
    captured: dict[str, Any] = {}
    original = api.Optimizer.create_runtime

    def create_runtime(self, *runtime_args, **runtime_kwargs):
        captured["constructed"] = self
        runtime = original(self, *runtime_args, **runtime_kwargs)
        captured["prepared"] = runtime.optimizer
        runtime.close()
        raise _ResolvedConfigurationError

    monkeypatch.setattr(api.Optimizer, "create_runtime", create_runtime)
    with pytest.raises(_ResolvedConfigurationError):
        runner(*args, **kwargs)
    return captured


def _constructed_optimizer(monkeypatch, runner, *args, **kwargs):
    captured: dict[str, Any] = {}

    def create_runtime(self, *runtime_args, **runtime_kwargs):
        captured["constructed"] = self
        raise _ResolvedConfigurationError

    monkeypatch.setattr(api.Optimizer, "create_runtime", create_runtime)
    with pytest.raises(_ResolvedConfigurationError):
        runner(*args, **kwargs)
    return captured["constructed"]


class TestUnsetType:
    def test_repr_is_unset(self):
        assert repr(_UNSET) == "UNSET"

    def test_instance_of_dedicated_type(self):
        assert isinstance(_UNSET, _UnsetType)


def test_problem_rejects_direction_argument_with_actionable_message():
    problem = Problem(
        func=lambda x: float(np.sum(x**2)),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0],
        ub=[1.0],
    )

    with pytest.raises(ValidationError, match="direction cannot be passed"):
        api._ensure_problem(problem, None, None, None, 1, ["maximize"], -1.0)


class TestResolvedConfiguration:
    @pytest.mark.parametrize(
        "case_id",
        [
            pytest.param("defaults", id="defaults"),
            pytest.param("ga_rbf_ib", id="ga_rbf_ib"),
            pytest.param("pso_surrogate_instance", id="pso_surrogate_instance"),
            pytest.param(
                "pso_instance_manager_instance", id="pso_instance_manager_instance"
            ),
            pytest.param("pairwise_manager", id="pairwise_manager"),
        ],
    )
    def test_api_resolution_snapshot(self, monkeypatch, case_id):
        ga = {
            "type": "algorithm.GA",
            "crossover": {"type": "crossover.BLXAlpha", "prob": 0.7, "alpha": 0.4},
            "mutation": {"type": "mutation.Uniform", "prob": 1.0, "prob_var": 0.3},
            "parent_selection": {"type": "parent_selection.Sequential"},
            "survivor_selection": {
                "type": "survivor_selection.Truncation",
                "randomize_ties": False,
            },
        }
        pso = {
            "type": "algorithm.PSO",
            "w": 0.7,
            "c1": 1.5,
            "c2": 1.5,
            "v_max": None,
            "crossover": None,
            "mutation": None,
            "parent_selection": None,
            "survivor_selection": None,
        }
        local_rbf = {
            "type": "surrogate.manager.Local",
            "training_set": {
                "type": "surrogate.training_set.KNNObjective",
                "n_neighbors": 50,
            },
            "surrogate": {
                "type": "surrogate.RBF",
                "alpha": 1e-8,
                "kernel": {"type": "surrogate.rbf_kernel.Gaussian"},
            },
        }
        pairwise = {
            "type": "Pairwise",
            "training_set": {"type": "PairwiseComparison"},
            "surrogate": {"type": "SklearnRFCClassification"},
        }
        common = {
            "initializer": {
                "n_init_archive": 10,
                "n_init_population": 6,
                "seed": None,
            },
            "termination": {"type": "termination.max_fe"},
        }
        cases: dict[str, tuple[Any, dict[str, Any], dict[str, Any]]] = {
            "defaults": (
                minimize,
                {},
                {
                    "algorithm": ga,
                    "surrogate_manager": local_rbf,
                    "acquisition": {
                        "type": "acquisition.MeanPrediction",
                        "direction": (-1.0,),
                    },
                    "strategy": {
                        "type": "strategy.IndividualBased",
                        "evaluation_ratio": 0.1,
                    },
                    "evaluation_planner": {
                        "type": "evaluation_planner.Ratio",
                        "ratio": 0.1,
                        "sanitize_nonfinite": True,
                    },
                    "feedback": {
                        "type": "feedback.ComparatorWorstFallback",
                        "inner": {"type": "feedback.Mixed"},
                    },
                    **common,
                },
            ),
            "ga_rbf_ib": (
                minimize,
                {"algorithm": "GA", "surrogate": "rbf", "strategy": "ib"},
                {
                    "algorithm": ga,
                    "surrogate_manager": local_rbf,
                    "acquisition": {
                        "type": "acquisition.MeanPrediction",
                        "direction": (-1.0,),
                    },
                    "strategy": {
                        "type": "strategy.IndividualBased",
                        "evaluation_ratio": 0.1,
                    },
                    "evaluation_planner": {
                        "type": "evaluation_planner.Ratio",
                        "ratio": 0.1,
                        "sanitize_nonfinite": True,
                    },
                    "feedback": {"type": "feedback.Mixed"},
                    **common,
                },
            ),
            "pso_surrogate_instance": (
                maximize,
                {
                    "algorithm": "PSO",
                    "surrogate": RBF(Gaussian()),
                    "strategy": "gb",
                },
                {
                    "algorithm": pso,
                    "surrogate_manager": local_rbf,
                    "acquisition": {
                        "type": "acquisition.MeanPrediction",
                        "direction": (1.0,),
                    },
                    "strategy": {"type": "strategy.GenerationBased", "gen_ctrl": 5},
                    "evaluation_planner": {"type": "evaluation_planner.EvaluateAll"},
                    "feedback": {"type": "feedback.TrueOnly"},
                    **common,
                },
            ),
            "pso_instance_manager_instance": (
                minimize,
                {
                    "algorithm": PSO(),
                    "surrogate": Local(RBF(Gaussian())),
                    "strategy": "ps",
                },
                {
                    "algorithm": pso,
                    "surrogate_manager": local_rbf,
                    "acquisition": {
                        "type": "acquisition.MeanPrediction",
                        "direction": (-1.0,),
                    },
                    "strategy": {
                        "type": "strategy.PreSelection",
                        "n_candidates": 6,
                        "n_select": 1,
                    },
                    "evaluation_planner": {
                        "type": "evaluation_planner.TopK",
                        "sanitize_nonfinite": True,
                    },
                    "feedback": {"type": "feedback.TrueOnly"},
                    **common,
                },
            ),
            "pairwise_manager": (
                minimize,
                {
                    "algorithm": "GA",
                    "surrogate": Pairwise(SklearnRFCClassification()),
                    "strategy": "ib",
                },
                {
                    "algorithm": ga,
                    "surrogate_manager": pairwise,
                    "acquisition": {
                        "type": "acquisition.WinRate",
                        "direction": (-1.0,),
                    },
                    "strategy": {
                        "type": "strategy.IndividualBased",
                        "evaluation_ratio": 0.1,
                    },
                    "evaluation_planner": {
                        "type": "evaluation_planner.Ratio",
                        "ratio": 0.1,
                        "sanitize_nonfinite": True,
                    },
                    "feedback": {"type": "feedback.Mixed"},
                    **common,
                },
            ),
        }

        runner, components, expected = cases[case_id]
        captured = _prepared_optimizer(
            monkeypatch,
            runner,
            lambda x: np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            pop_size=6,
            max_fe=30,
            seed=7,
            verbose=False,
            **components,
        )
        assert _resolution_descriptor(captured["prepared"]) == expected

    def test_api_and_optimizer_bundle_inject_problem_params(self, monkeypatch):
        import saealib._defaults._builtin as bundled
        import saealib.registry as registry
        from saealib.algorithm.base import Algorithm
        from saealib.registry import register
        from saealib.strategy.gb import GenerationBased

        builtin_names = ("algorithm.GA", "strategy.GenerationBased")
        saved_registry = {name: registry._REGISTRY.pop(name) for name in builtin_names}
        saved_builtins = {
            name: registry._BUILTIN_REGISTRY.pop(name) for name in builtin_names
        }
        try:

            @register("algorithm.GA")
            class _DimensionAwareAlgorithm(Algorithm):
                def __init__(self, dim: int) -> None:
                    self.dim = dim

                def ask(self, population, archive, *, n_offspring, comparator):
                    raise NotImplementedError

                def tell(self, population, offspring, feedback, *, comparator):
                    raise NotImplementedError
                    return population

            @register("strategy.GenerationBased")
            class _DimensionAwareStrategy(GenerationBased):
                def __init__(self, dim: int) -> None:
                    super().__init__(gen_ctrl=1)
                    self.dim = dim

            bundled_preset = {
                "algorithm": {"type": "algorithm.GA", "params": {}},
                "strategy": {
                    "type": "strategy.GenerationBased",
                    "params": {},
                },
            }
            monkeypatch.setattr(bundled, "_default_composition", lambda: bundled_preset)

            optimizer = _constructed_optimizer(
                monkeypatch,
                minimize,
                lambda x: np.sum(x),
                algorithm="GA",
                dim=3,
                lb=[-1, -1, -1],
                ub=[1, 1, 1],
                strategy="gb",
                verbose=False,
            )

            strategy = optimizer.strategy
            algorithm = strategy.algorithm
            assert isinstance(strategy, _DimensionAwareStrategy)
            assert isinstance(algorithm, _DimensionAwareAlgorithm)
            assert strategy.dim == 3
            assert algorithm.dim == 3
        finally:
            registry._REGISTRY.update(saved_registry)
            registry._BUILTIN_REGISTRY.update(saved_builtins)


class TestMinimizePreset:
    def test_completes_with_preset_dict(self):
        preset = {
            "strategy": {
                "type": "strategy.GenerationBased",
                "params": {"gen_ctrl": 2},
            },
        }
        result = minimize(
            lambda x: np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            algorithm="GA",
            surrogate="rbf",
            preset=preset,
            max_fe=30,
            pop_size=6,
            seed=0,
            verbose=False,
        )
        assert isinstance(result.x, np.ndarray)
        assert result.fe > 0

    def test_preset_strategy_is_actually_used(self, monkeypatch):
        preset = {
            "strategy": {
                "type": "strategy.GenerationBased",
                "params": {"gen_ctrl": 2},
            },
        }
        captured = _capture_optimizer(
            monkeypatch,
            minimize,
            lambda x: np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            algorithm="GA",
            surrogate="rbf",
            preset=preset,
            max_fe=30,
            pop_size=6,
            seed=0,
            verbose=False,
        )
        prepared = captured["prepared"]
        assert _component_type(prepared.strategy) == "strategy.GenerationBased"
        assert prepared.strategy.gen_ctrl == 2

    def test_preset_strategy_and_explicit_strategy_are_refused(self):
        preset = {
            "strategy": {
                "type": "strategy.PreSelection",
                "params": {"n_candidates": 6, "n_select": 2},
            },
        }
        with pytest.raises(ValidationError, match="preset provides 'strategy'"):
            minimize(
                lambda x: np.sum(x**2),
                dim=2,
                lb=[-1, -1],
                ub=[1, 1],
                algorithm="GA",
                surrogate="rbf",
                strategy="gb",
                preset=preset,
                max_fe=30,
                pop_size=6,
                seed=0,
                verbose=False,
            )


class TestMaximizePreset:
    def test_completes_with_preset_dict(self):
        preset = {
            "strategy": {
                "type": "strategy.GenerationBased",
                "params": {"gen_ctrl": 2},
            },
        }
        result = maximize(
            lambda x: -np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            algorithm="GA",
            surrogate="rbf",
            preset=preset,
            max_fe=30,
            pop_size=6,
            seed=0,
            verbose=False,
        )
        assert isinstance(result.x, np.ndarray)
        assert result.fe > 0


class TestMinimizeOptionalComponents:
    def test_forwarded_to_optimizer(self, monkeypatch):
        comparator = SingleObjective()
        repair = BoundReflect()
        aggregator = ViolationAggregator()
        captured = _prepared_optimizer(
            monkeypatch,
            minimize,
            lambda x: np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            algorithm="GA",
            max_fe=10,
            seed=0,
            verbose=False,
            comparator=comparator,
            repair=repair,
            violation_aggregator=aggregator,
        )
        assert captured["constructed"].comparator is comparator
        assert captured["constructed"].repair is repair
        assert captured["constructed"].violation_aggregator is aggregator

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("repair", BoundReflect()),
            ("violation_aggregator", ViolationAggregator()),
            ("comparator", SingleObjective()),
        ],
    )
    def test_preset_and_explicit_component_are_refused(self, key, value):
        from saealib.registry import to_spec

        preset = {key: to_spec(value)}
        with pytest.raises(ValidationError, match=f"preset provides '{key}'"):
            minimize(
                lambda x: np.sum(x**2),
                dim=2,
                lb=[-1, -1],
                ub=[1, 1],
                algorithm="GA",
                preset=preset,
                max_fe=10,
                seed=0,
                verbose=False,
                **{key: value},
            )


class TestPopSizeExceedsDefaultArchive:
    def test_minimize_accepts_pop_size_larger_than_default_archive(self):
        dim = 2
        result = minimize(
            lambda x: np.sum(x**2),
            dim=dim,
            lb=[-1] * dim,
            ub=[1] * dim,
            pop_size=5 * dim + 1,
            max_fe=30,
            seed=0,
            verbose=False,
        )
        assert isinstance(result.x, np.ndarray)
        assert result.fe > 0


class TestSurrogateResolution:
    def test_pairwise_subclass_instance_keeps_auto_acquisition(self, monkeypatch):
        class CustomPairwiseManager(Pairwise):
            pass

        surrogate = CustomPairwiseManager(SklearnRFCClassification())
        problem = api.Problem(
            func=lambda x: np.sum(x**2),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1, -1],
            ub=[1, 1],
        )
        _, direct_acquisition = api._resolve_surrogate(surrogate, problem, {})
        assert isinstance(direct_acquisition, WinRate)

        optimizer = _constructed_optimizer(
            monkeypatch,
            minimize,
            lambda x: np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            algorithm="GA",
            surrogate=surrogate,
            strategy="ib",
            max_fe=30,
            pop_size=6,
            seed=7,
            verbose=False,
        )

        assert optimizer.strategy.surrogate_manager is surrogate
        assert isinstance(optimizer.strategy.acquisition, WinRate)

    def test_pairwise_subclass_spec_uses_win_rate_acquisition(self):
        import saealib.registry as registry
        from saealib.registry import register

        missing = object()
        previous = registry._REGISTRY.get("CustomPairwiseManager", missing)
        try:

            @register()
            class CustomPairwiseManager(Pairwise):
                pass

            manager, acquisition = api._build_components_from_spec_static(
                {
                    "type": "CustomPairwiseManager",
                    "params": {
                        "surrogate": SklearnRFCClassification(),
                    },
                },
                2,
            )

            assert isinstance(manager, CustomPairwiseManager)
            assert isinstance(acquisition, WinRate)
        finally:
            if previous is missing:
                registry._REGISTRY.pop("CustomPairwiseManager", None)
            else:
                registry._REGISTRY["CustomPairwiseManager"] = previous

    def test_factory_registry_name_uses_mean_prediction_acquisition(self):
        import saealib.registry as registry
        from saealib.registry import register

        missing = object()
        previous = registry._REGISTRY.get("FactoryMadeManager", missing)
        try:

            @register("FactoryMadeManager")
            def factory_made_manager(**kw):
                return Local(**kw)

            spec = api._default_acquisition_spec("FactoryMadeManager")

            assert spec == {"type": "acquisition.MeanPrediction", "params": {}}
        finally:
            if previous is missing:
                registry._REGISTRY.pop("FactoryMadeManager", None)
            else:
                registry._REGISTRY["FactoryMadeManager"] = previous

    def test_api_path_preserves_user_surrogate_identity(self, monkeypatch):
        surrogate = RBF(Gaussian())
        captured = _prepared_optimizer(
            monkeypatch,
            minimize,
            lambda x: np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            algorithm="GA",
            surrogate=surrogate,
            strategy="ib",
            max_fe=30,
            pop_size=6,
            seed=7,
            verbose=False,
        )
        manager = captured["constructed"].strategy.surrogate_manager
        assert manager.surrogate is surrogate

    def test_same_spec_builds_do_not_share_surrogate_instances(self):
        from saealib._defaults._builtin import ga_rbf_ib

        default_spec = ga_rbf_ib()["surrogate_manager"]
        default_spec_snapshot = copy.deepcopy(default_spec)
        spec = copy.deepcopy(default_spec)
        spec.setdefault("params", {})["surrogate"] = RBF(Gaussian())

        manager1, _ = api._build_components_from_spec_static(spec, 2)
        manager2, _ = api._build_components_from_spec_static(spec, 2)

        assert isinstance(manager1, Local)
        assert isinstance(manager2, Local)
        assert manager1.surrogate is not manager2.surrogate
        assert default_spec == default_spec_snapshot


@pytest.mark.parametrize("name", ["minimize", "maximize"])
def test_transform_is_what_with_transform_is_given(name: str) -> None:
    entry = {"minimize": minimize, "maximize": maximize}[name]
    size = np.array([1.0, 1000.0])

    def points(transform: Any) -> np.ndarray:
        result = entry(
            lambda x: float(np.sum((np.asarray(x) / size - 0.3) ** 2)),
            dim=2,
            lb=[0.0, 0.0],
            ub=list(size),
            max_fe=40,
            pop_size=8,
            seed=0,
            transform=transform,
            verbose=False,
        )
        return np.array(result.ctx.archive.x)

    default = points(None)
    np.testing.assert_array_equal(default, points({"x": BoundsScaling()}))
    assert not np.array_equal(default, points({"x": None}))
    with pytest.raises(ValidationError, match="the keys 'x' and 'f'"):
        points({"y": None})


@pytest.mark.parametrize("bad", [0, -1, 1.5, float("nan"), float("inf"), True, "4"])
def test_minimize_refuses_an_invalid_pop_size(bad) -> None:
    with pytest.raises(ValidationError) as raised:
        minimize(
            lambda x: float(np.sum(np.asarray(x) ** 2)),
            dim=2,
            lb=[-1.0, -1.0],
            ub=[1.0, 1.0],
            max_fe=10,
            pop_size=bad,
            seed=0,
            verbose=False,
        )
    message = str(raised.value)
    assert "pop_size" in message and repr(bad) in message and ">= 1" in message
