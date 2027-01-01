"""Preset file round trips, fills, and problem-file component loading."""

from __future__ import annotations

import copy
import textwrap
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from _support.branch_templates import Caller
from _support.strategy_nodes import ScriptedStrategy

from saealib import (
    GA,
    BoundReflect,
    CrossoverBLXAlpha,
    CrossoverSBX,
    DirectStrategy,
    GenerationBasedStrategy,
    GradientRepair,
    IndividualBasedStrategy,
    InequalityConstraint,
    Islands,
    LHSInitializer,
    LocalSurrogateManager,
    LOOAccuracyEvaluator,
    MutationUniform,
    PreSelectionStrategy,
    Problem,
    RandomInitializer,
    RBFSurrogate,
    SequentialSelection,
    SetParameter,
    SingleObjectiveComparator,
    Termination,
    TruncationSelection,
    ViolationAggregator,
    load_preset,
    max_fe,
    maximize,
    minimize,
    save_preset,
)
from saealib.acquisition import (
    MeanPrediction,
    NoveltyAcquisition,
    ProbabilityOfFeasibility,
)
from saealib.acquisition.ehvi import EHVIAcquisition
from saealib.algorithm.pymoo_algorithm import PymooAlgorithm
from saealib.component import Component
from saealib.crossover import CrossoverCategorical, CrossoverIntegerSBX
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution import driving
from saealib.execution.driving import StepStatus
from saealib.registry import build, register, to_spec
from saealib.strategy import OptimizationStrategy
from saealib.surrogate import PerObjectiveSurrogate
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import KNNObjectiveSet
from saealib.termination import max_gen


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _assert_same_shared_value(actual, expected) -> None:
    assert type(actual) is type(expected)
    if type(expected) is np.ndarray:
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert np.array_equal(actual, expected, equal_nan=True)
    elif type(expected) is tuple:
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_same_shared_value(left, right)
    elif type(expected) is float and expected != expected:
        assert actual != actual
    else:
        assert actual == expected


def _assert_same_shared_values(actual, expected) -> None:
    assert set(actual) == set(expected)
    for name in expected:
        _assert_same_shared_value(actual[name], expected[name])


def _ga() -> GA:
    return GA(
        CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
    )


@register("PresetSharedCountingStrategy")
class _SharedCountingStrategy(ScriptedStrategy):
    reads = (
        "shared.v",
        "progress.step",
        "progress.fe",
        "progress.gen",
        "progress.decision_count",
    )
    writes = ("shared.v",)

    def __init__(self, n: int = 1) -> None:
        super().__init__(n=n)

    def _propose(self, population, limit):
        self.shared["v"] = self.shared["v"] + 1
        return super()._propose(population, limit)


@register("PresetSharedSubclassOptimizer")
class _SharedSubclassOptimizer(driving.Optimizer):
    def __init__(self, label: str = "x", *, shared=None) -> None:
        super().__init__(
            strategy=DirectStrategy(algorithm=_ga()),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared=shared,
        )
        self.label = label


@register("PresetTwiceSharedOptimizer")
class _TwiceSharedOptimizer(driving.Optimizer):
    def __init__(self, shared=None) -> None:
        super().__init__(shared={k: v * 2 for k, v in (shared or {}).items()})


@register("PresetDefaultSharedOptimizer")
class _DefaultSharedOptimizer(driving.Optimizer):
    def __init__(self, shared=None) -> None:
        super().__init__(shared=shared or {"v": 1})


@register("PresetMergeSharedOptimizer")
class _MergeSharedOptimizer(driving.Optimizer):
    def __init__(self, shared=None) -> None:
        super().__init__(shared={"n": 0, **(shared or {})})


@register("PresetFixedSharedOptimizer")
class _FixedSharedOptimizer(driving.Optimizer):
    def __init__(self, shared=None) -> None:
        super().__init__(shared={"k": 1})


@register("PresetNoArgSharedOptimizer")
class _NoArgSharedOptimizer(driving.Optimizer):
    def __init__(self, start=3) -> None:
        super().__init__(shared={"v": start})


@register("PresetOtherSharedOptimizer")
class _OtherSharedOptimizer(driving.Optimizer):
    def __init__(self, shared=True) -> None:
        super().__init__()


@register("PresetScalarSharedOptimizer")
class _ScalarSharedOptimizer(driving.Optimizer):
    def __init__(self, shared=2) -> None:
        super().__init__(shared={"v": shared})


@register("PresetKwargsSharedOptimizer")
class _KwargsSharedOptimizer(driving.Optimizer):
    def __init__(self, **opts) -> None:
        super().__init__()


@register("PresetOtherDictSharedOptimizer")
class _OtherDictSharedOptimizer(driving.Optimizer):
    def __init__(self, shared=None) -> None:
        super().__init__()
        self.value = shared


_SHARED_DEFAULT_MARKER = object()


@register("PresetArrayConvertingSharedOptimizer")
class _ArrayConvertingSharedOptimizer(driving.Optimizer):
    def __init__(self, shared=None) -> None:
        super().__init__(
            strategy=DirectStrategy(algorithm=_ga()),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared={name: np.asarray(value) for name, value in (shared or {}).items()},
        )


@register("PresetMarkerDefaultSharedOptimizer")
class _MarkerDefaultSharedOptimizer(driving.Optimizer):
    def __init__(self, *, shared=_SHARED_DEFAULT_MARKER) -> None:
        super().__init__(
            strategy=DirectStrategy(algorithm=_ga()),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared={"v": 1.0} if shared is _SHARED_DEFAULT_MARKER else shared,
        )


@register("PresetPoppedSharedOptimizer")
class _PoppedSharedOptimizer(driving.Optimizer):
    def __init__(self, **kwargs) -> None:
        shared = kwargs.pop("shared", None)
        self.kwargs = kwargs
        super().__init__(
            strategy=DirectStrategy(algorithm=_ga()),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared=shared,
            **kwargs,
        )


@register("PresetInheritedSharedOptimizer")
class _InheritedSharedOptimizer(driving.Optimizer):
    builds = 0

    def __new__(cls, *args, **kwargs):
        cls.builds += 1
        return super().__new__(cls)


@register("PresetCountingComponentStrategy")
class _CountingComponentStrategy(DirectStrategy):
    builds = 0

    def __init__(self, label: str = "counted") -> None:
        type(self).builds += 1
        super().__init__()
        self.label = label
        self._touched: list[str] = []


@register("PresetCountingSubclassOptimizer")
class _CountingSubclassOptimizer(driving.Optimizer):
    builds = 0

    def __init__(self, strategy=None, shared=None) -> None:
        type(self).builds += 1
        if strategy is not None:
            strategy._touched.append("built")
        super().__init__(
            strategy=strategy,
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared=shared,
        )


@register("PresetCountingNoSharedOptimizer")
class _CountingNoSharedOptimizer(driving.Optimizer):
    builds = 0

    def __init__(self, label: str = "none") -> None:
        type(self).builds += 1
        super().__init__(
            strategy=DirectStrategy(algorithm=_ga()),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
        )
        self.label = label


@register("PresetCountingRunOptimizer")
class _CountingRunOptimizer(driving.Optimizer):
    builds = 0

    def __init__(self, strategy=None, shared=None) -> None:
        type(self).builds += 1
        super().__init__(
            _problem(),
            strategy=strategy,
            initializer=RandomInitializer(2, 2),
            termination=max_gen(2),
            shared=shared,
        )


@register("PresetDoubledBranchOptimizer")
class _DoubledBranchOptimizer(driving.Optimizer):
    def __init__(self, shared=None) -> None:
        super().__init__(
            strategy=DirectStrategy(algorithm=_ga()),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared={name: value * 2 for name, value in (shared or {}).items()},
        )


@register("PresetStartBranchOptimizer")
class _StartBranchOptimizer(driving.Optimizer):
    def __init__(self, start: int = 3) -> None:
        super().__init__(
            strategy=DirectStrategy(algorithm=_ga()),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared={"v": start},
        )


@register("PresetReconstructionChangingSharedOptimizer")
class _ReconstructionChangingSharedOptimizer(driving.Optimizer):
    def __init__(self, mode: str = "keep", shared: Any = None) -> None:
        self.mode = mode
        if isinstance(shared, dict):
            if mode == "negate-zero":
                shared = {
                    name: -value if type(value) is float and value == 0.0 else value
                    for name, value in shared.items()
                }
            elif mode == "cast-float":
                shared = {
                    name: float(value) if type(value) is int else value
                    for name, value in shared.items()
                }
            elif mode == "widen-array":
                shared = {
                    name: np.asarray(value, dtype=np.float64)
                    if type(value) is np.ndarray
                    else value
                    for name, value in shared.items()
                }
            elif mode == "reshape-array":
                shared = {
                    name: value.reshape(1, -1) if type(value) is np.ndarray else value
                    for name, value in shared.items()
                }
        super().__init__(
            strategy=DirectStrategy(algorithm=_ga()),
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared=shared,
        )


@register("PresetPendingExtraSharedOptimizer")
class _PendingExtraSharedOptimizer(driving.Optimizer):
    def __init__(self, extra) -> None:
        self.extra = extra
        super().__init__(shared={"v": int(extra.strategy is None)})


@register("PresetSetExtraSharedOptimizer")
class _SetExtraSharedOptimizer(driving.Optimizer):
    def __init__(self, extra) -> None:
        self.extra = extra
        super().__init__(shared={"v": sum(extra)})


@register("PresetWrappedSetExtraSharedOptimizer")
class _WrappedSetExtraSharedOptimizer(driving.Optimizer):
    def __init__(self, extra) -> None:
        self.extra = extra
        super().__init__(shared={"v": sum(extra["data"])})


@register("PresetTypedLocalSharedOptimizer")
class _TypedLocalSharedOptimizer(driving.Optimizer):
    def __init__(self, strategy, type: str = "builtins.dict") -> None:
        self.type = type
        super().__init__(
            strategy=strategy, shared={"v": int(isinstance(strategy, dict))}
        )


@register("PresetUntypedLocalSharedOptimizer")
class _UntypedLocalSharedOptimizer(driving.Optimizer):
    def __init__(self, strategy) -> None:
        super().__init__(
            strategy=strategy, shared={"v": int(isinstance(strategy, dict))}
        )


@register("PresetDoublingUnknownSharedOptimizer")
class _DoublingUnknownSharedOptimizer(driving.Optimizer):
    def __init__(self, strategy=None, shared=None) -> None:
        super().__init__(
            strategy=strategy,
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared={name: value * 2 for name, value in (shared or {}).items()},
        )


@register("PresetStartExtraComponentOptimizer")
class _StartExtraComponentOptimizer(driving.Optimizer):
    def __init__(
        self,
        strategy=None,
        initializer=None,
        termination=None,
        start: int = 3,
        extra=None,
    ) -> None:
        self.start = start
        self.extra = extra
        super().__init__(
            strategy=strategy,
            initializer=initializer,
            termination=termination,
            shared={"v": start},
        )


@register("PresetQuietSharedOptimizer")
class _QuietSharedOptimizer(driving.Optimizer):
    def __init__(self, type: str = "builtins.dict", start: int = 1) -> None:
        self.type = type
        self.start = start
        super().__init__(shared={"v": start})


@register("PresetTypeNamedParameterSharedOptimizer")
class _TypeNamedParameterSharedOptimizer(driving.Optimizer):
    def __init__(self, type: str = "builtins.dict", *, shared: Any = None) -> None:
        self.type = type
        super().__init__(shared=shared)


@register("PresetCallableNamedParameterSharedOptimizer")
class _CallableNamedParameterSharedOptimizer(driving.Optimizer):
    def __init__(self, callable: str = "builtins.len", *, shared: Any = None) -> None:
        self.callable = callable
        super().__init__(shared=shared)


@register("PresetNonePassingSharedOptimizer")
class _NonePassingSharedOptimizer(driving.Optimizer):
    def __init__(self, **options: Any) -> None:
        self.options = dict(options, shared=42)
        super().__init__()


@register("PresetAttributeReadingSharedOptimizer")
class _AttributeReadingSharedOptimizer(driving.Optimizer):
    def __init__(self, strategy: Any = None, shared: Any = None) -> None:
        self.strategy_label = strategy.label
        super().__init__(
            strategy=strategy,
            initializer=RandomInitializer(2, 2),
            termination=max_gen(1),
            shared=shared,
        )


@register("PresetTwoPartHolderStrategy")
class _TwoPartHolderStrategy(OptimizationStrategy):
    def __init__(
        self,
        extra: Any = None,
        template: driving.Optimizer | None = None,
        ratio: float = 0.5,
    ) -> None:
        self.extra = extra
        self.template = template
        self.ratio = ratio

    def propose(self, population, archive, *, limit, comparator=None):
        raise NotImplementedError

    def apply_results(self, results, population, archive, *, comparator=None):
        raise NotImplementedError
        return population


@pytest.mark.parametrize(
    "strategy_factory",
    (
        pytest.param(
            lambda: IndividualBasedStrategy(0.2, algorithm=_ga()),
            id="individual_based",
        ),
        pytest.param(
            lambda: GenerationBasedStrategy(3, algorithm=_ga()),
            id="generation_based",
        ),
        pytest.param(
            lambda: DirectStrategy(algorithm=_ga()),
            id="direct",
        ),
        pytest.param(
            lambda: PreSelectionStrategy(6, 2, algorithm=_ga()),
            id="pre_selection",
        ),
    ),
)
def test_saved_preset_round_trips_each_strategy_composition(
    tmp_path: Path, strategy_factory
) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(problem, strategy=strategy_factory())

    path = save_preset(optimizer, tmp_path / "composition.yaml")
    reloaded = driving.Optimizer(problem, **load_preset(path))

    assert to_spec(reloaded) == to_spec(optimizer)


def test_saved_preset_round_trips_numpy_scalars_in_containers(tmp_path: Path) -> None:
    problem = _problem()
    settings = {
        "rate": np.float32(0.25),
        "count": np.int64(3),
        "flag": np.bool_(True),
        "name": np.str_("plain"),
        "items": [np.float64(1.5), (np.int32(2),)],
        "mapping": {"value": np.float32(0.5)},
        "array": np.array([np.int64(4)], dtype=object),
    }
    optimizer = driving.Optimizer(problem, strategy=_SettingsStrategy(settings))

    path = save_preset(optimizer, tmp_path / "numpy_scalars.yaml")
    text = path.read_text("utf-8")
    reloaded = driving.Optimizer(problem, **load_preset(path))

    assert "!!python" not in text
    assert reloaded.strategy.settings == {
        "rate": 0.25,
        "count": 3,
        "flag": True,
        "name": "plain",
        "items": [1.5, [2]],
        "mapping": {"value": 0.5},
        "array": [4],
    }
    assert type(reloaded.strategy.settings["rate"]) is float
    assert type(reloaded.strategy.settings["count"]) is int
    assert type(reloaded.strategy.settings["flag"]) is bool
    assert type(reloaded.strategy.settings["name"]) is str
    assert to_spec(reloaded) == to_spec(optimizer)


def test_saved_preset_refuses_numpy_scalar_without_plain_python_value(
    tmp_path: Path,
) -> None:
    optimizer = driving.Optimizer(
        _problem(),
        strategy=_SettingsStrategy({"value": np.complex128(1 + 2j)}),
    )
    destination = tmp_path / "refused.yaml"

    with pytest.raises(ValidationError, match=r"value\['settings'\]\['value'\]"):
        save_preset(optimizer, destination)

    assert not destination.exists()


def test_saved_preset_writes_live_value_when_same_named_attribute_exists(
    tmp_path: Path,
) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem, strategy=_RecordedArgumentStrategy(ratio=0.42)
    )

    path = save_preset(optimizer, tmp_path / "live_argument.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    assert saved["strategy"]["params"]["ratio"] == pytest.approx(0.84)
    reloaded = driving.Optimizer(problem, **load_preset(path))
    assert reloaded.strategy.ratio == pytest.approx(1.68)

    assert optimizer.strategy.ratio == pytest.approx(0.84)


def test_saved_preset_uses_recorded_value_when_attribute_has_another_name(
    tmp_path: Path,
) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem, strategy=_PrivateArgumentStrategy(ratio=0.42)
    )

    path = save_preset(optimizer, tmp_path / "private_argument.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    assert saved["strategy"]["params"]["ratio"] == pytest.approx(0.42)
    reloaded = driving.Optimizer(problem, **load_preset(path))
    assert reloaded.strategy._r == pytest.approx(0.42)

    assert optimizer.strategy._r == pytest.approx(0.42)
    assert to_spec(reloaded) == to_spec(optimizer)


def test_saved_preset_writes_live_crossover_probability(tmp_path: Path) -> None:
    problem = _problem()
    crossover = CrossoverSBX(prob=0.9, eta=15.0)
    optimizer = driving.Optimizer(
        problem,
        strategy=DirectStrategy(
            algorithm=GA(
                crossover,
                MutationUniform(prob_var=0.3),
                SequentialSelection(),
                TruncationSelection(),
            )
        ),
    )
    crossover.prob = 0.5

    path = save_preset(optimizer, tmp_path / "crossover_probability.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    crossover_spec = saved["strategy"]["params"]["algorithm"]["params"]["crossover"]
    assert crossover_spec["params"]["prob"] == pytest.approx(0.5)
    reloaded = driving.Optimizer(problem, **load_preset(path))
    reloaded_crossover = reloaded.strategy.algorithm.crossover
    assert reloaded_crossover.prob == pytest.approx(0.5)


@pytest.mark.parametrize(
    "settings",
    [
        {"type": "custom", "x": 1},
        {"callable": "math.isnan"},
        {"nested": {"type": "custom"}, "items": [{"callable": "math.isnan"}]},
        {"$literal": {"x": 1}},
    ],
    ids=["type_key", "callable_key", "nested", "literal_key"],
)
def test_saved_preset_keeps_user_dictionaries_apart_from_specs(
    tmp_path: Path, settings: dict[str, Any]
) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(problem, strategy=_SettingsStrategy(settings))

    path = save_preset(optimizer, tmp_path / "settings.yaml")
    reloaded = driving.Optimizer(problem, **load_preset(path))

    assert reloaded.strategy.settings == settings
    assert to_spec(reloaded) == to_spec(optimizer)


def test_saved_preset_with_spec_like_user_dictionary_uses_schema_version_three(
    tmp_path: Path,
) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem, strategy=_SettingsStrategy({"type": "custom", "x": 1})
    )

    path = save_preset(optimizer, tmp_path / "settings.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))

    assert saved["schema_version"] == 3
    reloaded = driving.Optimizer(problem, **load_preset(path))
    assert reloaded.strategy.settings == {"type": "custom", "x": 1}


def test_saved_preset_uses_schema_version_three_for_literal_in_registry_spec(
    tmp_path: Path,
) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem,
        strategy=_RegistrySpecStrategy(_SettingsStrategy({"type": "custom", "x": 1})),
    )

    path = save_preset(optimizer, tmp_path / "registry_spec.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    reloaded = driving.Optimizer(problem, **load_preset(path))

    assert saved["schema_version"] == 3
    assert reloaded.strategy.inner.settings == {"type": "custom", "x": 1}


def test_save_preset_refuses_explicit_generator_for_reserved_argument(
    tmp_path: Path,
) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem,
        acquisition=EHVIAcquisition(n_samples=8, rng=np.random.default_rng(22)),
    )
    destination = tmp_path / "generator.yaml"

    with pytest.raises(ValidationError, match="rng"):
        save_preset(optimizer, destination)

    assert not destination.exists()


def test_schema_two_preset_reads_literal_marker_dictionary_as_user_data(
    tmp_path: Path,
) -> None:
    path = tmp_path / "schema_two.yaml"
    path.write_text(
        textwrap.dedent(
            """
            schema_version: 2
            strategy:
              type: PresetSettingsStrategy
              params:
                settings:
                  $literal:
                    x: 1
            """
        ),
        encoding="utf-8",
    )

    loaded = load_preset(path)

    assert loaded["strategy"].settings == {"$literal": {"x": 1}}


def test_load_preset_keeps_reading_component_stage_metadata(tmp_path: Path) -> None:
    path = tmp_path / "metadata.yaml"
    path.write_text(
        textwrap.dedent(
            """
            schema_version: 2
            strategy:
              type: DirectStrategy
              params: {}
              _registry_stage_metadata:
                label: stored
            """
        ),
        encoding="utf-8",
    )

    loaded = load_preset(path)

    assert loaded["strategy"].label == "stored"


def test_saved_preset_omits_filled_defaults(tmp_path: Path) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem, strategy=IndividualBasedStrategy(0.25, algorithm=_ga())
    )
    optimizer.describe()
    runtime = optimizer.create_runtime(seed=1)
    runtime.close()

    path = save_preset(optimizer, tmp_path / "configured.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))

    assert saved["schema_version"] == 2
    assert set(saved) == {"schema_version", "strategy"}
    assert saved["strategy"]["type"] == "IndividualBasedStrategy"
    assert saved["strategy"]["params"]["evaluation_ratio"] == 0.25
    assert "initializer" not in saved
    assert "termination" not in saved
    assert "comparator" not in saved
    assert saved["strategy"]["params"].get("surrogate_manager") is None
    assert (
        saved["strategy"]["params"].get("evaluation_planner") is None
        or saved["strategy"]["params"]["evaluation_planner"]["type"]
        == "saealib.evaluation_planner._StrategyRatioPlanner"
    )


@register("PresetRecordedArgumentStrategy")
class _RecordedArgumentStrategy(DirectStrategy):
    def __init__(
        self,
        ratio: float = 0.5,
        *,
        algorithm: Any = None,
        evaluation_planner: Any = None,
        feedback_builder: Any = None,
    ) -> None:
        super().__init__(
            None,
            algorithm=algorithm,
            evaluation_planner=evaluation_planner,
            feedback_builder=feedback_builder,
        )
        self.ratio = ratio * 2


@register("PresetPrivateArgumentStrategy")
class _PrivateArgumentStrategy(DirectStrategy):
    def __init__(
        self,
        ratio: float = 0.5,
        *,
        algorithm: Any = None,
        evaluation_planner: Any = None,
        feedback_builder: Any = None,
    ) -> None:
        super().__init__(
            None,
            algorithm=algorithm,
            evaluation_planner=evaluation_planner,
            feedback_builder=feedback_builder,
        )
        self._r = ratio


@register("PresetSettingsStrategy")
class _SettingsStrategy(DirectStrategy):
    def __init__(
        self,
        settings: Any = None,
        *,
        algorithm: Any = None,
        evaluation_planner: Any = None,
        feedback_builder: Any = None,
    ) -> None:
        super().__init__(
            None,
            algorithm=algorithm,
            evaluation_planner=evaluation_planner,
            feedback_builder=feedback_builder,
        )
        self.settings = settings


@register("PresetRegistrySpecStrategy")
class _RegistrySpecStrategy(OptimizationStrategy):
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._registry_spec = {
            "type": "PresetRegistrySpecStrategy",
            "params": {"inner": inner},
        }

    def propose(self, population, archive, *, limit, comparator=None):
        raise NotImplementedError

    def apply_results(self, results, population, archive, *, comparator=None):
        raise NotImplementedError
        return population


@register("PresetTemplateHolderStrategy")
class _TemplateHolderStrategy(OptimizationStrategy):
    def __init__(self, template: driving.Optimizer, ratio: float = 0.5) -> None:
        self.template = template
        self.ratio = ratio

    def propose(self, population, archive, *, limit, comparator=None):
        raise NotImplementedError

    def apply_results(self, results, population, archive, *, comparator=None):
        raise NotImplementedError
        return population


@register("PresetProblemHolderStrategy")
class _ProblemHolderStrategy(OptimizationStrategy):
    def __init__(self, target_problem=None, ratio: float = 0.5) -> None:
        self.target_problem = target_problem
        self.ratio = ratio

    def propose(self, population, archive, *, limit, comparator=None):
        raise NotImplementedError

    def apply_results(self, results, population, archive, *, comparator=None):
        raise NotImplementedError
        return population


@register("PresetPipelineHolderStrategy")
class _PipelineHolderStrategy(OptimizationStrategy):
    def __init__(self, pipeline) -> None:
        self.pipeline = pipeline

    def propose(self, population, archive, *, limit, comparator=None):
        raise NotImplementedError

    def apply_results(self, results, population, archive, *, comparator=None):
        raise NotImplementedError
        return population


@register("PresetVarargHolderStrategy")
class _VarargHolderStrategy(OptimizationStrategy):
    def __init__(self, *items, note: str = "default") -> None:
        self.items = items
        self.note = note

    def propose(self, population, archive, *, limit, comparator=None):
        raise NotImplementedError

    def apply_results(self, results, population, archive, *, comparator=None):
        raise NotImplementedError
        return population


def test_problem_argument_is_not_written_as_a_component(tmp_path: Path) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem, strategy=_ProblemHolderStrategy(problem, ratio=0.4)
    )

    path = save_preset(optimizer, tmp_path / "problem_holder.yaml")
    text = path.read_text("utf-8")
    assert "target_problem" not in text
    assert "saealib.problem" not in text
    assert "func:" not in text
    reloaded = driving.Optimizer(problem, **load_preset(path))
    assert reloaded.strategy.ratio == 0.4
    assert reloaded.strategy.target_problem is None


def test_vararg_component_with_keyword_setting_is_unknown_with_warning(
    tmp_path: Path,
) -> None:
    problem = _problem()
    holder = _VarargHolderStrategy(CrossoverBLXAlpha(prob=0.7, alpha=0.4), note="kept")
    optimizer = driving.Optimizer(problem, strategy=holder)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(optimizer, tmp_path / "vararg_holder.yaml")

    messages = [str(item.message) for item in recorded]
    assert any(
        "strategy" in message and "note" in message and "settings" in message
        for message in messages
    )
    saved = yaml.safe_load(path.read_text("utf-8"))
    assert saved["strategy"] == {"unknown": type(holder).__name__}
    with pytest.raises(ValidationError, match="strategy"):
        load_preset(path)
    assert load_preset(path, fill={"strategy": holder})["strategy"] is holder


def test_optimizer_with_inner_optimizer_template_round_trips(tmp_path: Path) -> None:
    problem = _problem()
    inner = driving.Optimizer(
        strategy=IndividualBasedStrategy(0.1), termination=max_fe(5)
    )
    optimizer = driving.Optimizer(
        problem, strategy=_TemplateHolderStrategy(inner, ratio=0.7)
    )

    path = save_preset(optimizer, tmp_path / "template.yaml")
    reloaded = driving.Optimizer(problem, **load_preset(path))

    assert to_spec(reloaded) == to_spec(optimizer)
    template = reloaded.strategy.template
    assert isinstance(template, driving.Optimizer)
    assert type(template.strategy).__name__ == "IndividualBasedStrategy"
    assert reloaded.strategy.ratio == 0.7


def test_with_post_lambda_is_written_as_unknown_with_position_warning(
    tmp_path: Path,
) -> None:
    problem = _problem()
    hooked = CrossoverBLXAlpha(prob=0.7, alpha=0.4).with_post(
        lambda offspring, parents, rng, ctx=None: offspring
    )
    optimizer = driving.Optimizer(
        problem,
        strategy=DirectStrategy(
            algorithm=GA(
                hooked,
                MutationUniform(prob_var=0.3),
                SequentialSelection(),
                TruncationSelection(),
            )
        ),
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(optimizer, tmp_path / "hooked.yaml")

    messages = [str(item.message) for item in recorded]
    assert any(
        "strategy.algorithm.crossover" in message
        and "post_crossover" in message
        and "without that component's settings" in message
        for message in messages
    )
    saved = yaml.safe_load(path.read_text("utf-8"))
    crossover = saved["strategy"]["params"]["algorithm"]["params"]["crossover"]
    assert crossover == {"unknown": "CrossoverBLXAlpha"}


def test_save_preset_warning_points_at_the_calling_file(tmp_path: Path) -> None:
    problem = _problem()
    hooked = CrossoverBLXAlpha(prob=0.7, alpha=0.4).with_post(
        lambda offspring, parents, rng, ctx=None: offspring
    )
    optimizer = driving.Optimizer(
        problem,
        strategy=DirectStrategy(
            algorithm=GA(
                hooked,
                MutationUniform(prob_var=0.3),
                SequentialSelection(),
                TruncationSelection(),
            )
        ),
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        save_preset(optimizer, tmp_path / "warning_source.yaml")

    warning = next(item for item in recorded if "post_crossover" in str(item.message))
    assert Path(warning.filename).resolve() == Path(__file__).resolve()


def test_pymoo_engine_is_written_as_unknown_with_position_warning(
    tmp_path: Path,
) -> None:
    import pymoo.algorithms.soo.nonconvex.ga as pymoo_ga

    problem = _problem()
    engine = pymoo_ga.GA(pop_size=6)
    optimizer = driving.Optimizer(
        problem,
        strategy=GenerationBasedStrategy(gen_ctrl=2, algorithm=PymooAlgorithm(engine)),
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(optimizer, tmp_path / "engine.yaml")

    messages = [str(item.message) for item in recorded]
    assert any("strategy.algorithm.pymoo_algorithm" in message for message in messages)
    saved = yaml.safe_load(path.read_text("utf-8"))
    algorithm = saved["strategy"]["params"]["algorithm"]
    assert algorithm["params"]["pymoo_algorithm"] == {"unknown": type(engine).__name__}


def test_loading_unknowns_without_fill_lists_every_position_and_fill_rebuilds(
    tmp_path: Path,
) -> None:
    problem = _problem()
    hooked = CrossoverBLXAlpha(prob=0.7, alpha=0.4).with_post(
        lambda offspring, parents, rng, ctx=None: offspring
    )
    optimizer = driving.Optimizer(
        problem,
        strategy=DirectStrategy(
            algorithm=GA(
                hooked,
                MutationUniform(prob_var=0.3),
                SequentialSelection(),
                TruncationSelection(),
            )
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = save_preset(optimizer, tmp_path / "hooked.yaml")

    with pytest.raises(ValidationError) as refused:
        load_preset(path)
    assert "strategy.algorithm.crossover" in str(refused.value)

    with pytest.raises(ValidationError) as unmatched:
        load_preset(
            path,
            fill={
                "strategy.missing": hooked,
                "strategy.algorithm.crossover": hooked,
            },
        )
    assert "strategy.missing" in str(unmatched.value)
    assert "'strategy.algorithm.crossover'" in str(unmatched.value)

    loaded = load_preset(path, fill={"strategy.algorithm.crossover": hooked})
    reloaded = driving.Optimizer(problem, **loaded)
    built_algorithm = reloaded.strategy.algorithm
    assert isinstance(built_algorithm, GA)
    assert built_algorithm.crossover is hooked

    unknown_file = tmp_path / "two_unknowns.yaml"
    unknown_file.write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "strategy": {
                    "type": "IndividualBasedStrategy",
                    "params": {
                        "evaluation_ratio": 0.1,
                        "algorithm": {"unknown": "GA"},
                        "surrogate_manager": {"unknown": "LocalSurrogateManager"},
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError) as both:
        load_preset(unknown_file)
    assert "strategy.algorithm" in str(both.value)
    assert "strategy.surrogate_manager" in str(both.value)

    manager = LocalSurrogateManager(RBFSurrogate(GaussianKernel()))
    filled = load_preset(
        unknown_file,
        fill={
            "strategy.algorithm": _ga(),
            "strategy.surrogate_manager": manager,
        },
    )
    strategy = filled["strategy"]
    assert strategy.algorithm.crossover is not None
    assert strategy.surrogate_manager is manager


def test_filled_pymoo_engine_rebuilds_configured_algorithm(tmp_path: Path) -> None:
    import pymoo.algorithms.soo.nonconvex.ga as pymoo_ga

    problem = _problem()
    engine = pymoo_ga.GA(pop_size=6)
    optimizer = driving.Optimizer(
        problem,
        strategy=GenerationBasedStrategy(gen_ctrl=2, algorithm=PymooAlgorithm(engine)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = save_preset(optimizer, tmp_path / "engine.yaml")

    loaded = load_preset(path, fill={"strategy.algorithm.pymoo_algorithm": engine})
    reloaded = driving.Optimizer(problem, **loaded)
    assert reloaded.strategy.algorithm.pymoo_algorithm is engine


def test_flat_schema_preset_loads_nested_components(tmp_path: Path) -> None:
    path = tmp_path / "flat.yaml"
    path.write_text(
        textwrap.dedent(
            """
            schema_version: 1
            algorithm:
              type: GA
              params:
                crossover: {type: CrossoverBLXAlpha, params: {prob: 0.7, alpha: 0.4}}
                mutation: {type: MutationUniform, params: {prob_var: 0.3}}
                parent_selection: {type: SequentialSelection}
                survivor_selection: {type: TruncationSelection}
            strategy:
              type: IndividualBasedStrategy
              params: {evaluation_ratio: 0.2}
            termination:
              type: Termination
              params: [{type: max_fe, params: {value: 60}}]
            """
        ),
        encoding="utf-8",
    )

    loaded = load_preset(path)
    optimizer = driving.Optimizer(_problem(), **loaded)

    assert isinstance(loaded["strategy"], IndividualBasedStrategy)
    assert loaded["strategy"].evaluation_ratio == 0.2
    assert isinstance(loaded["strategy"].algorithm, GA)
    assert isinstance(loaded["termination"], Termination)
    assert optimizer.validate() == []


def test_flat_schema_algorithm_without_strategy_uses_bundled_strategy(
    tmp_path: Path,
) -> None:
    path = tmp_path / "algorithm_only.yaml"
    path.write_text(
        textwrap.dedent(
            """
            schema_version: 1
            algorithm:
              type: PSO
              params: {}
            termination:
              type: Termination
              params: [{type: max_fe, params: {value: 20}}]
            """
        ),
        encoding="utf-8",
    )

    loaded = load_preset(path)
    strategy = loaded["strategy"]
    assert isinstance(strategy, IndividualBasedStrategy)
    assert type(strategy.algorithm).__name__ == "PSO"


def test_problem_file_seed_is_refused_but_components_merge_with_preset(
    tmp_path: Path,
) -> None:
    problem_only = textwrap.dedent(
        """
        import numpy as np
        from saealib import Problem
        problem = Problem(
            func=lambda x: float(np.sum(np.asarray(x) ** 2)),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
        )
        """
    )
    with_seed = tmp_path / "problem_seed.py"
    with_seed.write_text(problem_only + "\nseed = 42\n", encoding="utf-8")

    with pytest.raises(ValidationError, match=r"create_runtime\(seed="):
        driving.Optimizer.from_problem_file(with_seed)

    preset = tmp_path / "preset.yaml"
    preset.write_text(
        textwrap.dedent(
            """
            schema_version: 1
            algorithm:
              type: GA
              params:
                crossover: {type: CrossoverBLXAlpha, params: {prob: 0.7, alpha: 0.4}}
                mutation: {type: MutationUniform, params: {prob_var: 0.3}}
                parent_selection: {type: SequentialSelection}
                survivor_selection: {type: TruncationSelection}
            strategy:
              type: IndividualBasedStrategy
              params: {evaluation_ratio: 0.2}
            """
        ),
        encoding="utf-8",
    )
    problem_file = tmp_path / "problem_components.py"
    problem_file.write_text(
        problem_only
        + textwrap.dedent(
            """
            from saealib.strategy.gb import GenerationBasedStrategy
            from saealib.termination import Termination, max_fe
            strategy = GenerationBasedStrategy(gen_ctrl=7)
            termination = Termination(max_fe(30))
            """
        ),
        encoding="utf-8",
    )

    optimizer = driving.Optimizer.from_problem_file(problem_file, preset=preset)

    assert isinstance(optimizer.strategy, GenerationBasedStrategy)
    assert optimizer.strategy.gen_ctrl == 7
    assert isinstance(optimizer.strategy.algorithm, GA)
    assert isinstance(optimizer.termination, Termination)
    assert optimizer.validate() == []


def test_problem_file_refuses_a_variable_of_the_wrong_role(tmp_path: Path) -> None:
    problem_file = tmp_path / "wrong_role.py"
    problem_file.write_text(
        textwrap.dedent(
            """
            import numpy as np
            from saealib import CrossoverBLXAlpha, Problem
            problem = Problem(
                func=lambda x: float(np.sum(np.asarray(x) ** 2)),
                dim=2,
                n_obj=1,
                direction=np.array([-1.0]),
                lb=[-5.0, -5.0],
                ub=[5.0, 5.0],
            )
            algorithm = CrossoverBLXAlpha(prob=0.7, alpha=0.4)
            """
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="algorithm"):
        driving.Optimizer.from_problem_file(problem_file)


def test_explicit_none_components_round_trip(tmp_path: Path) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.1),
        initializer=None,
        termination=None,
    )

    path = save_preset(optimizer, tmp_path / "explicit_none.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    assert saved["initializer"] is None
    assert saved["termination"] is None

    loaded = load_preset(path)
    assert loaded["initializer"] is None
    assert loaded["termination"] is None
    reloaded = driving.Optimizer(problem, **loaded)
    assert to_spec(reloaded) == to_spec(optimizer)
    assert reloaded._omitted_components == set()


def test_saved_preset_keeps_construction_time_default_typed_rates(
    tmp_path: Path,
) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(problem, strategy=DirectStrategy(algorithm=_ga()))
    path = save_preset(optimizer, tmp_path / "default_typed.yaml")

    saved = yaml.safe_load(path.read_text("utf-8"))
    algorithm_params = saved["strategy"]["params"]["algorithm"]["params"]
    assert algorithm_params["integer_crossover"]["params"]["prob"] == pytest.approx(0.7)
    assert algorithm_params["categorical_crossover"]["params"]["prob"] == pytest.approx(
        0.7
    )
    assert algorithm_params["integer_mutation"]["params"]["prob_var"] == (
        pytest.approx(0.3)
    )
    assert algorithm_params["categorical_mutation"]["params"]["prob_var"] == (
        pytest.approx(0.3)
    )

    reloaded = driving.Optimizer(problem, **load_preset(path))
    algorithm = reloaded.strategy.algorithm
    algorithm.crossover.prob = 0.25
    algorithm.mutation.prob_var = 0.2
    assert algorithm.integer_crossover.prob == pytest.approx(0.7)
    assert algorithm.categorical_crossover.prob == pytest.approx(0.7)
    assert algorithm.integer_mutation.prob_var == pytest.approx(0.3)
    assert algorithm.categorical_mutation.prob_var == pytest.approx(0.3)


def test_saved_preset_serializes_changed_default_typed_operator(
    tmp_path: Path,
) -> None:
    problem = _problem()
    ga = _ga()
    ga.integer_crossover.eta = 42.0
    ga.integer_mutation.prob = 0.6
    optimizer = driving.Optimizer(problem, strategy=DirectStrategy(algorithm=ga))
    path = tmp_path / "changed_typed.yaml"

    save_preset(optimizer, path)
    saved = yaml.safe_load(path.read_text("utf-8"))
    algorithm_params = saved["strategy"]["params"]["algorithm"]["params"]
    assert algorithm_params["integer_crossover"]["params"]["eta"] == pytest.approx(42.0)
    assert algorithm_params["integer_mutation"]["params"]["prob"] == pytest.approx(0.6)

    reloaded = driving.Optimizer(problem, **load_preset(path))
    algorithm = reloaded.strategy.algorithm
    assert algorithm.integer_crossover.eta == pytest.approx(42.0)
    assert algorithm.integer_mutation.prob == pytest.approx(0.6)


def test_saved_preset_keeps_explicit_typed_operators(tmp_path: Path) -> None:
    problem = _problem()
    ga = GA(
        CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
        integer_crossover=CrossoverIntegerSBX(0.4, eta=10.0),
        categorical_crossover=CrossoverCategorical(0.3),
    )
    optimizer = driving.Optimizer(problem, strategy=DirectStrategy(algorithm=ga))
    path = save_preset(optimizer, tmp_path / "explicit_typed.yaml")

    saved = yaml.safe_load(path.read_text("utf-8"))
    algorithm_params = saved["strategy"]["params"]["algorithm"]["params"]
    assert algorithm_params["integer_crossover"]["params"]["prob"] == (
        pytest.approx(0.4)
    )
    assert algorithm_params["categorical_crossover"]["params"]["prob"] == (
        pytest.approx(0.3)
    )

    reloaded = driving.Optimizer(problem, **load_preset(path))
    algorithm = reloaded.strategy.algorithm
    algorithm.crossover.prob = 0.1
    assert algorithm.integer_crossover.prob == pytest.approx(0.4)
    assert algorithm.categorical_crossover.prob == pytest.approx(0.3)


def test_repair_aggregator_and_comparator_round_trip(tmp_path: Path) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=_ga()),
        comparator=SingleObjectiveComparator(eps_obj=1e-5),
        repair=[BoundReflect(), GradientRepair(max_iter=3)],
        violation_aggregator=ViolationAggregator(),
    )

    path = save_preset(optimizer, tmp_path / "optional.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    assert saved["repair"][1]["type"] == "GradientRepair"
    assert saved["violation_aggregator"]["type"] == "ViolationAggregator"
    assert "direction" not in saved["comparator"]["params"]
    reloaded = driving.Optimizer(problem, **load_preset(path))
    assert to_spec(reloaded) == to_spec(optimizer)
    assert isinstance(reloaded.repair, tuple)
    assert isinstance(reloaded.repair[0], BoundReflect)
    assert isinstance(reloaded.repair[1], GradientRepair)
    assert reloaded.repair[1].max_iter == 3
    assert isinstance(reloaded.violation_aggregator, ViolationAggregator)
    assert reloaded.comparator.eps_obj == 1e-5


def test_termination_with_multiple_conditions_round_trips(tmp_path: Path) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.1),
        termination=Termination(max_fe(10), max_gen(2)),
    )
    path = save_preset(optimizer, tmp_path / "termination.yaml")
    reloaded = driving.Optimizer(problem, **load_preset(path))
    assert to_spec(reloaded) == to_spec(optimizer)


def _ga_variant(prob_var: float = 0.42) -> GA:
    return GA(
        CrossoverBLXAlpha(prob=1.0, alpha=0.4),
        MutationUniform(prob_var=prob_var),
        SequentialSelection(),
        TruncationSelection(),
    )


@pytest.mark.parametrize("mode", ("omitted", "deferred"))
@pytest.mark.parametrize(
    "acquisition_factory",
    (
        pytest.param(lambda: MeanPrediction(), id="default_mean_prediction"),
        pytest.param(lambda: NoveltyAcquisition(k=3), id="novelty"),
    ),
)
def test_saved_preset_keeps_given_children_for_omitted_or_deferred_strategy(
    tmp_path: Path, mode: str, acquisition_factory
) -> None:
    problem = _problem()
    algorithm = _ga_variant()
    surrogate = RBFSurrogate(GaussianKernel(), alpha=0.123)
    acquisition = acquisition_factory()
    kwargs: dict[str, Any] = {
        "algorithm": algorithm,
        "surrogate": surrogate,
        "acquisition": acquisition,
    }
    if mode == "deferred":
        kwargs["strategy"] = IndividualBasedStrategy(0.5)
    optimizer = driving.Optimizer(
        problem if mode == "omitted" else None,
        **kwargs,
    )

    path = save_preset(optimizer, tmp_path / f"{mode}.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    assert saved["strategy"]["type"] == "IndividualBasedStrategy"
    if mode == "deferred":
        assert saved["strategy"]["params"]["evaluation_ratio"] == 0.5
    if isinstance(acquisition, NoveltyAcquisition):
        assert saved["strategy"]["params"]["acquisition"]["params"]["k"] == 3

    reloaded = driving.Optimizer(problem, **load_preset(path))
    runtime = reloaded.create_runtime(seed=1)
    try:
        placed = runtime.optimizer.strategy
        assert placed.algorithm.mutation.prob_var == pytest.approx(0.42)
        assert isinstance(placed.surrogate_manager.surrogate, RBFSurrogate)
        assert placed.surrogate_manager.surrogate.alpha == pytest.approx(0.123)
        assert type(placed.acquisition) is type(acquisition)
        if isinstance(acquisition, NoveltyAcquisition):
            assert placed.acquisition.k == 3
        if mode == "deferred":
            assert placed.evaluation_ratio == pytest.approx(0.5)
    finally:
        runtime.close()


def test_deferred_surrogate_preset_keeps_constrained_defaults(
    tmp_path: Path,
) -> None:
    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    optimizer = driving.Optimizer(
        None,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RBFSurrogate(GaussianKernel(), alpha=0.123),
    )
    path = save_preset(optimizer, tmp_path / "deferred_constrained.yaml")
    reloaded = driving.Optimizer(problem, **load_preset(path))
    runtime = reloaded.create_runtime(seed=1)
    try:
        manager = runtime.optimizer.strategy.surrogate_manager
        assert isinstance(manager, LocalSurrogateManager)
        assert manager.targets == ["f", "g"]
        assert isinstance(manager.surrogate, RBFSurrogate)
        assert manager.surrogate.alpha == pytest.approx(0.123)
    finally:
        runtime.close()
    again_path = save_preset(reloaded, tmp_path / "deferred_constrained_again.yaml")
    reloaded_again = driving.Optimizer(problem, **load_preset(again_path))
    runtime_again = reloaded_again.create_runtime(seed=1)
    try:
        manager_again = runtime_again.optimizer.strategy.surrogate_manager
        assert isinstance(manager_again, LocalSurrogateManager)
        assert manager_again.targets == ["f", "g"]
        assert isinstance(manager_again.surrogate, RBFSurrogate)
        assert manager_again.surrogate.alpha == pytest.approx(0.123)
    finally:
        runtime_again.close()


def test_default_preset_creates_and_runs_on_constrained_problem_silently(
    tmp_path: Path, checked_runtime: Any
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    optimizer = driving.Optimizer(
        None,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RBFSurrogate(GaussianKernel(), alpha=0.123),
        initializer=LHSInitializer(4, 4),
        termination=max_fe(8),
    )
    path = save_preset(optimizer, tmp_path / "deferred_constrained.yaml")
    reloaded = driving.Optimizer(constrained, **load_preset(path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(reloaded, seed=1) as runtime:
            manager = runtime.optimizer.strategy.surrogate_manager
            assert isinstance(manager, LocalSurrogateManager)
            assert manager.targets == ["f", "g"]
            result = runtime.run()
    assert result.fe > 0
    assert not [
        item
        for item in caught
        if issubclass(item.category, RuntimeWarning)
        and "constraints_not_learned" in str(item.message)
    ]


def test_deferred_surrogate_preset_preserves_explicit_manager_settings(
    tmp_path: Path,
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    optimizer = driving.Optimizer(
        None,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RBFSurrogate(GaussianKernel(), alpha=0.123),
    )
    path = save_preset(optimizer, tmp_path / "deferred.yaml")
    text = path.read_text("utf-8")
    assert "_registry_spec_snapshot" not in text
    assert "_deferred_default_surrogate" not in text
    saved = yaml.safe_load(text)
    assert set(saved["strategy"]["params"]["surrogate_manager"]["params"]) == {
        "surrogate"
    }
    assert saved["strategy"]["params"]["surrogate_manager"][
        "_registry_stage_metadata"
    ] == {"_default_surrogate_manager": True}

    for problem in (None, constrained):
        modified = yaml.safe_load(text)
        manager_params = modified["strategy"]["params"]["surrogate_manager"]["params"]
        manager_params["n_neighbors"] = 7
        modified_path = tmp_path / "deferred_neighbors.yaml"
        modified_path.write_text(yaml.safe_dump(modified, sort_keys=False), "utf-8")
        loaded = load_preset(modified_path)
        assert loaded["strategy"].surrogate_manager.training_set.n_neighbors == 7
        runtime = driving.Optimizer(
            problem if problem is not None else _problem(), **loaded
        ).create_runtime(seed=1)
        try:
            live = runtime.optimizer.strategy.surrogate_manager
            assert live.training_set.n_neighbors == 7
            assert getattr(live, "targets", None) is None
            if problem is not None:
                assert any(
                    item.code == "constraints_not_learned"
                    for item in runtime.optimizer.diagnose()
                )
        finally:
            runtime.close()

    transformed = yaml.safe_load(text)
    transformed["strategy"]["params"]["surrogate_manager"]["transform"] = {"x": None}
    transformed_path = tmp_path / "deferred_transform.yaml"
    transformed_path.write_text(yaml.safe_dump(transformed, sort_keys=False), "utf-8")
    loaded_transform = load_preset(transformed_path)
    loaded_manager = loaded_transform["strategy"].surrogate_manager
    expected_transform = to_spec(loaded_manager).get("transform")
    assert expected_transform is not None
    runtime = driving.Optimizer(constrained, **loaded_transform).create_runtime(seed=1)
    try:
        live_transform = runtime.optimizer.strategy.surrogate_manager
        assert to_spec(live_transform).get("transform") == expected_transform
        assert getattr(live_transform, "targets", None) is None
    finally:
        runtime.close()

    loaded_accuracy = load_preset(path)
    evaluator = LOOAccuracyEvaluator()
    loaded_accuracy["strategy"].surrogate_manager.accuracy_evaluator = evaluator
    runtime = driving.Optimizer(constrained, **loaded_accuracy).create_runtime(seed=1)
    try:
        live_accuracy = runtime.optimizer.strategy.surrogate_manager
        assert isinstance(live_accuracy.accuracy_evaluator, LOOAccuracyEvaluator)
        assert getattr(live_accuracy, "targets", None) is None
    finally:
        runtime.close()


def test_saved_preset_keeps_pending_children_of_nested_optimizer(
    tmp_path: Path,
) -> None:
    problem = _problem()
    island = driving.Optimizer(
        algorithm=_ga_variant(),
        surrogate=RBFSurrogate(GaussianKernel(), alpha=0.123),
        acquisition=NoveltyAcquisition(k=2),
    )
    root = Islands([island, driving.Optimizer()], problem=problem)

    path = save_preset(root, tmp_path / "nested_pending.yaml")
    loaded = load_preset(path)["optimizer"]
    placed = loaded.islands[0].strategy
    assert placed.algorithm.mutation.prob_var == pytest.approx(0.42)
    assert isinstance(placed.surrogate_manager.surrogate, RBFSurrogate)
    assert placed.surrogate_manager.surrogate.alpha == pytest.approx(0.123)
    assert isinstance(placed.acquisition, NoveltyAcquisition)
    assert placed.acquisition.k == 2


def test_pending_value_that_cannot_be_written_is_unknown_with_position(
    tmp_path: Path,
) -> None:
    class _LocalSurrogate(RBFSurrogate):
        pass

    optimizer = driving.Optimizer(
        None,
        algorithm=_ga_variant(),
        surrogate=_LocalSurrogate(GaussianKernel()),
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(optimizer, tmp_path / "pending_unknown.yaml")

    assert any(
        "strategy.surrogate_manager.surrogate" in str(item.message)
        and "{unknown:" in str(item.message)
        for item in recorded
    )
    saved = yaml.safe_load(path.read_text("utf-8"))
    assert saved["strategy"]["params"]["surrogate_manager"]["params"]["surrogate"] == {
        "unknown": "_LocalSurrogate"
    }
    with pytest.raises(
        ValidationError, match=r"strategy\.surrogate_manager\.surrogate"
    ):
        load_preset(path)


@pytest.mark.parametrize(
    ("child_arguments", "term"),
    (
        pytest.param(
            {"algorithm": CrossoverBLXAlpha(prob=0.7, alpha=0.4)},
            "algorithm",
            id="algorithm_wrong_role",
        ),
        pytest.param(
            {"acquisition": CrossoverBLXAlpha(prob=0.7, alpha=0.4)},
            "acquisition",
            id="acquisition_wrong_role",
        ),
        pytest.param(
            {"surrogate": object()},
            "surrogate",
            id="surrogate_wrong_type",
        ),
    ),
)
def test_invalid_pending_child_is_refused_with_position(
    tmp_path: Path, child_arguments: dict[str, Any], term: str
) -> None:
    optimizer = driving.Optimizer(None, **child_arguments)

    with pytest.raises(ValidationError) as refused:
        save_preset(optimizer, tmp_path / "invalid_pending.yaml")

    message = str(refused.value)
    assert "strategy" in message
    assert term in message


def test_pending_children_with_explicit_none_strategy_are_refused(
    tmp_path: Path,
) -> None:
    optimizer = driving.Optimizer(strategy=None, algorithm=_ga_variant())

    with pytest.raises(ValidationError, match="strategy"):
        save_preset(optimizer, tmp_path / "explicit_none_pending.yaml")


def test_pending_children_in_nested_holder_optimizer_are_unknown_with_position(
    tmp_path: Path,
) -> None:
    inner = driving.Optimizer(algorithm=_ga_variant())
    optimizer = driving.Optimizer(
        _problem(), strategy=_TemplateHolderStrategy(inner, ratio=0.5)
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(optimizer, tmp_path / "nested_holder_pending.yaml")

    assert any("strategy.template" in str(item.message) for item in recorded)
    saved = yaml.safe_load(path.read_text("utf-8"))
    assert saved["strategy"]["params"]["template"] == {"unknown": "Optimizer"}
    with pytest.raises(ValidationError, match=r"strategy\.template"):
        load_preset(path)


@register("PresetNoArgumentStrategy")
class _NoArgumentStrategy(DirectStrategy):
    def __init__(self) -> None:
        super().__init__()


@register("PresetFixedOffspringStrategy")
class _FixedOffspringStrategy(DirectStrategy):
    def __init__(self, n_offspring: int = 2) -> None:
        super().__init__(n_offspring)


@register("PresetDiscardingAlgorithmStrategy")
class _DiscardingAlgorithmStrategy(DirectStrategy):
    def __init__(self, n_offspring: int = 2, *, algorithm: Any = None) -> None:
        del algorithm
        super().__init__(n_offspring)


@register("PresetSlotHolderStrategy")
class _SlotHolderStrategy(DirectStrategy):
    surrogate_manager: Any
    acquisition: Any

    def __init__(self, n_offspring: int = 2) -> None:
        super().__init__(n_offspring)
        self.surrogate_manager = None
        self.acquisition = None


@register("PresetConfiguredAlgorithmStrategy")
class _ConfiguredAlgorithmStrategy(DirectStrategy):
    def __init__(self, n_offspring: int = 2, *, algorithm: Any = None) -> None:
        super().__init__(n_offspring, algorithm=algorithm)


@pytest.mark.parametrize(
    ("strategy_factory", "child_arguments", "position"),
    (
        pytest.param(
            lambda: _NoArgumentStrategy(),
            {"algorithm": _ga_variant()},
            "strategy.algorithm",
            id="no_arguments",
        ),
        pytest.param(
            lambda: _FixedOffspringStrategy(),
            {"algorithm": _ga_variant()},
            "strategy.algorithm",
            id="offspring_argument_only",
        ),
        pytest.param(
            lambda: _DiscardingAlgorithmStrategy(),
            {"algorithm": _ga_variant()},
            "strategy.algorithm",
            id="constructor_discards_algorithm",
        ),
        pytest.param(
            lambda: _SlotHolderStrategy(),
            {"surrogate": RBFSurrogate(GaussianKernel(), alpha=0.123)},
            "strategy.surrogate_manager",
            id="surrogate_slot",
        ),
        pytest.param(
            lambda: _SlotHolderStrategy(),
            {"acquisition": MeanPrediction()},
            "strategy.acquisition",
            id="acquisition_slot",
        ),
    ),
)
def test_save_preset_refuses_a_child_the_custom_strategy_does_not_reproduce(
    tmp_path: Path,
    strategy_factory,
    child_arguments: dict[str, Any],
    position: str,
) -> None:
    optimizer = driving.Optimizer(
        _problem(), strategy=strategy_factory(), **child_arguments
    )
    destination = tmp_path / "custom_strategy.yaml"
    with pytest.raises(ValidationError) as refused:
        save_preset(optimizer, destination)
    assert position in str(refused.value)
    assert not destination.exists()


def test_save_preset_refuses_deferred_surrogate_a_custom_strategy_does_not_reproduce(
    tmp_path: Path,
) -> None:
    optimizer = driving.Optimizer(
        None,
        strategy=_SlotHolderStrategy(),
        surrogate=RBFSurrogate(GaussianKernel(), alpha=0.123),
    )
    destination = tmp_path / "deferred_custom.yaml"
    with pytest.raises(ValidationError) as refused:
        save_preset(optimizer, destination)
    assert "strategy.surrogate_manager" in str(refused.value)
    assert not destination.exists()


def test_save_preset_round_trips_a_custom_strategy_with_algorithm(
    tmp_path: Path,
) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem,
        strategy=_ConfiguredAlgorithmStrategy(),
        algorithm=_ga_variant(prob_var=0.42),
    )
    path = save_preset(optimizer, tmp_path / "custom_algorithm.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    assert saved["strategy"]["params"]["algorithm"]["params"]["mutation"]["params"][
        "prob_var"
    ] == pytest.approx(0.42)
    reloaded = driving.Optimizer(problem, **load_preset(path))
    runtime = reloaded.create_runtime(seed=1)
    try:
        assert runtime.optimizer.strategy.algorithm.mutation.prob_var == pytest.approx(
            0.42
        )
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("place", "component"),
    (
        ("comparator", "SingleObjectiveComparator"),
        ("strategy", "MeanPrediction"),
    ),
)
def test_a_preset_with_a_component_direction_explains_what_to_do(
    tmp_path: Path, place: str, component: str
) -> None:
    problem = _problem()
    optimizer = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.1, acquisition=MeanPrediction()),
        comparator=SingleObjectiveComparator(),
    )
    path = save_preset(optimizer, tmp_path / "preset.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    assert "direction" not in path.read_text("utf-8")
    target = saved[place]
    if place == "strategy":
        target = saved["strategy"]["params"]["acquisition"]
    assert target["type"].endswith(component)

    target.setdefault("params", {})["direction"] = None
    path.write_text(yaml.safe_dump(saved), "utf-8")
    driving.Optimizer(problem, **load_preset(path))

    target["params"]["direction"] = [-1.0]
    path.write_text(yaml.safe_dump(saved), "utf-8")
    with pytest.raises(
        ValidationError, match=f"{component} does not take a direction.*Problem"
    ):
        driving.Optimizer(problem, **load_preset(path)).create_runtime(seed=0)


def test_saved_preset_keeps_omitted_and_explicit_obj_idx(tmp_path: Path) -> None:
    problem = _problem()
    omitted = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(
            0.2, algorithm=_ga(), acquisition=ProbabilityOfFeasibility(constraint_idx=0)
        ),
    )
    explicit = driving.Optimizer(
        problem,
        strategy=IndividualBasedStrategy(
            0.2,
            algorithm=_ga(),
            acquisition=ProbabilityOfFeasibility(obj_idx=0, constraint_idx=0),
        ),
    )
    omitted_path = save_preset(omitted, tmp_path / "omitted.yaml")
    explicit_path = save_preset(explicit, tmp_path / "explicit.yaml")
    omitted_text = omitted_path.read_text("utf-8")
    explicit_text = explicit_path.read_text("utf-8")
    assert "obj_idx" not in omitted_text
    assert "obj_idx: 0" in explicit_text

    omitted_reloaded = driving.Optimizer(problem, **load_preset(omitted_path))
    explicit_reloaded = driving.Optimizer(problem, **load_preset(explicit_path))
    omitted_again = save_preset(omitted_reloaded, tmp_path / "omitted_again.yaml")
    explicit_again = save_preset(explicit_reloaded, tmp_path / "explicit_again.yaml")
    assert "obj_idx" not in omitted_again.read_text("utf-8")
    assert "obj_idx: 0" in explicit_again.read_text("utf-8")


def test_saved_start_values_exclude_running_shared_values(
    checked_runtime, tmp_path
) -> None:
    optimizer = driving.Optimizer(
        _problem(),
        strategy=_SharedCountingStrategy(n=2),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        shared={"v": 5},
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        assert runtime.optimizer.strategy.shared["v"] > 5
        assert runtime.optimizer._shared_values == {"v": 5}
    assert optimizer._shared_values == {"v": 5}
    spec = to_spec(optimizer)
    assert spec["params"]["shared"] == {"v": 5}
    path = save_preset(optimizer, tmp_path / "running.yaml")
    loaded = driving.Optimizer(**load_preset(path))
    assert loaded._shared_values == {"v": 5}


def test_saved_preset_round_trips_optimizer_subclass_with_shared_values(
    tmp_path: Path,
) -> None:
    optimizer = _SharedSubclassOptimizer(
        "saved",
        shared={
            "v": (1, np.array([2, 3], dtype=np.int16)),
            "z": 1 + 2j,
        },
    )
    rebuilt = build(to_spec(optimizer))
    assert isinstance(rebuilt, _SharedSubclassOptimizer)
    assert rebuilt.label == "saved"
    assert rebuilt._shared_values["v"][1].dtype == np.int16
    assert rebuilt._shared_values["v"][1].tolist() == [2, 3]
    assert rebuilt._shared_values["z"] == 1 + 2j

    path = save_preset(optimizer, tmp_path / "subclass.yaml")
    loaded = load_preset(path)["optimizer"]
    assert isinstance(loaded, _SharedSubclassOptimizer)
    assert loaded.label == "saved"
    assert loaded._shared_values["v"][1].dtype == np.int16
    assert loaded._shared_values["v"][1].tolist() == [2, 3]
    assert loaded._shared_values["z"] == 1 + 2j


def test_saved_preset_round_trips_islands_with_shared_island_values(
    tmp_path: Path,
) -> None:
    problem = _problem()
    island = driving.Optimizer(
        strategy=DirectStrategy(algorithm=_ga()),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
        shared={
            "v": np.array([1, 2], dtype=np.int32),
            "pair": (1, (2.5, 3 + 4j)),
        },
    )
    root = Islands([island], problem=problem, migration_interval=0)
    path = save_preset(root, tmp_path / "islands_shared.yaml")
    loaded = load_preset(path)["optimizer"]
    values = loaded.islands[0]._shared_values
    assert values["v"].dtype == np.int32
    assert values["v"].shape == (2,)
    assert values["v"].tolist() == [1, 2]
    assert type(values["pair"]) is tuple
    assert type(values["pair"][1]) is tuple
    assert values["pair"] == (1, (2.5, 3 + 4j))


@pytest.mark.parametrize(
    "runner",
    [pytest.param(minimize, id="minimize"), pytest.param(maximize, id="maximize")],
)
def test_high_level_runner_passes_saved_shared_values_to_optimizer(
    runner, tmp_path: Path
) -> None:
    optimizer = driving.Optimizer(
        _problem(),
        strategy=_SharedCountingStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        shared={"v": 3},
    )
    path = save_preset(optimizer, tmp_path / "shared.yaml")

    result = runner(_problem(), preset=path, seed=0, verbose=False)

    assert result.fe > 0


def test_shared_preset_reaches_problem_file_experiment_and_optimizer_form(
    tmp_path: Path,
) -> None:
    from saealib.experiment import AlgorithmEntry, ExperimentConfig, TrialSpec

    problem_source = textwrap.dedent(
        """
        import numpy as np
        from saealib import Problem

        problem = Problem(
            func=lambda x: float(np.sum(np.asarray(x) ** 2)),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0, -1.0],
            ub=[1.0, 1.0],
        )
        """
    )
    problem_file = tmp_path / "problem.py"
    problem_file.write_text(problem_source, encoding="utf-8")
    optimizer = driving.Optimizer(
        strategy=_SharedCountingStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        shared={"v": 3},
    )
    preset = save_preset(optimizer, tmp_path / "shared.yaml")

    from_file = driving.Optimizer.from_problem_file(problem_file, preset=preset)
    assert from_file._shared_values == {"v": 3}

    config = ExperimentConfig(
        problems=(problem_file,),
        algorithms=(AlgorithmEntry(name="shared", preset=preset),),
        seeds=(1,),
        output_dir=tmp_path / "out",
    )
    trial = TrialSpec(problem_file, config.algorithms[0], 1)
    assert config.build_optimizer(trial)._shared_values == {"v": 3}

    island = driving.Optimizer(
        strategy=_SharedCountingStrategy(n=1),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        shared={"v": 4},
    )
    root = Islands([island], problem=_problem())
    optimizer_form = save_preset(root, tmp_path / "islands_shared.yaml")
    result = minimize(_problem(), preset=optimizer_form, seed=0, verbose=False)
    assert result.fe > 0


def test_exact_optimizer_and_forwarding_subclass_write_their_held_shared_values(
    tmp_path: Path,
) -> None:
    array = np.array([1, 2], dtype=np.int32)
    optimizer = driving.Optimizer(shared={"v": array})
    array[0] = 9
    rebuilt = build(to_spec(optimizer))
    assert rebuilt._shared_values["v"].tolist() == [1, 2]
    path = save_preset(optimizer, tmp_path / "exact.yaml")
    loaded = driving.Optimizer(**load_preset(path))
    assert loaded._shared_values["v"].tolist() == [1, 2]

    forwarding_array = np.array([3, 4], dtype=np.int32)
    forwarding = _SharedSubclassOptimizer("forwarding", shared={"v": forwarding_array})
    forwarding_array[0] = 9
    rebuilt = build(to_spec(forwarding))
    assert rebuilt.label == "forwarding"
    assert rebuilt._shared_values["v"].tolist() == [3, 4]


def test_unchanged_shared_subclass_writes_construction_values_after_caller_changes(
    tmp_path: Path,
) -> None:
    array = np.array([1, 2], dtype=np.int32)
    pair_array = np.array([4.0], dtype=np.float64)
    shared = {"v": array, "pair": (3, pair_array)}
    optimizer = _SharedSubclassOptimizer("unchanged", shared=shared)
    array[0] = 99
    pair_array[0] = 88.0
    shared["v"] = np.array([7, 8], dtype=np.int32)
    shared["pair"] = (9, np.array([10.0], dtype=np.float64))
    shared["extra"] = "changed"

    rebuilt = build(to_spec(optimizer))
    assert rebuilt._shared_values["v"].tolist() == [1, 2]
    assert rebuilt._shared_values["pair"][1].tolist() == [4.0]
    assert set(rebuilt._shared_values) == {"v", "pair"}

    path = save_preset(optimizer, tmp_path / "unchanged.yaml")
    loaded = load_preset(path)["optimizer"]
    assert loaded._shared_values["v"].tolist() == [1, 2]
    assert loaded._shared_values["pair"][1].tolist() == [4.0]
    assert set(loaded._shared_values) == {"v", "pair"}


@pytest.mark.parametrize(
    "optimizer_factory",
    [
        pytest.param(lambda: driving.Optimizer(), id="optimizer"),
        pytest.param(lambda: driving.Optimizer(shared={"v": 5}), id="optimizer-shared"),
        pytest.param(lambda: _TwiceSharedOptimizer({"v": 2}), id="double"),
        pytest.param(lambda: _DefaultSharedOptimizer(), id="default"),
        pytest.param(lambda: _MergeSharedOptimizer({"v": 2}), id="merge"),
        pytest.param(lambda: _FixedSharedOptimizer({"v": 2}), id="fixed"),
        pytest.param(lambda: _NoArgSharedOptimizer(5), id="no-arg"),
        pytest.param(lambda: _OtherSharedOptimizer(False), id="other"),
        pytest.param(lambda: _ScalarSharedOptimizer(7), id="scalar"),
        pytest.param(
            lambda: _SharedSubclassOptimizer(
                "special",
                shared={
                    "v": (float("nan"), np.array([-0.0], dtype=np.float16)),
                },
            ),
            id="pass-through-special-floats",
        ),
        pytest.param(lambda: _KwargsSharedOptimizer(shared=5), id="kwargs-shared"),
        pytest.param(
            lambda: _OtherDictSharedOptimizer({"bad": [1, 2]}),
            id="other-dict",
        ),
    ],
)
def test_serialized_optimizer_uses_recorded_shared_argument(
    optimizer_factory, tmp_path: Path
) -> None:
    optimizer = optimizer_factory()

    rebuilt = build(to_spec(optimizer))
    _assert_same_shared_values(rebuilt._shared_values, optimizer._shared_values)

    path = save_preset(optimizer, tmp_path / "recorded.yaml")
    loaded = load_preset(path)
    if "optimizer" in loaded:
        loaded_optimizer = loaded["optimizer"]
    else:
        loaded_optimizer = driving.Optimizer(**loaded)
    _assert_same_shared_values(
        loaded_optimizer._shared_values, optimizer._shared_values
    )


def test_shared_argument_for_other_purposes_is_written_as_another_argument() -> None:
    assert to_spec(_OtherSharedOptimizer(False))["params"]["shared"] is False
    assert to_spec(_KwargsSharedOptimizer(shared=5))["params"]["shared"] == 5
    assert to_spec(_OtherDictSharedOptimizer({"bad": [1, 2]}))["params"]["shared"] == {
        "bad": [1, 2]
    }


@pytest.mark.parametrize(
    "optimizer",
    [
        pytest.param(
            lambda: _PoppedSharedOptimizer(
                shared={"v": np.array([1, 2], dtype=np.float32)}
            ),
            id="kwargs-popped",
        ),
        pytest.param(
            lambda: _ArrayConvertingSharedOptimizer(
                {"v": np.array([1, 2], dtype=np.float32), "l": [1, 2]}
            ),
            id="array-converted",
        ),
        pytest.param(lambda: _MarkerDefaultSharedOptimizer(), id="marker-default"),
    ],
)
def test_optimizer_subclass_whose_arguments_do_not_give_back_shared_values_is_refused(
    optimizer, tmp_path: Path
) -> None:
    optimizer = optimizer()
    cls_name = type(optimizer).__name__
    with pytest.raises(ConfigurationError) as refused:
        to_spec(optimizer)
    assert refused.value.code == "shared_values_not_serializable"
    assert cls_name in str(refused.value)

    path = tmp_path / "refused.yaml"
    with pytest.raises(ConfigurationError) as saved:
        save_preset(optimizer, path)
    assert saved.value.code == "shared_values_not_serializable"
    assert cls_name in str(saved.value)
    assert not path.exists()


@pytest.mark.parametrize(
    ("mode", "shared"),
    [
        pytest.param("negate-zero", {"v": 0.0}, id="signed-zero"),
        pytest.param("cast-float", {"v": 1}, id="type"),
        pytest.param(
            "widen-array",
            {"v": np.array([1, 2], dtype=np.float32)},
            id="dtype",
        ),
        pytest.param(
            "reshape-array",
            {"v": np.array([1, 2], dtype=np.float32)},
            id="shape",
        ),
    ],
)
def test_construction_result_comparison_checks_shared_value_type_and_bits(
    mode: str, shared: dict[str, Any], tmp_path: Path
) -> None:
    optimizer = _ReconstructionChangingSharedOptimizer(mode="keep", shared=shared)
    optimizer.mode = mode

    with pytest.raises(ConfigurationError) as refused:
        to_spec(optimizer)
    assert refused.value.code == "shared_values_not_serializable"
    assert "_ReconstructionChangingSharedOptimizer" in str(refused.value)

    path = tmp_path / "comparison.yaml"
    with pytest.raises(ConfigurationError) as saved:
        save_preset(optimizer, path)
    assert saved.value.code == "shared_values_not_serializable"
    assert not path.exists()


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: _DoubledBranchOptimizer({"v": 5}), id="doubled"),
        pytest.param(lambda: _StartBranchOptimizer(5), id="start"),
    ],
)
def test_branch_copy_of_subclass_that_changes_shared_values_is_refused(
    checked_runtime, tmp_path: Path, factory
) -> None:
    template = factory()
    copies: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            copies.append(
                strategy.branch(strategy.template, key="copy", shared={"v": 7})
            )

    caller = Caller(action)
    caller.template = template
    outer = driving.Optimizer(
        _problem(),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    with checked_runtime(outer, seed=0) as runtime:
        for _ in range(5):
            runtime.step()
            if copies:
                break
    assert copies
    copy = copies[0]
    cls_name = type(copy).__name__
    with pytest.raises(ConfigurationError) as refused:
        to_spec(copy)
    assert refused.value.code == "shared_values_not_serializable"
    assert cls_name in str(refused.value)

    path = tmp_path / "branch_refused.yaml"
    with pytest.raises(ConfigurationError) as saved:
        save_preset(copy, path)
    assert saved.value.code == "shared_values_not_serializable"
    assert not path.exists()


def test_saving_constructs_an_optimizer_subclass_once_from_written_data(
    tmp_path: Path,
) -> None:
    strategy = _CountingComponentStrategy("kept")
    optimizer = _CountingSubclassOptimizer(
        strategy=strategy, shared={"v": np.array([1, 2], dtype=np.int16)}
    )
    optimizer_builds = _CountingSubclassOptimizer.builds
    strategy_builds = _CountingComponentStrategy.builds
    saved_strategy = optimizer.strategy
    saved_array = optimizer._shared_values["v"]
    assert saved_strategy._touched == ["built"]

    to_spec(optimizer)
    assert _CountingSubclassOptimizer.builds == optimizer_builds + 1
    assert _CountingComponentStrategy.builds == strategy_builds + 1
    assert saved_strategy._touched == ["built"]
    assert optimizer.strategy is saved_strategy
    assert optimizer._shared_values["v"] is saved_array

    path = save_preset(optimizer, tmp_path / "counted.yaml")
    assert _CountingSubclassOptimizer.builds == optimizer_builds + 2
    assert _CountingComponentStrategy.builds == strategy_builds + 2
    assert saved_strategy._touched == ["built"]
    assert optimizer._shared_values["v"] is saved_array
    loaded = load_preset(path)["optimizer"]
    assert isinstance(loaded, _CountingSubclassOptimizer)
    assert loaded._shared_values["v"].tolist() == [1, 2]


def test_plain_optimizer_is_not_constructed_again_on_saving(
    monkeypatch, tmp_path: Path
) -> None:
    from saealib.component.base import ComponentMeta

    optimizer = driving.Optimizer(
        strategy=DirectStrategy(algorithm=_ga()),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        shared={"v": 1},
    )
    original = ComponentMeta.__call__
    calls: list[type] = []

    def counting(cls, *args, **kwargs):
        calls.append(cls)
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(ComponentMeta, "__call__", counting)
    to_spec(optimizer)
    save_preset(optimizer, tmp_path / "plain.yaml")
    assert [cls for cls in calls if cls is driving.Optimizer] == []


def test_inherited_subclass_is_not_constructed_again_on_saving(tmp_path: Path) -> None:
    optimizer = _InheritedSharedOptimizer(
        strategy=DirectStrategy(algorithm=_ga()),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        shared={"v": 1},
    )
    builds = _InheritedSharedOptimizer.builds
    to_spec(optimizer)
    save_preset(optimizer, tmp_path / "inherited.yaml")
    assert _InheritedSharedOptimizer.builds == builds


def test_optimizer_subclass_without_shared_values_is_not_constructed_on_saving(
    tmp_path: Path,
) -> None:
    optimizer = _CountingNoSharedOptimizer("none")
    builds = _CountingNoSharedOptimizer.builds
    to_spec(optimizer)
    save_preset(optimizer, tmp_path / "no_shared.yaml")
    assert _CountingNoSharedOptimizer.builds == builds


def test_saving_an_optimizer_mid_run_constructs_from_written_data(
    checked_runtime, tmp_path: Path
) -> None:
    optimizer = _CountingRunOptimizer(
        strategy=_SharedCountingStrategy(n=2), shared={"v": 5}
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        for _ in range(4):
            status = runtime.step()
            if runtime.optimizer.strategy.shared["v"] > 5:
                break
        assert status is StepStatus.ADVANCED
        running = runtime.optimizer.strategy.shared["v"]
        assert running > 5
        builds = _CountingRunOptimizer.builds
        spec = to_spec(runtime.optimizer)
        assert _CountingRunOptimizer.builds == builds + 1
        assert runtime.optimizer.strategy.shared["v"] == running
        assert runtime.optimizer._shared_values == {"v": 5}
        assert spec["params"]["shared"] == {"v": 5}

        path = save_preset(runtime.optimizer, tmp_path / "mid_run.yaml")
        assert _CountingRunOptimizer.builds == builds + 2
        assert runtime.optimizer.strategy.shared["v"] == running
        assert runtime.optimizer._shared_values == {"v": 5}
    loaded = load_preset(path)["optimizer"]
    assert loaded._shared_values == {"v": 5}


def test_preset_with_unknown_component_and_shared_values_saves_and_can_be_filled(
    tmp_path: Path,
) -> None:
    class _LocalLabelledStrategy(OptimizationStrategy):
        def __init__(self, label: str = "local") -> None:
            self.label = label

        def propose(self, population, archive, *, limit, comparator=None):
            raise NotImplementedError

        def apply_results(self, results, population, archive, *, comparator=None):
            pass
            return population

    inner = _AttributeReadingSharedOptimizer(
        strategy=_LocalLabelledStrategy("inner"),
        shared={"v": np.array([1, 2], dtype=np.float32)},
    )
    holder = _TemplateHolderStrategy(inner, ratio=0.7)
    optimizer = driving.Optimizer(
        _problem(),
        strategy=holder,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(optimizer, tmp_path / "unknown_shared.yaml")

    messages = [str(item.message) for item in recorded]
    assert any("strategy.template.strategy" in message for message in messages)
    assert any(
        "shared values" in message
        and "not checked" in message
        and "may differ after loading" in message
        and "supply the missing argument with fill" in message
        for message in messages
    )
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    inner_params = saved["strategy"]["params"]["template"]["params"]
    assert inner_params["strategy"] == {"unknown": "_LocalLabelledStrategy"}
    assert inner_params["shared"]["v"]["params"]["dtype"] == "<f4"

    with pytest.raises(ValidationError, match=r"strategy\.template\.strategy"):
        load_preset(path)
    replacement = _LocalLabelledStrategy("filled")
    loaded = load_preset(path, fill={"strategy.template.strategy": replacement})
    template = loaded["strategy"].template
    assert template._shared_values["v"].tolist() == [1, 2]
    assert template.strategy is replacement


def test_user_dictionary_named_unknown_does_not_bypass_shared_value_refusal(
    tmp_path: Path,
) -> None:
    inner = _AttributeReadingSharedOptimizer(
        strategy=_CountingComponentStrategy("ok"), shared={"v": 5}
    )
    inner.strategy = {"unknown": "UserProvided"}

    with pytest.raises(ConfigurationError) as refused:
        to_spec(inner)
    assert refused.value.code == "shared_values_not_serializable"
    assert "_AttributeReadingSharedOptimizer" in str(refused.value)

    path = tmp_path / "user_dictionary.yaml"
    with pytest.raises(ConfigurationError) as saved:
        save_preset(inner, path)
    assert saved.value.code == "shared_values_not_serializable"
    assert not path.exists()


def test_unknown_placeholder_in_another_branch_does_not_bypass_shared_value_refusal(
    tmp_path: Path,
) -> None:
    class _LocalExtraStrategy(OptimizationStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            raise NotImplementedError

        def apply_results(self, results, population, archive, *, comparator=None):
            pass
            return population

    inner = _AttributeReadingSharedOptimizer(
        strategy=_CountingComponentStrategy("ok"), shared={"v": 5}
    )
    inner.strategy = {"unknown": "UserProvided"}
    holder = _TwoPartHolderStrategy(
        extra=_LocalExtraStrategy(), template=inner, ratio=0.5
    )
    optimizer = driving.Optimizer(
        _problem(),
        strategy=holder,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    path = tmp_path / "another_branch.yaml"
    with pytest.raises(ConfigurationError) as saved:
        save_preset(optimizer, path)
    assert saved.value.code == "shared_values_not_serializable"
    assert not path.exists()


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(
            lambda: _TypeNamedParameterSharedOptimizer(shared={"v": 1}),
            id="type",
        ),
        pytest.param(
            lambda: _CallableNamedParameterSharedOptimizer(shared={"v": 1}),
            id="callable",
        ),
    ],
)
def test_parameters_named_type_and_callable_round_trip_shared_values(
    factory, tmp_path: Path
) -> None:
    optimizer = factory()
    spec = to_spec(optimizer)
    rebuilt = build(spec)
    assert type(rebuilt) is type(optimizer)
    assert rebuilt._shared_values == optimizer._shared_values

    path = save_preset(optimizer, tmp_path / "named_parameters.yaml")
    loaded = load_preset(path)["optimizer"]
    assert loaded._shared_values == optimizer._shared_values


def test_quiet_optimizer_check_uses_restored_parameters() -> None:
    optimizer = _QuietSharedOptimizer()
    optimizer.start = 2
    with pytest.raises(ConfigurationError) as refused:
        to_spec(optimizer)
    assert refused.value.code == "shared_values_not_serializable"
    assert "_QuietSharedOptimizer" in str(refused.value)


def test_none_passing_optimizer_writes_recorded_kwargs_shared_value() -> None:
    optimizer = _NonePassingSharedOptimizer(shared=1)
    spec = to_spec(optimizer)
    assert spec["params"]["shared"] == 1


def test_wrapped_dictionary_warning_position_is_a_valid_fill_key(
    tmp_path: Path,
) -> None:
    inner = _WrappedSetExtraSharedOptimizer({"type": "label", "data": {3}})
    holder = _TemplateHolderStrategy(inner, ratio=0.7)
    optimizer = driving.Optimizer(
        _problem(),
        strategy=holder,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(optimizer, tmp_path / "wrapped.yaml")

    messages = [str(item.message) for item in recorded]
    expected_position = 'strategy.template.extra["value"]["data"]'
    assert any(expected_position in message for message in messages)
    assert any(
        "shared values" in message
        and "not checked" in message
        and "may differ after loading" in message
        for message in messages
    )
    loaded = load_preset(path, fill={expected_position: {3}})
    template = loaded["strategy"].template
    assert inner._shared_values == {"v": 3}
    assert template._shared_values == inner._shared_values


def test_root_optimizer_refusal_does_not_suggest_fill_or_write_file(
    tmp_path: Path,
) -> None:
    inner = _SetExtraSharedOptimizer({3})
    path = tmp_path / "root_refused.yaml"
    with pytest.raises(ValidationError) as refused:
        save_preset(inner, path)
    message = str(refused.value)
    assert "Cannot save preset for root optimizer _SetExtraSharedOptimizer" in message
    assert "Cannot write the value at extra (set)" in message
    assert "fill" not in message.lower()
    assert not path.exists()


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            "pending-optimizer",
            id="pending-optimizer",
        ),
        pytest.param("set", id="set"),
    ],
)
def test_unwritable_argument_saves_with_warning_and_gives_values_after_fill(
    case: str, tmp_path: Path
) -> None:
    if case == "pending-optimizer":
        inner = _PendingExtraSharedOptimizer(driving.Optimizer(algorithm=_ga_variant()))
        fill = driving.Optimizer(algorithm=_ga_variant())
        expected = {"v": 1}
        placeholder = {"unknown": "Optimizer"}
    else:
        inner = _SetExtraSharedOptimizer({3})
        fill = {3}
        expected = {"v": 3}
        placeholder = {"unknown": "set"}
    holder = _TemplateHolderStrategy(inner, ratio=0.7)
    optimizer = driving.Optimizer(
        _problem(),
        strategy=holder,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(optimizer, tmp_path / f"{case}.yaml")

    messages = [str(item.message) for item in recorded]
    assert any(
        type(inner).__name__ in message
        and "shared values" in message
        and "not checked" in message
        and "may differ after loading" in message
        and "supply the missing argument with fill" in message
        and "argument that could not be written" in message
        for message in messages
    )
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    inner_params = saved["strategy"]["params"]["template"]["params"]
    assert inner_params["extra"] == placeholder
    loaded = load_preset(path, fill={"strategy.template.extra": fill})
    template = loaded["strategy"].template
    assert inner._shared_values == expected
    assert template._shared_values == inner._shared_values


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_TypedLocalSharedOptimizer, id="typed"),
        pytest.param(_UntypedLocalSharedOptimizer, id="untyped"),
    ],
)
def test_type_dependent_optimizer_with_unknown_component_saves_and_fills(
    factory, tmp_path: Path
) -> None:
    class _LocalStrategy(OptimizationStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            raise NotImplementedError

        def apply_results(self, results, population, archive, *, comparator=None):
            pass
            return population

    inner = factory(_LocalStrategy())
    holder = _TemplateHolderStrategy(inner, ratio=0.7)
    optimizer = driving.Optimizer(
        _problem(),
        strategy=holder,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(optimizer, tmp_path / "type_dependent.yaml")

    messages = [str(item.message) for item in recorded]
    assert any("strategy.template.strategy" in message for message in messages)
    assert any(
        "shared values" in message
        and "not checked" in message
        and "may differ after loading" in message
        and "supply the missing argument with fill" in message
        for message in messages
    )
    loaded = load_preset(path, fill={"strategy.template.strategy": _LocalStrategy()})
    template = loaded["strategy"].template
    assert inner._shared_values == {"v": 0}
    assert template._shared_values == inner._shared_values


def test_doubling_optimizer_with_unknown_component_saves_with_shared_warning(
    tmp_path: Path,
) -> None:
    class _LocalStrategy(OptimizationStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            raise NotImplementedError

        def apply_results(self, results, population, archive, *, comparator=None):
            pass
            return population

    inner = _DoublingUnknownSharedOptimizer(strategy=_LocalStrategy(), shared={"v": 5})
    holder = _TemplateHolderStrategy(inner, ratio=0.7)
    optimizer = driving.Optimizer(
        _problem(),
        strategy=holder,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(optimizer, tmp_path / "doubling_unknown.yaml")

    messages = [str(item.message) for item in recorded]
    assert any(
        "_DoublingUnknownSharedOptimizer" in message
        and "shared values" in message
        and "not checked" in message
        and "may differ after loading" in message
        and "supply the missing argument with fill" in message
        for message in messages
    )
    loaded = load_preset(path, fill={"strategy.template.strategy": _LocalStrategy()})
    assert (
        loaded["strategy"].template._shared_values == inner._shared_values == {"v": 10}
    )


def test_branch_copy_with_start_and_unknown_component_saves_with_shared_warning(
    checked_runtime, tmp_path: Path
) -> None:
    class _LocalComponent(Component):
        pass

    template = _StartExtraComponentOptimizer(
        strategy=DirectStrategy(algorithm=_ga()),
        initializer=RandomInitializer(2, 2),
        termination=max_gen(2),
        start=5,
        extra=_LocalComponent(),
    )
    copies: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            copies.append(
                strategy.branch(strategy.template, key="copy", shared={"v": 7})
            )

    caller = Caller(action)
    caller.template = template
    outer = driving.Optimizer(
        _problem(),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    with checked_runtime(outer, seed=0) as runtime:
        for _ in range(5):
            runtime.step()
            if copies:
                break
    assert copies
    copy = copies[0]
    wrapped = driving.Optimizer(
        _problem(),
        strategy=_TemplateHolderStrategy(copy, ratio=0.7),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        path = save_preset(wrapped, tmp_path / "branch_unknown.yaml")

    messages = [str(item.message) for item in recorded]
    assert any(
        "_StartExtraComponentOptimizer" in message
        and "shared values" in message
        and "not checked" in message
        and "may differ after loading" in message
        and "supply the missing argument with fill" in message
        for message in messages
    )
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    template_params = saved["strategy"]["params"]["template"]["params"]
    assert template_params["extra"] == {"unknown": "_LocalComponent"}


def test_branch_copy_writes_the_shared_values_it_started_from(
    checked_runtime, tmp_path: Path
) -> None:
    template = driving.Optimizer(
        strategy=DirectStrategy(algorithm=_ga()),
        initializer=RandomInitializer(1, 1),
        termination=max_gen(1),
        algorithm=None,
        surrogate=None,
        acquisition=None,
        shared={"v": 5},
    )
    copies: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            copies.append(
                strategy.branch(strategy.template, key="copy", shared={"v": 7})
            )

    caller = Caller(action)
    caller.template = template
    outer = driving.Optimizer(
        _problem(),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    with checked_runtime(outer, seed=0) as runtime:
        for _ in range(5):
            runtime.step()
            if copies:
                break
    assert copies
    copy = copies[0]
    spec = to_spec(copy)
    assert spec["params"]["shared"] == {"v": 7}
    assert build(spec)._shared_values == {"v": 7}

    path = save_preset(copy, tmp_path / "copy.yaml")
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["shared"] == {"v": 7}
    loaded = driving.Optimizer(**load_preset(path))
    assert loaded._shared_values == {"v": 7}


def test_branch_copy_of_subclass_writes_started_shared_values(
    checked_runtime, tmp_path: Path
) -> None:
    template = _SharedSubclassOptimizer("copy", shared={"v": 5})
    copies: list[Any] = []

    def action(strategy: Caller, progress: Any) -> None:
        if progress.step == 1:
            copies.append(
                strategy.branch(strategy.template, key="copy", shared={"v": 7})
            )

    caller = Caller(action)
    caller.template = template
    outer = driving.Optimizer(
        _problem(),
        strategy=caller,
        initializer=RandomInitializer(1, 1),
        termination=max_gen(2),
    )
    with checked_runtime(outer, seed=0) as runtime:
        for _ in range(5):
            runtime.step()
            if copies:
                break
    assert copies
    copy = copies[0]
    spec = to_spec(copy)
    assert spec["params"]["shared"] == {"v": 7}
    assert build(spec)._shared_values == {"v": 7}

    path = save_preset(copy, tmp_path / "subclass_copy.yaml")
    loaded = load_preset(path)["optimizer"]
    assert loaded._shared_values == {"v": 7}


def test_saved_runtime_default_manager_keeps_constraint_fallback(
    tmp_path: Path, checked_runtime: Any
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    model = PerObjectiveSurrogate([RBFSurrogate(GaussianKernel())])
    optimizer = driving.Optimizer(
        constrained,
        surrogate=model,
        initializer=LHSInitializer(4, 4),
        termination=max_fe(8),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        with pytest.warns(RuntimeWarning, match="learning objective values only"):
            runtime.run()
        path = save_preset(runtime.optimizer, tmp_path / "runtime_default.yaml")

    reloaded = driving.Optimizer(constrained, **load_preset(path))
    assert not any(item.code == "check_fit_refused" for item in reloaded.diagnose())
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(reloaded, seed=0) as runtime,
    ):
        result = runtime.run()
        live = runtime.optimizer.strategy.surrogate_manager
        assert getattr(live, "targets", None) == ["f", "g"]
    assert result.fe > 0


def test_saved_default_manager_before_fallback_keeps_constraint_fallback(
    tmp_path: Path, checked_runtime: Any
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    model = PerObjectiveSurrogate([RBFSurrogate(GaussianKernel())])
    optimizer = driving.Optimizer(
        constrained,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=model,
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    path = save_preset(optimizer, tmp_path / "before_fallback.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    manager_spec = saved["strategy"]["params"]["surrogate_manager"]
    assert manager_spec["_registry_stage_metadata"] == {
        "_default_surrogate_manager": True,
        "_default_surrogate_targets": True,
    }
    reloaded = driving.Optimizer(constrained, **load_preset(path))
    assert not any(item.code == "check_fit_refused" for item in reloaded.diagnose())
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(reloaded, seed=0) as runtime,
    ):
        result = runtime.run()
        live = runtime.optimizer.strategy.surrogate_manager
        assert live.targets == ["f", "g"]
    assert result.fe == 24


def test_saved_edited_default_manager_keeps_constraint_fallback(
    tmp_path: Path, checked_runtime: Any
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    model = PerObjectiveSurrogate([RBFSurrogate(GaussianKernel())])
    optimizer = driving.Optimizer(
        constrained,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=model,
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        with pytest.warns(RuntimeWarning, match="learning objective values only"):
            runtime.step()
            runtime.step()
        with pytest.warns(RuntimeWarning, match="rebuilt it and reset"):
            runtime.request(SetParameter("strategy.surrogate_manager.rows", "k", 7))
        runtime.step()
        path = save_preset(runtime.optimizer, tmp_path / "edited_default.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    manager_spec = saved["strategy"]["params"]["surrogate_manager"]
    assert manager_spec["_registry_stage_metadata"] == {
        "_default_surrogate_targets": True
    }
    reloaded = driving.Optimizer(constrained, **load_preset(path))
    assert not any(item.code == "check_fit_refused" for item in reloaded.diagnose())
    with (
        pytest.warns(RuntimeWarning, match="learning objective values only"),
        checked_runtime(reloaded, seed=0) as runtime,
    ):
        result = runtime.run()
        live = runtime.optimizer.strategy.surrogate_manager
        assert live.targets == ["f", "g"]
        assert to_spec(live).get("_registry_stage_metadata") == {
            "_default_surrogate_targets": True
        }
    assert result.fe == 24


def test_edited_saved_targets_remove_constraint_fallback(
    tmp_path: Path, checked_runtime: Any
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    model = PerObjectiveSurrogate([RBFSurrogate(GaussianKernel())])
    optimizer = driving.Optimizer(
        constrained,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=model,
        initializer=LHSInitializer(8, 8, 3),
        termination=max_fe(24),
    )
    path = save_preset(optimizer, tmp_path / "library_targets.yaml")
    modified = yaml.safe_load(path.read_text("utf-8"))
    manager_spec = modified["strategy"]["params"]["surrogate_manager"]
    manager_spec["params"]["targets"] = ["f"]
    modified_path = tmp_path / "written_targets.yaml"
    modified_path.write_text(yaml.safe_dump(modified, sort_keys=False), "utf-8")
    loaded = load_preset(modified_path)
    reloaded = driving.Optimizer(constrained, **loaded)
    warnings = [
        item for item in reloaded.diagnose() if item.code == "constraints_not_learned"
    ]
    assert len(warnings) == 1
    with (
        pytest.warns(RuntimeWarning, match="constraints_not_learned"),
        checked_runtime(reloaded, seed=0) as runtime,
    ):
        result = runtime.run()
        live = runtime.optimizer.strategy.surrogate_manager
        assert live.targets == ["f"]
        assert "_default_surrogate_targets" not in to_spec(live).get(
            "_registry_stage_metadata", {}
        )
    assert result.fe == 24


def test_saved_explicit_manager_keeps_training_set_transform(
    tmp_path: Path, checked_runtime: Any
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    training_set = KNNObjectiveSet(50).with_transform(x=None)
    manager = LocalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        training_set,
    )
    optimizer = driving.Optimizer(
        constrained,
        strategy=IndividualBasedStrategy(0.5, surrogate_manager=manager),
        initializer=LHSInitializer(4, 4),
        termination=max_fe(8),
    )
    path = save_preset(optimizer, tmp_path / "training_transform.yaml")
    saved = yaml.safe_load(path.read_text("utf-8"))
    manager_spec = saved["strategy"]["params"]["surrogate_manager"]
    assert manager_spec["params"]["training_set"]["transform"] == {"x": []}
    reloaded = driving.Optimizer(constrained, **load_preset(path))
    with checked_runtime(reloaded, seed=0) as runtime:
        live = runtime.optimizer.strategy.surrogate_manager
        assert isinstance(live.training_set, KNNObjectiveSet)
        assert live.training_set.n_neighbors == 50
        assert to_spec(live.training_set).get("transform") == {"x": []}
        assert getattr(live, "targets", None) is None
        assert any(
            item.code == "constraints_not_learned"
            for item in runtime.optimizer.diagnose()
        )


def test_changed_nested_manager_setting_drops_default_status(
    tmp_path: Path, checked_runtime: Any
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    optimizer = driving.Optimizer(
        None,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RBFSurrogate(GaussianKernel(), alpha=0.123),
    )
    path = save_preset(optimizer, tmp_path / "nested_setting.yaml")
    loaded = load_preset(path)
    loaded["strategy"].surrogate_manager.training_set.n_neighbors = 7
    reloaded = driving.Optimizer(constrained, **loaded)
    with checked_runtime(reloaded, seed=0) as runtime:
        live = runtime.optimizer.strategy.surrogate_manager
        assert live.training_set.n_neighbors == 7
        assert getattr(live, "targets", None) is None
        assert any(
            item.code == "constraints_not_learned"
            for item in runtime.optimizer.diagnose()
        )


@pytest.mark.parametrize("edit", ("alpha", "kernel"))
def test_edited_surrogate_in_deferred_preset_keeps_default_status(
    tmp_path: Path, edit: str, checked_runtime: Any
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    optimizer = driving.Optimizer(
        None,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RBFSurrogate(GaussianKernel(), alpha=0.123),
    )
    path = save_preset(optimizer, tmp_path / "deferred_surrogate.yaml")
    modified = yaml.safe_load(path.read_text("utf-8"))
    surrogate = modified["strategy"]["params"]["surrogate_manager"]["params"][
        "surrogate"
    ]
    if edit == "alpha":
        surrogate["params"]["alpha"] = 0.456
    else:
        surrogate["params"]["kernel"] = {"type": "CubicKernel", "params": {}}
    modified_path = tmp_path / f"deferred_{edit}.yaml"
    modified_path.write_text(yaml.safe_dump(modified, sort_keys=False), "utf-8")
    loaded = load_preset(modified_path)
    reloaded = driving.Optimizer(constrained, **loaded)
    with checked_runtime(reloaded, seed=1) as runtime:
        live = runtime.optimizer.strategy.surrogate_manager
        assert isinstance(live, LocalSurrogateManager)
        assert live.targets == ["f", "g"]
        if edit == "alpha":
            assert live.surrogate.alpha == pytest.approx(0.456)
        else:
            assert type(live.surrogate.kernel).__name__ == "CubicKernel"
        assert not any(
            item.code == "constraints_not_learned"
            for item in runtime.optimizer.diagnose()
        )


def test_assigning_surrogate_after_preset_load_keeps_default_status(
    tmp_path: Path, checked_runtime: Any
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    optimizer = driving.Optimizer(
        None,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RBFSurrogate(GaussianKernel(), alpha=0.123),
    )
    path = save_preset(optimizer, tmp_path / "deferred_surrogate.yaml")
    loaded = load_preset(path)
    loaded["strategy"].surrogate_manager.surrogate = RBFSurrogate(
        GaussianKernel(), alpha=0.789
    )
    reloaded = driving.Optimizer(constrained, **loaded)
    with checked_runtime(reloaded, seed=1) as runtime:
        live = runtime.optimizer.strategy.surrogate_manager
        assert isinstance(live, LocalSurrogateManager)
        assert live.targets == ["f", "g"]
        assert live.surrogate.alpha == pytest.approx(0.789)
        assert not any(
            item.code == "constraints_not_learned"
            for item in runtime.optimizer.diagnose()
        )


@pytest.mark.parametrize("where", ("manager", "training_set"))
def test_default_manager_with_transform_is_treated_as_explicit(
    tmp_path: Path, where: str, checked_runtime: Any
) -> None:
    constrained = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: float(1.0 - x[0] - x[1]))],
    )
    optimizer = driving.Optimizer(
        None,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RBFSurrogate(GaussianKernel(), alpha=0.123),
    )
    path = save_preset(optimizer, tmp_path / "deferred.yaml")
    loaded = load_preset(path)
    manager = loaded["strategy"].surrogate_manager
    if where == "manager":
        manager.with_transform(x=None)
        expected = to_spec(manager).get("transform")
    else:
        manager.training_set.with_transform(x=None)
        expected = to_spec(manager.training_set).get("transform")
    reloaded = driving.Optimizer(constrained, **loaded)
    with checked_runtime(reloaded, seed=1) as runtime:
        live = runtime.optimizer.strategy.surrogate_manager
        assert getattr(live, "targets", None) is None
        if where == "manager":
            assert to_spec(live).get("transform") == expected
        else:
            assert to_spec(live.training_set).get("transform") == expected
        assert any(
            item.code == "constraints_not_learned"
            for item in runtime.optimizer.diagnose()
        )


def test_deepcopy_and_shallow_copy_default_manager_do_not_share_status(
    tmp_path: Path,
) -> None:
    optimizer = driving.Optimizer(
        None,
        strategy=IndividualBasedStrategy(0.5),
        surrogate=RBFSurrogate(GaussianKernel(), alpha=0.123),
    )
    path = save_preset(optimizer, tmp_path / "deferred.yaml")
    manager = load_preset(path)["strategy"].surrogate_manager
    assert (
        to_spec(manager)["_registry_stage_metadata"]["_default_surrogate_manager"]
        is True
    )

    deep = copy.deepcopy(manager)
    deep.training_set.n_neighbors = 7
    assert (
        to_spec(manager)["_registry_stage_metadata"]["_default_surrogate_manager"]
        is True
    )
    assert "_registry_stage_metadata" not in to_spec(deep)
    assert to_spec(copy.deepcopy(manager))["_registry_stage_metadata"] == {
        "_default_surrogate_manager": True
    }

    shallow = copy.copy(manager)
    shallow.accuracy_evaluator = LOOAccuracyEvaluator()
    assert (
        to_spec(manager)["_registry_stage_metadata"]["_default_surrogate_manager"]
        is True
    )
    assert "_registry_stage_metadata" not in to_spec(shallow)
