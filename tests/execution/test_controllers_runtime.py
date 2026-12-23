"""The controller helpers run on the driven runtime."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from saealib import (
    GA,
    ComparatorWorstFallback,
    CrossoverBLXAlpha,
    DirectStrategy,
    EpsilonSchedule,
    EvaluateAll,
    FixedSchedule,
    GenerationBasedStrategy,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    KNNObjectiveSet,
    LHSInitializer,
    LocalSurrogateManager,
    MeanPrediction,
    MixedFeedback,
    MutationUniform,
    Optimizer,
    Problem,
    RatioEvaluation,
    RBFSurrogate,
    ReplaceComponent,
    SequentialSelection,
    SetParameter,
    StagnationController,
    ThresholdController,
    TrueOnlyFeedback,
    TruncationSelection,
    linear_epsilon_schedule,
    max_gen,
)
from saealib.callback import GenerationStartEvent
from saealib.controllers import SmoothedController
from saealib.surrogate import ArchiveObjectiveSet
from saealib.surrogate.accuracy import AccuracyEvaluator, SurrogateAccuracy
from saealib.surrogate.rbf_kernels import GaussianKernel


class _KnownAccuracy(AccuracyEvaluator):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def evaluate(self, surrogate: Any, train_x: Any, train_y: Any) -> SurrogateAccuracy:
        del surrogate, train_y
        return SurrogateAccuracy(
            metrics={"spearman": float(self.value)}, n_samples=len(train_x)
        )


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-4.0, -4.0],
        ub=[4.0, 4.0],
        constraints=[],
    )


def _ga() -> GA:
    return GA(
        crossover=CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        mutation=MutationUniform(prob_var=0.1),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def _children(manager: Any) -> dict[str, Any]:
    return {
        "algorithm": _ga(),
        "surrogate_manager": manager,
        "acquisition": MeanPrediction(),
        "evaluation_planner": RatioEvaluation(0.1, sanitize_nonfinite=True),
        "feedback_builder": ComparatorWorstFallback(MixedFeedback()),
    }


def _direct_optimizer() -> Optimizer:
    return Optimizer(
        _problem(),
        strategy=DirectStrategy(
            algorithm=_ga(),
            evaluation_planner=EvaluateAll(),
            feedback_builder=TrueOnlyFeedback(),
        ),
        initializer=LHSInitializer(4, 2),
        termination=max_gen(4),
    )


def test_fixed_schedule_writes_a_parameter_on_the_driven_runtime() -> None:
    runtime = _direct_optimizer().create_runtime(seed=1)
    runtime.add_controller(
        FixedSchedule({1: [SetParameter("comparator.constraint_rule", "eps_cv", 0.25)]})
    )
    try:
        runtime.run()
        epsilon = runtime.optimizer.comparator.constraint_rule.eps_cv
    finally:
        runtime.close()

    assert epsilon == pytest.approx(0.25)


def test_threshold_controller_reads_the_default_source_on_a_default_ib_run() -> None:
    fallback = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
    )
    primary = LocalSurrogateManager(RBFSurrogate(GaussianKernel()), KNNObjectiveSet(3))
    runtime = Optimizer(_problem(), termination=max_gen(2)).create_runtime(seed=1)
    seen: list[dict[str, Any]] = []

    class Observer:
        def decide(self, state: Any) -> list[Any]:
            seen.append(dict(state.surrogate_accuracy))
            return []

    runtime.add_controller(Observer())
    runtime.add_controller(
        ThresholdController(
            position="strategy.surrogate_manager",
            levels=[(0.0, fallback), (0.5, primary)],
        )
    )
    try:
        runtime.run()
        manager_type = type(runtime.optimizer.strategy.surrogate_manager)
    finally:
        runtime.close()

    assert seen
    assert all(
        set(entry) == {"strategy.surrogate_manager"}
        and entry["strategy.surrogate_manager"] is None
        for entry in seen
    )
    assert manager_type is GlobalSurrogateManager


def test_threshold_controller_switches_on_the_observed_accuracy() -> None:
    fallback = LocalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        KNNObjectiveSet(3),
        accuracy_evaluator=_KnownAccuracy(0.9),
    )
    primary = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        ArchiveObjectiveSet(),
        accuracy_evaluator=_KnownAccuracy(0.9),
    )
    optimizer = Optimizer(
        _problem(),
        strategy=IndividualBasedStrategy(0.5, **_children(fallback)),
        initializer=LHSInitializer(4, 2),
        termination=max_gen(3),
    )
    runtime = optimizer.create_runtime(seed=1)
    seen: list[Any] = []
    runtime.add_controller(
        type(
            "_Observer",
            (),
            {
                "decide": lambda self, state: seen.append(
                    state.surrogate_accuracy.get("strategy.surrogate_manager")
                )
                or []
            },
        )()
    )
    runtime.add_controller(
        ThresholdController(
            position="strategy.surrogate_manager",
            levels=[(0.0, fallback), (0.5, primary)],
        )
    )
    try:
        runtime.run()
        manager_type = type(runtime.optimizer.strategy.surrogate_manager)
    finally:
        runtime.close()

    assert any(
        accuracy is not None and accuracy.metrics["spearman"] == pytest.approx(0.9)
        for accuracy in seen
    )
    assert manager_type is GlobalSurrogateManager


def test_smoothed_controller_retunes_gen_ctrl_on_the_driven_runtime() -> None:
    primary = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        ArchiveObjectiveSet(),
        accuracy_evaluator=_KnownAccuracy(1.0),
    )
    gb_children = _children(primary)
    gb_children["evaluation_planner"] = EvaluateAll()
    optimizer = Optimizer(
        _problem(),
        strategy=GenerationBasedStrategy(1, **gb_children),
        initializer=LHSInitializer(4, 2),
        termination=max_gen(2),
    )
    runtime = optimizer.create_runtime(seed=1)
    controller = SmoothedController(gm_max=5, gm_min=0, update_rate=0.5)
    runtime.add_controller(controller)
    try:
        runtime.run()
        gen_ctrl = runtime.optimizer.strategy.gen_ctrl
    finally:
        runtime.close()

    assert gen_ctrl == 4
    assert controller.smoothed_error == pytest.approx(0.25)


def test_stagnation_controller_fires_on_the_driven_runtime() -> None:
    runtime = _direct_optimizer().create_runtime(seed=1)
    controller = StagnationController(
        patience=2,
        commands=[SetParameter("comparator.constraint_rule", "eps_cv", 0.25)],
        measure=lambda state: 1.0,
    )
    runtime.add_controller(controller)
    try:
        runtime.run()
        epsilon = runtime.optimizer.comparator.constraint_rule.eps_cv
    finally:
        runtime.close()

    assert epsilon == pytest.approx(0.25)
    assert controller.best == pytest.approx(1.0)
    assert controller.last_improvement_step == 4


def test_epsilon_schedule_runs_on_the_driven_runtime() -> None:
    schedule = linear_epsilon_schedule(eps0=0.4, n_gen=5)
    runtime = _direct_optimizer().create_runtime(seed=1)
    seen: list[tuple[int, float]] = []
    runtime.callbacks.register(
        GenerationStartEvent,
        lambda event: seen.append(
            (event.ctx.gen, float(event.ctx.comparator.constraint_rule.eps_cv))
        ),
    )
    runtime.add_controller(EpsilonSchedule(schedule))
    try:
        final = runtime.run()
        epsilon = runtime.optimizer.comparator.constraint_rule.eps_cv
    finally:
        runtime.close()

    assert seen
    assert all(epsilon == pytest.approx(float(schedule(gen))) for gen, epsilon in seen)
    assert epsilon == pytest.approx(float(schedule(final.gen)))


def test_smoothed_controller_writes_to_a_replacement_strategy_in_one_commit() -> None:
    primary = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        ArchiveObjectiveSet(),
        accuracy_evaluator=_KnownAccuracy(1.0),
    )
    gb_children = _children(primary)
    gb_children["evaluation_planner"] = EvaluateAll()
    optimizer = Optimizer(
        _problem(),
        strategy=GenerationBasedStrategy(1, **gb_children),
        initializer=LHSInitializer(4, 2),
        termination=max_gen(3),
    )
    runtime = optimizer.create_runtime(seed=1, on_rejection="stop")
    runtime.add_controller(SmoothedController(gm_max=5, gm_min=0, update_rate=0.5))
    try:
        assert runtime.step().value == "advanced"
        before = runtime.optimizer.strategy
        replacement_children = _children(primary)
        replacement_children["evaluation_planner"] = EvaluateAll()
        runtime.request(
            ReplaceComponent(
                "strategy", GenerationBasedStrategy(1, **replacement_children)
            )
        )
        assert runtime.step().value == "advanced"
        after = runtime.optimizer.strategy
        assert after is not before
        assert after.gen_ctrl == 2
    finally:
        runtime.close()
