"""The controller helpers run on the driven runtime."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.invariants import assert_same_publication
from _support.scripted_evaluators import ScriptedEvaluator
from _support.surrogate_fixtures import FixedAccuracyEvaluator

from saealib import (
    GA,
    ComparatorWorstFallback,
    Controller,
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
    ParameterSchedule,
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
from saealib.controller import SmoothedController
from saealib.exceptions import ConfigurationError
from saealib.execution.driving import StepStatus
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import ArchiveObjectiveSet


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
        accuracy_evaluator=FixedAccuracyEvaluator(0.9),
    )
    primary = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        ArchiveObjectiveSet(),
        accuracy_evaluator=FixedAccuracyEvaluator(0.9),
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
        accuracy_evaluator=FixedAccuracyEvaluator(1.0),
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
        accuracy_evaluator=FixedAccuracyEvaluator(1.0),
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


class _DrawingController(Controller):
    """A controller that draws one number per decision."""

    def __init__(self) -> None:
        self.draws: list[float] = []

    def decide(self, state: Any) -> tuple[Any, ...]:
        del state
        self.draws.append(float(self.rng.random()))
        return ()


class _YieldingDrawingController(Controller):
    """A controller that draws before and after yielding a command."""

    def __init__(self) -> None:
        self.draws: list[float] = []

    def decide(self, state: Any) -> Any:
        del state
        self.draws.append(float(self.rng.random()))
        yield SetParameter("comparator.constraint_rule", "eps_cv", 0.0)
        self.draws.append(float(self.rng.random()))
        yield SetParameter("comparator.constraint_rule", "eps_cv", 0.0)


class _ThreeDrawingController(Controller):
    """A controller that draws three numbers per decision."""

    def __init__(self) -> None:
        self.draws: list[float] = []

    def decide(self, state: Any) -> tuple[Any, ...]:
        del state
        self.draws.extend(float(self.rng.random()) for _ in range(3))
        return ()


class _WrappingController(Controller):
    """A controller that calls a wrapped controller from its decision."""

    def __init__(self, inner: Controller) -> None:
        self.inner = inner
        self.draws: list[float] = []

    def decide(self, state: Any) -> tuple[Any, ...]:
        self.draws.append(float(self.rng.random()))
        self.inner.decide(state)
        self.draws.append(float(self.rng.random()))
        return ()


def test_controllers_draw_the_same_sequence_for_the_same_seed(
    checked_runtime: Any,
) -> None:
    first = _DrawingController()
    with checked_runtime(_direct_optimizer(), seed=5) as runtime:
        runtime.add_controller(first)
        runtime.run()
    second = _DrawingController()
    with checked_runtime(_direct_optimizer(), seed=5) as runtime:
        runtime.add_controller(second)
        runtime.run()

    assert first.draws == second.draws
    assert len(first.draws) > 1
    assert len(set(first.draws)) == len(first.draws)


def test_controllers_draw_a_different_sequence_for_a_different_seed(
    checked_runtime: Any,
) -> None:
    first = _DrawingController()
    with checked_runtime(_direct_optimizer(), seed=5) as runtime:
        runtime.add_controller(first)
        runtime.run()
    second = _DrawingController()
    with checked_runtime(_direct_optimizer(), seed=6) as runtime:
        runtime.add_controller(second)
        runtime.run()

    assert first.draws != second.draws


def test_adding_a_drawing_controller_keeps_the_evaluated_points(
    checked_runtime: Any,
) -> None:
    with checked_runtime(_direct_optimizer(), seed=7) as baseline:
        baseline.run()
        expected = baseline.optimizer.observation
    controller = _DrawingController()
    with checked_runtime(_direct_optimizer(), seed=7) as runtime:
        runtime.add_controller(controller)
        runtime.run()
        actual = runtime.optimizer.observation

    assert controller.draws
    assert_same_publication(expected, actual)


def test_controllers_have_separate_streams_for_their_registration_positions(
    checked_runtime: Any,
) -> None:
    solo = _DrawingController()
    with checked_runtime(_direct_optimizer(), seed=8) as runtime:
        runtime.add_controller(solo)
        runtime.run()
    first, second = _DrawingController(), _DrawingController()
    with checked_runtime(_direct_optimizer(), seed=8) as runtime:
        runtime.add_controller(first)
        runtime.add_controller(second)
        runtime.run()

    assert first.draws == solo.draws
    assert second.draws != first.draws


def test_a_controller_instance_reads_the_stream_of_each_run(
    checked_runtime: Any,
) -> None:
    controller = _DrawingController()
    with checked_runtime(_direct_optimizer(), seed=4) as runtime:
        runtime.add_controller(controller)
        runtime.run()
    first = list(controller.draws)
    controller.draws.clear()
    with checked_runtime(_direct_optimizer(), seed=4) as runtime:
        runtime.add_controller(controller)
        runtime.run()
    second = list(controller.draws)

    assert second == first


def test_a_run_stores_no_random_state_on_the_controller(
    checked_runtime: Any,
) -> None:
    controller = _DrawingController()
    attributes = set(vars(controller))
    with checked_runtime(_direct_optimizer(), seed=4) as runtime:
        runtime.add_controller(controller)
        runtime.run()

    assert set(vars(controller)) == attributes


def test_a_generating_controller_reads_rng_while_its_commands_are_consumed(
    checked_runtime: Any,
) -> None:
    controller = _YieldingDrawingController()
    with checked_runtime(_direct_optimizer(), seed=4) as runtime:
        runtime.add_controller(controller)
        runtime.run()

    assert len(controller.draws) >= 2
    assert len(controller.draws) % 2 == 0
    assert len(set(controller.draws)) == len(controller.draws)


def test_controller_stream_continues_after_a_failed_step(
    checked_runtime: Any,
) -> None:
    evaluator = ScriptedEvaluator()
    controller = _DrawingController()
    with checked_runtime(_direct_optimizer(), seed=7, evaluator=evaluator) as runtime:
        runtime.add_controller(controller)
        assert runtime.step() is StepStatus.ADVANCED
        evaluator.fail_submit = RuntimeError("the backend refused")
        with pytest.raises(RuntimeError, match="the backend refused"):
            runtime.step()
        runtime.run()
        observed = list(controller.draws)
    baseline = _DrawingController()
    with checked_runtime(_direct_optimizer(), seed=7) as runtime:
        runtime.add_controller(baseline)
        runtime.run()
        expected = list(baseline.draws)

    assert observed == expected
    assert len(observed) > 1
    assert len(set(observed)) == len(observed)


def test_a_controller_called_from_decide_draws_from_the_callers_stream(
    checked_runtime: Any,
) -> None:
    reference = _ThreeDrawingController()
    with checked_runtime(_direct_optimizer(), seed=5) as runtime:
        runtime.add_controller(reference)
        runtime.run()
    first_inner = _DrawingController()
    first_outer = _WrappingController(first_inner)
    with checked_runtime(_direct_optimizer(), seed=5) as runtime:
        runtime.add_controller(first_outer)
        runtime.run()
    second_inner = _DrawingController()
    second_outer = _WrappingController(second_inner)
    with checked_runtime(_direct_optimizer(), seed=5) as runtime:
        runtime.add_controller(second_outer)
        runtime.run()

    assert first_outer.draws == second_outer.draws
    assert first_inner.draws == second_inner.draws
    expected: list[float] = []
    for before, inner, after in zip(
        first_outer.draws[::2],
        first_inner.draws,
        first_outer.draws[1::2],
        strict=True,
    ):
        expected.extend((before, inner, after))
    assert expected == reference.draws


def test_controller_rng_is_unavailable_outside_decide(checked_runtime: Any) -> None:
    controller = _DrawingController()
    with pytest.raises(ConfigurationError) as outside_before:
        _ = controller.rng
    with checked_runtime(_direct_optimizer(), seed=4) as runtime:
        runtime.add_controller(controller)
        runtime.run()
    with pytest.raises(ConfigurationError) as outside_after:
        _ = controller.rng

    assert outside_before.value.code == "component_unbound"
    assert outside_after.value.code == "component_unbound"


def test_assigning_controller_rng_is_refused() -> None:
    controller = _DrawingController()

    with pytest.raises(ConfigurationError) as raised:
        controller.rng = object()

    assert raised.value.code == "reserved_attribute"


def test_defining_rng_on_a_controller_class_is_refused() -> None:
    with pytest.raises(ConfigurationError) as raised:

        class _Defining(Controller):
            rng = object()

    assert raised.value.code == "reserved_attribute"


def test_a_controller_class_that_gets_rng_from_a_mixin_is_refused() -> None:
    class _RngMixin:
        rng = object()

    with pytest.raises(ConfigurationError) as raised:

        class _Mixed(_RngMixin, Controller):
            def decide(self, state: Any) -> tuple[Any, ...]:
                del state
                return ()

    assert raised.value.code == "reserved_attribute"


def test_a_plain_controller_without_the_base_class_keeps_working(
    checked_runtime: Any,
) -> None:
    class _Plain:
        def __init__(self) -> None:
            self.calls = 0

        def decide(self, state: Any) -> tuple[Any, ...]:
            del state
            self.calls += 1
            return ()

    controller = _Plain()
    with checked_runtime(_direct_optimizer(), seed=4) as runtime:
        runtime.add_controller(controller)
        runtime.run()

    assert "rng" not in vars(controller)
    assert controller.calls > 0


def test_parameter_schedule_resizes_the_population_during_a_run(
    checked_runtime,
) -> None:
    algorithm = GA(
        CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
        population_size=4,
    )
    optimizer = Optimizer(
        _problem(),
        strategy=DirectStrategy(algorithm=algorithm),
        initializer=LHSInitializer(5, 4),
        termination=max_gen(5),
    )
    sizes: list[int] = []
    with checked_runtime(optimizer, seed=23) as runtime:
        runtime.add_controller(
            ParameterSchedule(
                "strategy.algorithm",
                "population_size",
                lambda ratio: 4 if ratio < 0.5 else 2,
                max_fe=16,
            )
        )
        for _ in range(4):
            runtime.step()
            sizes.append(len(runtime.optimizer.observation.population))
    assert sizes[-1] == 2
    assert 2 in sizes
