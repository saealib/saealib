"""The documented switcher examples rebuilt with controllers.

Each test keeps the loop the documentation shows as the oracle and runs the
same decision as a controller registered on a runtime.  Both runs are compared
by what the run had bound at each yield, not by reading the helper.  A loop
applies its choice at the next commit point, so a controller's bound value at
one yield is the loop's choice at the yield before it.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from saealib import (
    GA,
    ComparatorWorstFallback,
    CrossoverBLXAlpha,
    EvaluateAll,
    GenerationBasedStrategy,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    KFoldAccuracyEvaluator,
    LHSInitializer,
    MeanPrediction,
    MixedFeedback,
    MutationUniform,
    Optimizer,
    PreSelectionStrategy,
    Problem,
    RatioEvaluation,
    ReplaceComponent,
    SequentialSelection,
    SetParameter,
    SklearnGPRSurrogate,
    ThresholdController,
    TruncationSelection,
    max_fe,
    max_gen,
)
from saealib.callback import ConfigurationCommittedEvent
from saealib.controllers import SmoothedController
from saealib.surrogate import ArchiveObjectiveSet
from saealib.surrogate.switching import (
    GenCtrlSwitcher,
    ManagerSwitcher,
    StrategySwitcher,
)


def _sphere(x: Any) -> float:
    return float(np.sum(np.asarray(x, dtype=float) ** 2))


def _problem() -> Problem:
    return Problem(
        func=_sphere,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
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


def _ib(manager: Any) -> IndividualBasedStrategy:
    return IndividualBasedStrategy(0.1, **_children(manager))


def _gb(manager: Any, *, gen_ctrl: int = 1) -> GenerationBasedStrategy:
    children = _children(manager)
    children["evaluation_planner"] = EvaluateAll()
    return GenerationBasedStrategy(gen_ctrl, **children)


def _ps(manager: Any) -> PreSelectionStrategy:
    return PreSelectionStrategy(8, 4, **_children(manager))


def _optimizer(termination: Any, strategy: Any, *, design_seed: int = 0) -> Optimizer:
    return Optimizer(
        _problem(),
        strategy=strategy,
        initializer=LHSInitializer(6, 4, design_seed),
        termination=termination,
    )


def _manager_pair() -> tuple[Any, Any]:
    evaluator = KFoldAccuracyEvaluator(n_splits=2)
    primary = GlobalSurrogateManager(
        SklearnGPRSurrogate(), ArchiveObjectiveSet(), accuracy_evaluator=evaluator
    )
    fallback = GlobalSurrogateManager(SklearnGPRSurrogate(), ArchiveObjectiveSet())
    return primary, fallback


def _accuracy(state: Any) -> Any:
    return state.surrogate_accuracy.get("strategy.surrogate_manager")


def _kind_name(value: Any) -> str:
    name = type(value).__name__
    if name.startswith("_"):
        name = name[1:]
    if name.endswith("Component"):
        name = name[: -len("Component")]
    return name


def _assert_shifted(in_effect: list[Any], applied: list[Any], initial: Any) -> None:
    """The loop's last choice has no step left to affect."""
    assert in_effect[0] is initial or in_effect[0] == initial
    assert in_effect[1:] == applied[:-1]


def _run_oracle(optimizer: Optimizer, decide: Any) -> tuple[list[Any], list[Any]]:
    runtime = optimizer.create_runtime(seed=0)
    applied: list[Any] = []
    states: list[Any] = []
    try:
        for state in runtime.iterate():
            states.append(state)
            record, command = decide(state)
            applied.append(record)
            if command is not None:
                runtime.request(command)
    finally:
        runtime.close()
    return applied, states


def _run_controller(
    optimizer: Optimizer,
    controller: Any,
    inspect: Any,
) -> tuple[list[Any], list[Any]]:
    runtime = optimizer.create_runtime(seed=0)
    runtime.add_controller(controller)
    records: list[Any] = []
    states: list[Any] = []
    try:
        for state in runtime.iterate():
            states.append(state)
            records.append(inspect(runtime.optimizer))
    finally:
        runtime.close()
    return records, states


@pytest.mark.filterwarnings("ignore:ManagerSwitcher is deprecated:DeprecationWarning")
def test_the_manager_switcher_example_runs_as_a_threshold_controller() -> None:
    primary, fallback = _manager_pair()
    switcher = ManagerSwitcher(primary, fallback)

    def decide(state: Any) -> tuple[int, Any]:
        chosen = switcher.switch(_accuracy(state))
        return (
            0 if chosen is primary else 1,
            ReplaceComponent("strategy.surrogate_manager", chosen),
        )

    applied, loop_states = _run_oracle(_optimizer(max_fe(30), _ib(primary)), decide)

    controller_primary, controller_fallback = _manager_pair()
    in_effect, run_states = _run_controller(
        _optimizer(max_fe(30), _ib(controller_primary)),
        ThresholdController(
            position="strategy.surrogate_manager",
            levels=[(0.0, controller_fallback), (0.5, controller_primary)],
        ),
        lambda root: (
            0 if root.strategy.surrogate_manager.accuracy_evaluator is not None else 1
        ),
    )

    _assert_shifted(in_effect, applied, 0)
    assert len(run_states) == len(loop_states)
    assert (run_states[-1].fe, run_states[-1].gen) == (
        loop_states[-1].fe,
        loop_states[-1].gen,
    )


def test_the_strategy_switcher_example_runs_as_a_threshold_controller() -> None:
    primary, _ = _manager_pair()
    ps_strategy = _ps(primary)
    ib_strategy = _ib(primary)
    switcher = StrategySwitcher(primary=ps_strategy, fallback=ib_strategy)

    def decide(state: Any) -> tuple[str, Any]:
        chosen = switcher.switch(_accuracy(state))
        return (
            _kind_name(chosen),
            ReplaceComponent("strategy", chosen),
        )

    applied, loop_states = _run_oracle(_optimizer(max_fe(30), ib_strategy), decide)

    controller_primary, _ = _manager_pair()
    controller_ps = _ps(controller_primary)
    controller_ib = _ib(controller_primary)
    in_effect, run_states = _run_controller(
        _optimizer(max_fe(30), controller_ib),
        ThresholdController(
            position="strategy",
            levels=[(0.0, controller_ib), (0.56, controller_ps)],
        ),
        lambda root: _kind_name(root.strategy),
    )

    _assert_shifted(in_effect, applied, _kind_name(controller_ib))
    assert set(in_effect) == {"IndividualBasedStrategy", "PreSelectionStrategy"}
    assert len(run_states) == len(loop_states)
    assert (run_states[-1].fe, run_states[-1].gen) == (
        loop_states[-1].fe,
        loop_states[-1].gen,
    )


def test_the_three_way_switcher_example_runs_as_a_threshold_controller() -> None:
    # This initial design is ranked perfectly once, which the third level requires.
    design_seed = 9
    primary, _ = _manager_pair()
    ps_strategy = _ps(primary)
    ib_strategy = _ib(primary)
    gb_strategy = _gb(primary)
    switcher = StrategySwitcher(
        primary=ps_strategy,
        fallback=ib_strategy,
        mid=gb_strategy,
        threshold=0.57,
        mid_threshold=1.0,
    )

    def decide(state: Any) -> tuple[str, Any]:
        chosen = switcher.switch(_accuracy(state))
        return (
            _kind_name(chosen),
            ReplaceComponent("strategy", chosen),
        )

    applied, loop_states = _run_oracle(
        _optimizer(max_fe(30), ib_strategy, design_seed=design_seed), decide
    )

    controller_primary, _ = _manager_pair()
    controller_ps = _ps(controller_primary)
    controller_ib = _ib(controller_primary)
    controller_gb = _gb(controller_primary)
    in_effect, run_states = _run_controller(
        _optimizer(max_fe(30), controller_ib, design_seed=design_seed),
        ThresholdController(
            position="strategy",
            levels=[
                (0.0, controller_ib),
                (0.57, controller_gb),
                (1.0, controller_ps),
            ],
        ),
        lambda root: _kind_name(root.strategy),
    )

    _assert_shifted(in_effect, applied, _kind_name(controller_ib))
    assert set(in_effect) == {
        "IndividualBasedStrategy",
        "GenerationBasedStrategy",
        "PreSelectionStrategy",
    }
    assert len(run_states) == len(loop_states)
    assert (run_states[-1].fe, run_states[-1].gen) == (
        loop_states[-1].fe,
        loop_states[-1].gen,
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.filterwarnings("ignore:GenCtrlSwitcher is deprecated:DeprecationWarning")
def test_the_gen_ctrl_example_runs_as_a_smoothed_controller(
    asynchronous: bool,
) -> None:
    from saealib import AsyncEvaluator, SerialEvaluator

    switcher = GenCtrlSwitcher(gm_max=5, gm_min=0)
    switcher.smoothed_error = 0.5

    def evaluator() -> Any:
        return AsyncEvaluator(SerialEvaluator()) if asynchronous else None

    primary, _ = _manager_pair()
    oracle = _optimizer(max_gen(6), _gb(primary, gen_ctrl=0))
    runtime = oracle.create_runtime(seed=0, evaluator=evaluator())
    applied: list[int] = []
    try:
        for state in runtime.iterate():
            value = switcher.switch(_accuracy(state))
            applied.append(value)
            runtime.request(SetParameter("strategy", "gen_ctrl", value))
    finally:
        runtime.close()

    controller_primary, _ = _manager_pair()
    controller = _optimizer(max_gen(6), _gb(controller_primary, gen_ctrl=0))
    runtime = controller.create_runtime(seed=0, evaluator=evaluator())
    runtime.add_controller(SmoothedController(gm_max=5, gm_min=0))
    committed: list[int] = []
    runtime.callbacks.register(
        ConfigurationCommittedEvent, lambda event: committed.append(event.version)
    )
    in_effect: list[int] = []
    versions: list[int] = []
    try:
        for _state in runtime.iterate():
            in_effect.append(int(cast(Any, runtime.optimizer.strategy).gen_ctrl))
            versions.append(runtime._runtime.configuration_version)
    finally:
        runtime.close()

    assert len(in_effect) == len(applied)
    assert in_effect[0] == 0
    assert in_effect[1:] == applied[:-1]
    assert all(0 <= value <= 5 for value in (*in_effect, *applied))
    assert all(version == 0 for version in versions)
    assert committed == []
