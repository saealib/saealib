"""Writes to default and explicit evaluation-planner parameters."""

from __future__ import annotations

import numpy as np
import pytest

from saealib import (
    GA,
    CrossoverBLXAlpha,
    GlobalSurrogateManager,
    IndividualBasedStrategy,
    MeanPrediction,
    MutationUniform,
    Optimizer,
    PreSelectionStrategy,
    Problem,
    RandomInitializer,
    RBFSurrogate,
    SequentialSelection,
    SetParameter,
    TruncationSelection,
    max_gen,
)
from saealib.exceptions import ConfigurationError
from saealib.execution.driving import StepStatus
from saealib.planning import RatioEvaluation, TopKEvaluation
from saealib.surrogate.rbf_kernels import GaussianKernel


def _problem(*, hard_max_fe: int | None = None) -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        hard_max_fe=hard_max_fe,
    )


def _algorithm() -> GA:
    return GA(
        crossover=CrossoverBLXAlpha(prob=1.0, alpha=0.4),
        mutation=MutationUniform(prob_var=0.2),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def _manager() -> GlobalSurrogateManager:
    return GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))


def _optimizer(strategy, *, hard_max_fe: int | None = None) -> Optimizer:
    return Optimizer(
        problem=_problem(hard_max_fe=hard_max_fe),
        strategy=strategy,
        initializer=RandomInitializer(6, 6),
        termination=max_gen(4),
    )


def _archive_size(runtime) -> int:
    return len(runtime.optimizer.observation.archive)


@pytest.mark.parametrize("path", ("pending", "request"))
def test_default_individual_based_ratio_write_is_refused(
    checked_runtime, path: str
) -> None:
    strategy = IndividualBasedStrategy(
        0.5,
        algorithm=_algorithm(),
        surrogate_manager=_manager(),
        acquisition=MeanPrediction(),
    )
    with checked_runtime(_optimizer(strategy), seed=41) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        baseline = _archive_size(runtime)
        planner = runtime.optimizer.strategy.evaluation_planner
        with pytest.raises(ConfigurationError) as refused:
            if path == "pending":
                planner.pending.ratio = 1.0
            else:
                runtime.request(
                    SetParameter("strategy.evaluation_planner", "ratio", 1.0)
                )
        assert refused.value.code == "parameter_change_refused"
        assert "strategy.evaluation_planner" in str(refused.value)
        assert "evaluation_ratio" in str(refused.value)
        assert planner.ratio == 0.5
        assert planner.pending.ratio == 0.5
        runtime.optimizer.strategy.pending.evaluation_ratio = 1.0
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimizer.strategy.evaluation_ratio == 1.0
        assert _archive_size(runtime) > baseline + 1
        assert runtime.optimizer.strategy.evaluation_planner.ratio == 0.5


@pytest.mark.parametrize("path", ("pending", "request"))
def test_default_pre_selection_k_write_is_refused(checked_runtime, path: str) -> None:
    strategy = PreSelectionStrategy(
        6,
        3,
        algorithm=_algorithm(),
        surrogate_manager=_manager(),
        acquisition=MeanPrediction(),
    )
    with checked_runtime(_optimizer(strategy), seed=41) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        baseline = _archive_size(runtime)
        planner = runtime.optimizer.strategy.evaluation_planner
        with pytest.raises(ConfigurationError) as refused:
            if path == "pending":
                planner.pending.k = 5
            else:
                runtime.request(SetParameter("strategy.evaluation_planner", "k", 5))
        assert refused.value.code == "parameter_change_refused"
        assert "strategy.evaluation_planner" in str(refused.value)
        assert "n_select" in str(refused.value)
        assert planner.k == 3
        assert planner.pending.k == 3
        runtime.optimizer.strategy.pending.n_select = 5
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimizer.strategy.n_select == 5
        assert _archive_size(runtime) > baseline + 1
        assert runtime.optimizer.strategy.evaluation_planner.k == 3


@pytest.mark.parametrize("path", ("pending", "request"))
def test_explicit_ratio_planner_keeps_its_own_value(checked_runtime, path: str) -> None:
    planner = RatioEvaluation(0.2, sanitize_nonfinite=True)
    strategy = IndividualBasedStrategy(
        0.5,
        algorithm=_algorithm(),
        surrogate_manager=_manager(),
        acquisition=MeanPrediction(),
        evaluation_planner=planner,
    )
    with checked_runtime(_optimizer(strategy), seed=41) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        before_write = _archive_size(runtime)
        active = runtime.optimizer.strategy.evaluation_planner
        if path == "pending":
            active.pending.ratio = 0.5
        else:
            runtime.request(SetParameter("strategy.evaluation_planner", "ratio", 0.5))
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt = runtime.optimizer.strategy.evaluation_planner
        assert rebuilt is not active
        assert rebuilt.ratio == 0.5
        assert _archive_size(runtime) > before_write + 1


@pytest.mark.parametrize("path", ("pending", "request"))
def test_explicit_top_k_planner_keeps_its_own_value(checked_runtime, path: str) -> None:
    planner = TopKEvaluation(1, sanitize_nonfinite=True)
    strategy = PreSelectionStrategy(
        6,
        3,
        algorithm=_algorithm(),
        surrogate_manager=_manager(),
        acquisition=MeanPrediction(),
        evaluation_planner=planner,
    )
    with checked_runtime(_optimizer(strategy), seed=41) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        before_write = _archive_size(runtime)
        active = runtime.optimizer.strategy.evaluation_planner
        if path == "pending":
            active.pending.k = 3
        else:
            runtime.request(SetParameter("strategy.evaluation_planner", "k", 3))
        assert runtime.step() is StepStatus.ADVANCED
        rebuilt = runtime.optimizer.strategy.evaluation_planner
        assert rebuilt is not active
        assert rebuilt.k == 3
        assert _archive_size(runtime) > before_write + 1


def test_explicit_planner_keeps_the_remaining_budget_limit(checked_runtime) -> None:
    planner = TopKEvaluation(3, sanitize_nonfinite=True)
    strategy = PreSelectionStrategy(
        6,
        3,
        algorithm=_algorithm(),
        surrogate_manager=_manager(),
        acquisition=MeanPrediction(),
        evaluation_planner=planner,
    )
    with checked_runtime(_optimizer(strategy, hard_max_fe=7), seed=41) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.optimizer.observation.fe == 7
        while runtime.step() is not StepStatus.FINISHED:
            pass
        assert runtime.optimizer.observation.finish_reason == "hard_max_fe"
