"""Public Optimizer and minimize/maximize run on the driven runtime."""

from __future__ import annotations

import inspect
import logging
from typing import Any

import numpy as np
import pytest

import saealib
import saealib._defaults
from saealib import (
    GA,
    PSO,
    CrossoverBLXAlpha,
    DirectStrategy,
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    LHSInitializer,
    LocalSurrogateManager,
    MutationUniform,
    Optimizer,
    Problem,
    RBFSurrogate,
    Result,
    SequentialSelection,
    TruncationSelection,
    max_fe,
    max_gen,
    minimize,
)
from saealib.acquisition.mean import MeanPrediction
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ValidationError
from saealib.execution.driving import Optimizer as DrivenOptimizer
from saealib.execution.observation import OptimizationState as DrivenObservation
from saealib.surrogate.rbf_kernels import GaussianKernel


def _problem(dim: int = 3, n_obj: int = 1) -> Problem:
    def func(x: Any) -> Any:
        values = np.asarray(x, dtype=float)
        if n_obj == 1:
            return float(np.sum(values**2))
        return np.array([np.sum(values**2), np.sum((values - 0.5) ** 2)])

    return Problem(
        func=func,
        dim=dim,
        n_obj=n_obj,
        direction=np.full(n_obj, -1.0),
        lb=[-5.0] * dim,
        ub=[5.0] * dim,
    )


def _ga() -> GA:
    return GA(
        crossover=CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        mutation=MutationUniform(prob_var=0.3),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def _prepared_strategy(strategy: Any) -> Any:
    optimizer = Optimizer(
        _problem(dim=2),
        strategy=strategy,
        initializer=LHSInitializer(10, 4),
        termination=max_fe(5),
    )
    runtime = optimizer.create_runtime(seed=1)
    try:
        return runtime.optimizer.strategy
    finally:
        runtime.close()


class _StopBeforeRunError(Exception):
    pass


class _CountingEvaluator(SerialEvaluator):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def evaluate_batch(self, x: Any, problem: Problem) -> Any:
        self.calls += 1
        return super().evaluate_batch(x, problem)

    def evaluate_request(self, request: Any, problem: Problem) -> Any:
        self.calls += 1
        return super().evaluate_request(request, problem)


def test_minimize_runs_on_driven_runtime_and_repeats_for_a_seed() -> None:
    kwargs: dict[str, Any] = {
        "dim": 10,
        "lb": -5.0,
        "ub": 5.0,
        "max_fe": 200,
        "seed": 1,
        "verbose": False,
    }
    first = minimize(lambda x: np.sum(np.asarray(x) ** 2), **kwargs)
    second = minimize(lambda x: np.sum(np.asarray(x) ** 2), **kwargs)

    assert isinstance(first.ctx, DrivenObservation)
    assert first.fe >= 200
    np.testing.assert_array_equal(first.x, second.x)
    np.testing.assert_array_equal(first.f, second.f)
    assert first.fe == second.fe
    assert first.gen == second.gen


def test_optimizer_create_runtime_example_iterates() -> None:
    problem = _problem(dim=3)
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(
            0.1,
            algorithm=_ga(),
            surrogate_manager=LocalSurrogateManager(RBFSurrogate(GaussianKernel())),
            acquisition=MeanPrediction(),
        ),
        initializer=LHSInitializer(50, 20),
        termination=max_fe(200),
    )
    with optimizer.create_runtime(seed=1, evaluator=SerialEvaluator()) as runtime:
        states = list(runtime.iterate())

    assert states
    assert states[-1].fe == 200
    assert states[-1].gen > 0


def test_minimize_default_counts_match_bundled_composition() -> None:
    problem = _problem(dim=3)
    cases = (
        ({}, 600, 585),
        ({"algorithm": "PSO", "max_fe": 60}, 60, 45),
        ({"strategy": "gb", "max_fe": 60}, 63, 24),
        ({"strategy": "ps", "pop_size": 8, "max_fe": 60}, 60, 45),
    )
    for kwargs, expected_fe, expected_gen in cases:
        result = minimize(problem, seed=1, verbose=False, **kwargs)  # ty: ignore[invalid-argument-type]
        assert (result.fe, result.gen) == (expected_fe, expected_gen)


def test_minimize_duplicate_max_fe_and_termination_names_both() -> None:
    with pytest.raises(ValidationError) as refused:
        minimize(
            lambda x: np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            max_fe=10,
            termination=max_gen(1),
        )
    message = str(refused.value)
    assert "max_fe" in message and "termination" in message


def test_minimize_duplicate_algorithm_and_strategy_child_names_both() -> None:
    strategy = IndividualBasedStrategy(0.1, algorithm=_ga())
    with pytest.raises(ValidationError) as refused:
        minimize(
            lambda x: np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            strategy=strategy,
            algorithm=PSO(),
        )
    message = str(refused.value)
    assert "algorithm" in message and "strategy" in message


def test_minimize_duplicate_surrogate_and_strategy_child_names_both() -> None:
    strategy = IndividualBasedStrategy(
        0.1,
        surrogate_manager=LocalSurrogateManager(RBFSurrogate(GaussianKernel())),
    )
    with pytest.raises(ValidationError) as refused:
        minimize(
            lambda x: np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            strategy=strategy,
            surrogate="rbf",
        )
    message = str(refused.value)
    assert "surrogate" in message and "strategy" in message


@pytest.mark.parametrize(
    ("preset", "arguments", "names"),
    [
        (
            {
                "schema_version": 2,
                "termination": {"type": "max_fe", "params": {"value": 5}},
            },
            {"max_fe": 10},
            ("termination", "max_fe"),
        ),
        (
            {
                "schema_version": 2,
                "termination": {"type": "max_fe", "params": {"value": 5}},
            },
            {"termination": max_gen(1)},
            ("termination", "termination"),
        ),
        (
            {"schema_version": 2, "initializer": LHSInitializer(10, 5)},
            {"pop_size": 4},
            ("initializer", "pop_size"),
        ),
        (
            {
                "schema_version": 2,
                "strategy": {
                    "type": "IndividualBasedStrategy",
                    "params": {"evaluation_ratio": 0.2},
                },
            },
            {"strategy": "gb"},
            ("strategy", "strategy"),
        ),
    ],
)
def test_preset_key_and_explicit_argument_for_same_part_name_both(
    preset: dict[str, Any], arguments: dict[str, Any], names: tuple[str, str]
) -> None:
    with pytest.raises(ValidationError) as refused:
        minimize(
            lambda x: np.sum(x**2),
            dim=2,
            lb=[-1, -1],
            ub=[1, 1],
            preset=preset,
            **arguments,
        )
    message = str(refused.value)
    assert f"preset provides '{names[0]}'" in message
    assert names[1] in message.split(" and ", 1)[1]


def test_minimize_uses_evaluator_and_termination_arguments() -> None:
    evaluator = _CountingEvaluator()
    result = minimize(
        lambda x: np.sum(np.asarray(x) ** 2),
        dim=2,
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        termination=max_gen(1),
        evaluator=evaluator,
        seed=1,
        verbose=False,
    )

    assert evaluator.calls > 0
    assert result.gen == 1


def test_minimize_verbose_false_removes_generation_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="saealib.callback.handlers"):
        minimize(
            lambda x: np.sum(np.asarray(x) ** 2),
            dim=2,
            lb=[-1.0, -1.0],
            ub=[1.0, 1.0],
            max_fe=20,
            seed=0,
            verbose=False,
        )
    assert not [
        record
        for record in caplog.records
        if record.name == "saealib.callback.handlers"
        and "Generation" in record.getMessage()
    ]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="saealib.callback.handlers"):
        minimize(
            lambda x: np.sum(np.asarray(x) ** 2),
            dim=2,
            lb=[-1.0, -1.0],
            ub=[1.0, 1.0],
            max_fe=20,
            seed=0,
            verbose=True,
        )
    assert any(
        record.name == "saealib.callback.handlers"
        and "Generation" in record.getMessage()
        for record in caplog.records
    )


def test_minimize_preset_reads_nested_preset_file(tmp_path: Any) -> None:
    problem = _problem(dim=2)
    path = saealib.save_preset(
        Optimizer(
            problem,
            strategy=GenerationBasedStrategy(gen_ctrl=2),
            initializer=LHSInitializer(10, 4),
            termination=max_fe(30),
        ),
        tmp_path / "nested.yaml",
    )

    result = minimize(problem, preset=path, seed=0, verbose=False)

    assert result.fe > 0
    assert result.gen > 0


def test_minimize_duplicate_algorithm_on_driven_strategy_names_both() -> None:
    driven = _prepared_strategy(
        IndividualBasedStrategy(
            0.1,
            algorithm=_ga(),
            surrogate_manager=LocalSurrogateManager(RBFSurrogate(GaussianKernel())),
            acquisition=MeanPrediction(),
        )
    )
    with pytest.raises(ValidationError) as refused:
        minimize(
            _problem(dim=2),
            strategy=driven,
            algorithm=PSO(),
            max_fe=20,
            seed=0,
            verbose=False,
        )
    message = str(refused.value)
    assert (
        "algorithm was given and the strategy already has an algorithm child" in message
    )


def test_minimize_duplicate_surrogate_on_driven_strategy_names_both() -> None:
    driven = _prepared_strategy(
        IndividualBasedStrategy(
            0.1,
            algorithm=_ga(),
            surrogate_manager=LocalSurrogateManager(RBFSurrogate(GaussianKernel())),
            acquisition=MeanPrediction(),
        )
    )
    with pytest.raises(ValidationError) as refused:
        minimize(
            _problem(dim=2),
            strategy=driven,
            surrogate="rbf",
            max_fe=20,
            seed=0,
            verbose=False,
        )
    message = str(refused.value)
    assert (
        "surrogate was given and the strategy already has a surrogate_manager child"
        in message
    )


def test_minimize_refuses_added_child_on_driven_strategy() -> None:
    driven = _prepared_strategy(DirectStrategy())
    with pytest.raises(ValidationError) as refused:
        minimize(
            _problem(dim=2),
            strategy=driven,
            surrogate="rbf",
            max_fe=20,
            seed=0,
            verbose=False,
        )
    message = str(refused.value)
    assert "surrogate" in message and "strategy" in message
    assert "children are given when it is built" in message


def test_minimize_copies_given_strategy_before_placing_children() -> None:
    shared = IndividualBasedStrategy(0.1)
    result = minimize(
        _problem(dim=2),
        strategy=shared,
        algorithm=_ga(),
        max_fe=10,
        seed=0,
        verbose=False,
    )
    assert result.fe > 0
    assert shared.algorithm is None
    assert shared.surrogate_manager is None
    assert shared.acquisition is None


def test_minimize_termination_none_uses_default_stop_condition(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    original = Optimizer.create_runtime

    def create_runtime(self, *runtime_args, **runtime_kwargs):
        runtime = original(self, *runtime_args, **runtime_kwargs)
        captured["prepared"] = runtime.optimizer
        runtime.close()
        raise _StopBeforeRunError

    monkeypatch.setattr(Optimizer, "create_runtime", create_runtime)
    with pytest.raises(_StopBeforeRunError):
        minimize(
            _problem(dim=1),
            termination=None,
            seed=0,
            verbose=False,
        )
    assert captured["prepared"].termination is not None


def test_minimize_max_fe_with_termination_none_matches_omitted() -> None:
    problem = _problem(dim=2)
    omitted = minimize(problem, max_fe=10, seed=0, verbose=False)
    with_none = minimize(problem, max_fe=10, termination=None, seed=0, verbose=False)
    np.testing.assert_array_equal(with_none.x, omitted.x)
    np.testing.assert_array_equal(with_none.f, omitted.f)
    assert with_none.fe == omitted.fe
    assert with_none.gen == omitted.gen


def test_public_optimizer_names_driven_class_and_keeps_other_names() -> None:
    from saealib import load_preset, save_preset
    from saealib._defaults.presets import load_preset as source_load_preset
    from saealib._defaults.presets import save_preset as source_save_preset

    assert saealib.Optimizer is DrivenOptimizer
    assert "seed" not in inspect.signature(saealib.Optimizer).parameters
    for name in (
        "set_strategy",
        "set_algorithm",
        "set_preset",
        "save_preset",
        "run",
        "iterate",
    ):
        assert not hasattr(saealib.Optimizer, name)
    assert saealib.Result is Result
    assert not hasattr(Result, "from_state")
    assert saealib.Islands is not None
    assert not hasattr(saealib, "IslandModel")
    assert not hasattr(saealib, "AsyncEvaluationScheduler")
    assert load_preset is source_load_preset
    assert save_preset is source_save_preset


def test_preset_strategy_without_algorithm_child_accepts_explicit_algorithm() -> None:
    preset = {
        "schema_version": 2,
        "strategy": {
            "type": "IndividualBasedStrategy",
            "params": {"evaluation_ratio": 0.1},
        },
    }
    result = minimize(
        _problem(dim=2),
        preset=preset,
        algorithm="PSO",
        max_fe=20,
        seed=1,
        verbose=False,
    )
    assert result.fe > 0
