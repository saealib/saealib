"""TorchSurrogate on the driven runtime."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch.nn as nn
from _support.collection_helpers import (
    FOUR_POINT_GENOMES,
    FOUR_POINT_VALUES,
    SAMPLE_GENOMES,
)
from _support.component_fakes import archive_from_rows
from _support.component_fixtures import FixedRows
from _support.driven_runtimes import probe_context
from _support.driven_runtimes import strategy_runtime_context as _ib_runtime
from _support.problems import optional_constraint_sphere_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import individual_strategy

from saealib import max_gen
from saealib.component import Position
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import StepStatus
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.torch_surrogate import TorchSurrogate


def _dropout_model() -> nn.Module:
    return nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Dropout(0.5), nn.Linear(16, 1))


def _run(template: nn.Module, *, fail_second: bool):
    surrogate = TorchSurrogate(copy.deepcopy(template), epochs=5)
    manager = GlobalSurrogateManager(surrogate)
    archive = archive_from_rows(FOUR_POINT_GENOMES, f=FOUR_POINT_VALUES)
    candidates = np.array([[0.25, 0.25], [1.5, 0.5]])
    predictions: list[np.ndarray] = []
    working: list[object] = []
    attempts: list[int] = []

    def action(probe, progress, comparator):
        del probe, comparator
        attempts.append(1)
        prediction = manager.predict(candidates, archive, refit=True, progress=progress)
        predictions.append(prediction.value.copy())
        working.append(surrogate._model)
        if fail_second and len(attempts) == 2:
            raise RuntimeError("trial failed")

    with probe_context(action, manager=manager, seed=17, on_rejection="stop") as (
        runtime,
        probe,
    ):
        del probe
        assert runtime.step() is StepStatus.ADVANCED
        if fail_second:
            with pytest.raises(RuntimeError, match="trial failed"):
                runtime.step()
            assert surrogate._model is working[0]
            assert surrogate.n_obj == 1
            assert runtime.step() is StepStatus.ADVANCED
        else:
            assert runtime.step() is StepStatus.ADVANCED
    return predictions, working


def test_failed_trial_and_retry_match_a_clean_run_and_restore_working_model() -> None:
    template = _dropout_model()
    clean_predictions, _ = _run(template, fail_second=False)
    failed_predictions, working = _run(template, fail_second=True)

    assert len(clean_predictions) == 2
    assert len(failed_predictions) == 3
    np.testing.assert_array_equal(failed_predictions[0], clean_predictions[0])
    np.testing.assert_array_equal(failed_predictions[1], clean_predictions[1])
    np.testing.assert_array_equal(failed_predictions[2], clean_predictions[1])
    assert working[0] is not working[1]


def test_portable_checkpointing_refuses_a_torch_surrogate_at_construction() -> None:
    problem = optional_constraint_sphere_problem()
    manager = GlobalSurrogateManager(TorchSurrogate(_dropout_model(), epochs=5))
    strategy = individual_strategy(problem, manager=manager)
    evaluator = ScriptedEvaluator()
    with (
        pytest.raises(ConfigurationError) as raised,
        _ib_runtime(
            problem,
            strategy,
            evaluator,
            initializer=FixedRows(SAMPLE_GENOMES[:4].tolist()),
            termination=max_gen(2),
            seed=17,
            portable_checkpointing=True,
        ),
    ):
        pass
    error = raised.value
    assert error.code == "state_not_checkpointable"
    assert error.diagnostics[0].code == "state_not_checkpointable"
    assert error.diagnostics[0].path == Position.parse(
        "strategy.surrogate_manager.surrogate"
    )
    assert evaluator.submitted == []


def test_portable_checkpointing_refuses_a_torch_surrogate_as_a_replacement() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = individual_strategy(problem)
    replacement = GlobalSurrogateManager(TorchSurrogate(_dropout_model(), epochs=5))
    with _ib_runtime(
        problem,
        strategy,
        ScriptedEvaluator(),
        initializer=FixedRows(SAMPLE_GENOMES[:4].tolist()),
        termination=max_gen(4),
        seed=17,
        on_rejection="stop",
        portable_checkpointing=True,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        position = run.tree.position_of(strategy.surrogate_manager)
        original = strategy.surrogate_manager
        version = run.configuration_version
        published = run.optimization.published
        population_rows = len(published.population)
        archive_rows = len(published.archive)
        columns = list(published.population.schema)
        charged = run.ledger.charged
        run.request(ReplaceComponent(position, replacement))
        with pytest.raises(ReplacementRejectedError) as raised:
            run.step()
        error = raised.value
        assert error.recoverable is True
        assert [item.code for item in error.diagnostics] == ["state_not_checkpointable"]
        assert error.diagnostics[0].path == Position.parse(
            "strategy.surrogate_manager.surrogate"
        )
        assert error.version == version
        assert run.configuration_version == version
        assert run.optimization.published is published
        assert strategy.surrogate_manager is original
        assert len(run.optimization.published.population) == population_rows
        assert len(run.optimization.published.archive) == archive_rows
        assert list(run.optimization.published.population.schema) == columns
        assert run.ledger.charged == charged
