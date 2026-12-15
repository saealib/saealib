"""TorchSurrogate on the driven runtime."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch.nn as nn
from test_surrogate_manager_runtime import _F4, _X4, _arch, _ctx

from saealib.execution.driving import StepStatus
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.torch_surrogate import TorchSurrogate


def _dropout_model() -> nn.Module:
    return nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Dropout(0.5), nn.Linear(16, 1))


def _run(template: nn.Module, *, fail_second: bool):
    surrogate = TorchSurrogate(copy.deepcopy(template), epochs=5)
    manager = GlobalSurrogateManager(surrogate)._for_driver()
    archive = _arch(_X4, f=_F4)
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

    with _ctx(action, manager=manager, seed=17, on_rejection="stop") as (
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
