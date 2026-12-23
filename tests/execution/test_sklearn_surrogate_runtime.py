"""SklearnSurrogate on the driven runtime."""

from __future__ import annotations

import numpy as np
import pytest
from _support.collection_helpers import FOUR_POINT_GENOMES, FOUR_POINT_VALUES
from _support.component_fakes import archive_from_rows
from _support.driven_runtimes import probe_context

from saealib.execution.driving import StepStatus
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.sklearn_surrogate import SklearnSurrogate


def _run(*, fail_second: bool):
    from sklearn.ensemble import RandomForestRegressor

    surrogate = SklearnSurrogate(RandomForestRegressor(n_estimators=5))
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
        working.append(surrogate._models)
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
            assert surrogate._models is working[0]
            assert surrogate.n_obj == 1
            assert runtime.step() is StepStatus.ADVANCED
        else:
            assert runtime.step() is StepStatus.ADVANCED
    return predictions, working


def test_failed_trial_and_retry_match_a_clean_run_and_restore_working_models() -> None:
    clean_predictions, _ = _run(fail_second=False)
    failed_predictions, working = _run(fail_second=True)

    assert len(clean_predictions) == 2
    assert len(failed_predictions) == 3
    np.testing.assert_array_equal(failed_predictions[0], clean_predictions[0])
    np.testing.assert_array_equal(failed_predictions[1], clean_predictions[1])
    np.testing.assert_array_equal(failed_predictions[2], clean_predictions[1])
    assert working[0] is not working[1]
