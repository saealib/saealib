"""Infinite objective values as evaluated values on the driven runtime."""

from __future__ import annotations

import numpy as np
import pytest
from _support.component_fixtures import FixedRows
from _support.strategy_builders import baseline_ga, preselection_strategy

from saealib import DirectStrategy, Optimizer, Problem, max_gen
from saealib.surrogate import GlobalSurrogateManager, RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel


def _best_side_infinity_problem() -> Problem:
    return Problem(
        lambda x: np.array([-np.inf]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )


def test_best_side_infinity_warns_once_and_stays_in_archive_and_result(
    checked_runtime,
) -> None:
    problem = _best_side_infinity_problem()
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(algorithm=baseline_ga(problem)),
        initializer=FixedRows([[0.1, 0.1], [0.8, 0.2], [0.2, 0.8], [0.9, 0.9]]),
        termination=max_gen(2),
    )
    with (
        pytest.warns(RuntimeWarning, match="infinite on its best side") as caught,
        checked_runtime(optimizer, seed=0) as runtime,
    ):
        state = runtime.run()
        result = runtime.result()
        archive_values = np.asarray(state.archive.get_array("f"), dtype=float)
    warnings = [w for w in caught if "infinite on its best side" in str(w.message)]
    assert len(warnings) == 1
    message = str(warnings[0].message)
    assert "ranks best and becomes the answer" in message
    assert "error in the objective function" in message
    assert np.isneginf(result.f).all()
    assert np.isneginf(archive_values).all()
    assert result.fe == state.fe
    assert len(state.archive) > 0


def test_rows_excluded_from_learning_warn_once_with_count_and_advice(
    checked_runtime,
) -> None:
    def objective(x: np.ndarray) -> np.ndarray:
        if x[0] < 0.5 and x[1] < 0.5:
            return np.array([np.inf])
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    problem = Problem(
        objective,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
    )
    strategy = preselection_strategy(
        problem,
        n_candidates=4,
        n_select=2,
        manager=GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=FixedRows([[0.1, 0.1], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]),
        termination=max_gen(3),
    )
    with (
        pytest.warns(RuntimeWarning, match="left out of surrogate learning") as caught,
        checked_runtime(optimizer, seed=11) as runtime,
    ):
        runtime.run()
        result = runtime.result()
    warnings = [w for w in caught if "left out of surrogate learning" in str(w.message)]
    assert len(warnings) == 1
    message = str(warnings[0].message)
    assert "1 rows were left out" in message
    assert "raise an exception" in message
    assert "return NaN" in message
    assert 'on_failure="skip"' in message
    assert result.fe > 0
