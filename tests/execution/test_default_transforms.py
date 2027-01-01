"""Without any setting, the points of a run do not depend on units."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from saealib import (
    ExpectedImprovement,
    IndividualBasedStrategy,
    LHSInitializer,
    Optimizer,
    ParEGOAcquisition,
    Problem,
    SklearnGPRSurrogate,
    max_fe,
)
from saealib.surrogate.manager import (
    GlobalSurrogateManager,
    LocalSurrogateManager,
)
from saealib.surrogate.training_set import KNNObjectiveSet


def _bundled() -> dict[str, Any]:
    return {}


def _local_gaussian_process() -> dict[str, Any]:
    strategy = IndividualBasedStrategy(
        0.2,
        surrogate_manager=LocalSurrogateManager(
            SklearnGPRSurrogate(), KNNObjectiveSet(6)
        ),
        acquisition=ExpectedImprovement(xi=0.0),
    )
    return {"strategy": strategy}


def _parego() -> dict[str, Any]:
    strategy = IndividualBasedStrategy(
        0.2,
        surrogate_manager=GlobalSurrogateManager(SklearnGPRSurrogate()),
        acquisition=ParEGOAcquisition(),
    )
    return {"strategy": strategy}


def _points(
    checked_runtime: Any,
    strategy: Any,
    n_obj: int,
    *,
    x_unit: float = 1.0,
    f_unit: float = 1.0,
    **setting: Any,
) -> np.ndarray:
    size = np.array([1.0, x_unit])
    units = np.array([1.0, f_unit])[-n_obj:]

    def func(x: Any) -> np.ndarray:
        u = np.asarray(x) / size
        return np.array([np.sum((u - 0.7) ** 2), np.sum((u - 0.3) ** 2)])[-n_obj:] * (
            units
        )

    optimizer = Optimizer(
        Problem(
            func=func,
            dim=2,
            n_obj=n_obj,
            direction=-np.ones(n_obj),
            lb=[0.0, 0.0],
            ub=list(size),
        ),
        initializer=LHSInitializer(10, 10, 0),
        termination=max_fe(24),
        **strategy(),
    )
    if setting:
        optimizer.with_transform(**setting)
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        return np.array(run.optimizer.observation.archive.x) / size


@pytest.mark.parametrize(
    "strategy, n_obj",
    [(_bundled, 1), (_bundled, 2), (_local_gaussian_process, 1), (_parego, 2)],
)
def test_the_unit_of_a_variable_does_not_matter(
    strategy: Any, n_obj: int, checked_runtime: Any
) -> None:
    base = _points(checked_runtime, strategy, n_obj)
    other = _points(checked_runtime, strategy, n_obj, x_unit=1024.0)
    np.testing.assert_array_equal(base, other)
    raw = _points(checked_runtime, strategy, n_obj, x_unit=1024.0, x=None)
    assert not np.array_equal(base, raw)


@pytest.mark.parametrize(
    "strategy, n_obj", [(_local_gaussian_process, 1), (_parego, 2)]
)
def test_the_unit_of_an_objective_does_not_matter(
    strategy: Any, n_obj: int, checked_runtime: Any
) -> None:
    base = _points(checked_runtime, strategy, n_obj)
    other = _points(checked_runtime, strategy, n_obj, f_unit=1024.0)
    np.testing.assert_allclose(base, other, rtol=1e-6, atol=1e-6)
