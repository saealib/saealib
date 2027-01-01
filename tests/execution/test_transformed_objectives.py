"""A surrogate learns transformed objectives and predicts them in problem units."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.transform_probes import (
    ProbeAcquisition,
    ProbeSurrogate,
    probe_optimizer,
    probe_problem,
)

from saealib import InequalityConstraint, Problem
from saealib.surrogate import (
    PerObjectiveSurrogate,
    PredictionChannel,
    SurrogatePrediction,
)
from saealib.surrogate.manager import (
    CompositeSurrogateManager,
    GlobalSurrogateManager,
    LocalSurrogateManager,
)
from saealib.surrogate.training_set import (
    ArchiveObjectiveSet,
    ConstraintObjectiveSet,
    KNNObjectiveSet,
    LevelBasedSet,
)
from saealib.transform import (
    RangeScaling,
    StandardScaling,
)


def _run(checked_runtime: Any, optimizer: Any):
    """Return the strategy after the run and the first objectives of the archive."""
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        return run.optimizer.strategy, np.array(run.optimizer.observation.archive.f)


@pytest.mark.parametrize("n_obj", [1, 2])
@pytest.mark.parametrize("step", [StandardScaling(), RangeScaling()])
def test_mean_and_standard_deviation_return_in_problem_units(
    step: Any, n_obj: int, checked_runtime: Any
) -> None:
    acquisition = ProbeAcquisition().with_transform(f=None)
    strategy, f = _run(
        checked_runtime,
        probe_optimizer(
            ProbeSurrogate().with_transform(f=step),
            problem=probe_problem(n_obj),
            acquisition=acquisition,
        ),
    )
    train_y = np.atleast_2d(strategy.surrogate_manager.surrogate.fitted[0][1].T).T
    rows = f[: len(train_y)]
    shift, width = step.fit(rows, None)
    np.testing.assert_allclose(train_y, (rows - shift) / width, atol=1e-12)
    seen = strategy.acquisition.seen[0]
    np.testing.assert_allclose(seen["value"][0], 0.5 * width + shift)
    np.testing.assert_allclose(seen["std"][0], 2.0 * width)


def test_two_scalings_in_a_row_are_changed_back_together(checked_runtime: Any) -> None:
    steps = [StandardScaling(), RangeScaling()]
    strategy, f = _run(
        checked_runtime,
        probe_optimizer(
            ProbeSurrogate().with_transform(f=steps),
            acquisition=ProbeAcquisition().with_transform(f=None),
        ),
    )
    rows = f[: len(strategy.surrogate_manager.surrogate.fitted[0][1])]
    seen = strategy.acquisition.seen[0]
    np.testing.assert_allclose(seen["value"][0], (rows.min() + rows.max()) / 2)
    np.testing.assert_allclose(seen["std"][0], 2.0 * np.ptp(rows))


def test_a_local_surrogate_is_scaled_by_the_archive(checked_runtime: Any) -> None:
    manager = LocalSurrogateManager(
        ProbeSurrogate().with_transform(f=RangeScaling()), KNNObjectiveSet(3)
    )
    strategy, f = _run(checked_runtime, probe_optimizer(manager=manager))
    fits = strategy.surrogate_manager.surrogate.fitted[:12]
    assert all(len(y) == 3 for _, y in fits)
    spans = [float(np.ptp(y)) for _, y in fits]
    assert max(spans) < 1.0
    known = f[:12, 0]
    values = (known - known.min()) / np.ptp(known)
    for _, y in fits:
        assert all(np.isclose(values, v).any() for v in np.ravel(y))


def test_each_objective_is_scaled_by_its_own_values(checked_runtime: Any) -> None:
    children = [ProbeSurrogate().with_transform(f=RangeScaling()) for _ in range(2)]
    strategy, f = _run(
        checked_runtime,
        probe_optimizer(PerObjectiveSurrogate(children), problem=probe_problem(2)),
    )
    held = strategy.surrogate_manager.surrogate.surrogates
    for index, child in enumerate(held):
        y = np.ravel(child.fitted[0][1])
        rows = f[: len(y), index]
        np.testing.assert_allclose(y, (rows - rows.min()) / np.ptp(rows))


@pytest.mark.parametrize("training_set", [ConstraintObjectiveSet, LevelBasedSet])
def test_constraints_and_labels_are_never_scaled(
    training_set: Any, checked_runtime: Any
) -> None:
    problem = Problem(
        func=lambda x: float(np.sum(x)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[100.0, 100.0],
        constraints=[InequalityConstraint(lambda x: float(x[0] - 50.0))],
    )
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(
                ProbeSurrogate(), ArchiveObjectiveSet()
            ),
            "other": GlobalSurrogateManager(ProbeSurrogate(), training_set()),
        }
    )
    optimizer = probe_optimizer(problem=problem, manager=manager)
    optimizer.with_transform(f=RangeScaling())
    strategy, _ = _run(checked_runtime, optimizer)
    managers = strategy.surrogate_manager.managers
    objective = np.ravel(managers["objective"].surrogate.fitted[0][1])
    other = np.ravel(managers["other"].surrogate.fitted[0][1])
    assert objective.min() == 0.0 and objective.max() == 1.0
    assert np.ptp(other) > 1.0


class _Joint(ProbeSurrogate):
    """Predict a covariance and samples as well."""

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        self.asked.append(np.array(test_x))
        n = len(test_x)
        channel = PredictionChannel(
            value=np.zeros((n, 1)),
            std=np.ones((n, 1)),
            covariance=np.ones((n, 1, 1)),
            samples=np.ones((n, 4, 1)),
        )
        return SurrogatePrediction({"objective": channel})


def test_covariance_and_samples_return_in_problem_units(checked_runtime: Any) -> None:
    strategy, f = _run(
        checked_runtime,
        probe_optimizer(
            _Joint().with_transform(f=RangeScaling()),
            acquisition=ProbeAcquisition().with_transform(f=None),
            steps=2,
        ),
    )
    seen = strategy.acquisition.seen[0]
    rows = f[: len(strategy.surrogate_manager.surrogate.fitted[0][1])]
    np.testing.assert_allclose(seen["covariance"], np.ptp(rows) ** 2)
    np.testing.assert_allclose(seen["samples"], np.ptp(rows) + rows.min())
