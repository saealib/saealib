"""Training-set managers with targets attributes, and encoded feature width."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from _support.component_fakes import archive_from_rows
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import diagnostics_root, individual_strategy
from _support.surrogate_integration import MixedEncoder, mixed_problem

from saealib import KNNObjectiveSet, standalone
from saealib.acquisition import MeanPrediction
from saealib.diagnostics import Severity
from saealib.execution.preparation import preparation_diagnostics
from saealib.surrogate import (
    RBFSurrogate,
    RegressionSurrogate,
    SurrogatePrediction,
)
from saealib.surrogate.manager import (
    GlobalSurrogateManager,
    LocalSurrogateManager,
)
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import ArchiveObjectiveSet


class PlainModel(RegressionSurrogate):
    def __init__(self, check: Any = None) -> None:
        self.check = check

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(value=np.zeros((rows, 1)))

    def check_fit(self, data: Any) -> Any:
        if callable(self.check):
            return self.check(data)
        return self.check


X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
F = np.array([[1.0], [2.0], [3.0], [4.0]])


def test_derived_training_set_managers_ignore_a_targets_class_attribute() -> None:
    class GlobalWithTargets(GlobalSurrogateManager):
        targets: ClassVar[tuple[str, ...]] = ("g",)

    class LocalWithTargets(LocalSurrogateManager):
        targets: ClassVar[tuple[str, ...]] = ("g",)

    problem = optional_constraint_sphere_problem()
    archive = archive_from_rows(X, f=F)
    managers = [
        GlobalWithTargets(RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()),
        LocalWithTargets(RBFSurrogate(GaussianKernel()), KNNObjectiveSet(2)),
    ]
    for manager in managers:
        root = diagnostics_root(
            individual_strategy(problem, manager=manager, acquisition=MeanPrediction())
        )
        _, diagnostics = preparation_diagnostics(root, problem)
        assert manager.targets == ("g",)
        assert not [item for item in diagnostics if item.severity is Severity.ERROR]
        with standalone(manager, problem=problem, rng=np.random.default_rng(0)):
            manager.fit(archive)
            prediction = manager.predict(
                np.array([[0.2, 0.2], [0.8, 0.8]]), archive, refit=True
            )
        assert prediction.value.shape == (2, 1)
        assert np.isfinite(prediction.value).all()


def test_instance_targets_does_not_switch_a_training_set_manager() -> None:
    problem = optional_constraint_sphere_problem()
    archive = archive_from_rows(X, f=F)
    manager = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
    )
    manager.targets = ["g"]
    root = diagnostics_root(individual_strategy(problem, manager=manager))
    _, diagnostics = preparation_diagnostics(root, problem)
    assert not [item for item in diagnostics if item.severity is Severity.ERROR]
    with standalone(manager, problem=problem, rng=np.random.default_rng(1)):
        manager.fit(archive)
        prediction = manager.predict(np.array([[0.5, 0.5]]), archive, refit=True)
    assert prediction.value.shape == (1, 1)
    assert np.isfinite(prediction.value).all()


def _check_width(problem: Any, manager: Any, **options: Any) -> list[int]:
    seen: list[int] = []

    def record(data: Any) -> bool:
        seen.append(data.n_features)
        return True

    model = PlainModel(record)
    manager.surrogate = model
    root = diagnostics_root(
        individual_strategy(
            problem, manager=manager, acquisition=MeanPrediction(), **options
        )
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    assert not [item for item in diagnostics if item.severity is Severity.ERROR]
    return seen


def test_check_fit_receives_feature_encoder_width() -> None:
    problem = mixed_problem()
    encoder = MixedEncoder()
    manager = GlobalSurrogateManager(PlainModel(True), targets=["f"])
    seen = _check_width(problem, manager, feature_encoder=encoder)
    assert seen == [5]

    problem2 = mixed_problem()
    problem2.space.services.register("FeatureEncoder", MixedEncoder())
    manager2 = GlobalSurrogateManager(PlainModel(True), targets=["f"])
    seen = _check_width(problem2, manager2)
    assert seen == [5]
