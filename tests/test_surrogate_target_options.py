"""Behavior checks for target options, accuracy checks, and feature width."""

from __future__ import annotations

import pickle
from typing import Any, ClassVar

import numpy as np
import pytest
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import diagnostics_root, individual_strategy
from _support.surrogate_integration import mixed_problem

from saealib import (
    LOOAccuracyEvaluator,
    ValidationError,
)
from saealib.acquisition import MeanPrediction
from saealib.diagnostics import Severity
from saealib.execution.preparation import preparation_diagnostics
from saealib.surrogate import (
    GaussianKernel,
    GlobalSurrogateManager,
    KNNObjectiveSet,
    LocalSurrogateManager,
    PerObjectiveSurrogate,
    RBFSurrogate,
    RegressionSurrogate,
    SingleSurrogateManager,
    Surrogate,
    SurrogatePrediction,
)


def _errors(manager: Any, problem: Any, **options: Any) -> list[Any]:
    root = diagnostics_root(
        individual_strategy(
            problem,
            manager=manager,
            acquisition=MeanPrediction(),
            **options,
        )
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR and item.code.startswith("check_fit")
    ]


def test_accuracy_check_fit_refuses_a_model_that_cannot_fit_f_alone() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    children = [RBFSurrogate(GaussianKernel()), RBFSurrogate(GaussianKernel())]
    refused = _errors(
        GlobalSurrogateManager(
            PerObjectiveSurrogate(children),
            targets=["f", "g"],
            accuracy_evaluator=LOOAccuracyEvaluator(),
        ),
        problem,
    )
    assert len(refused) == 1
    assert refused[0].code == "check_fit_refused"
    assert "cannot fit f[0]: expects 2 target columns, got 1" in refused[0].message
    assert (
        _errors(
            GlobalSurrogateManager(
                PerObjectiveSurrogate(children),
                targets=["f", "g"],
            ),
            problem,
        )
        == []
    )


def test_local_manager_uses_n_neighbors_without_training_set() -> None:
    model = RBFSurrogate(GaussianKernel())
    nearby = LocalSurrogateManager(model, n_neighbors=7)
    assert isinstance(nearby.training_set, KNNObjectiveSet)
    assert nearby.training_set.n_neighbors == 7
    default = LocalSurrogateManager(RBFSurrogate(GaussianKernel()))
    assert default.training_set.n_neighbors == 50
    with pytest.raises(ValidationError, match="n_neighbors and training_set"):
        LocalSurrogateManager(
            RBFSurrogate(GaussianKernel()),
            training_set=KNNObjectiveSet(10),
            n_neighbors=7,
        )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SingleSurrogateManager(
            RBFSurrogate(GaussianKernel()), targets=["f", "g"]
        ),
        lambda: GlobalSurrogateManager(
            RBFSurrogate(GaussianKernel()), targets=["f", "g"]
        ),
        lambda: LocalSurrogateManager(
            RBFSurrogate(GaussianKernel()), targets=["f"], n_neighbors=3
        ),
    ],
    ids=["single", "global", "local"],
)
def test_targeted_managers_pickle(factory: Any) -> None:
    manager = factory()
    restored = pickle.loads(pickle.dumps(manager))
    assert type(restored) is type(manager)
    assert restored.targets == manager.targets
    assert restored.predicts == manager.predicts


class PlainModel(RegressionSurrogate):
    def __init__(self, seen: list[Any]) -> None:
        self.seen = seen

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(value=np.zeros((rows, 1)))

    def check_fit(self, data: Any) -> bool:
        self.seen.append(data.n_features)
        return True


class EmptyRejectingEncoder:
    default_transform: ClassVar = {}

    def encode(self, genomes: Any) -> np.ndarray:
        if len(genomes) == 0:
            raise ValueError("empty batch")
        return np.zeros((len(genomes), 2))


def test_check_fit_receives_none_when_feature_width_is_unknown() -> None:
    problem = mixed_problem()
    seen: list[Any] = []
    manager = GlobalSurrogateManager(PlainModel(seen), targets=["f"])
    errors = _errors(manager, problem, feature_encoder=EmptyRejectingEncoder())
    assert errors == []
    assert seen == [None]


def test_invalid_targets_use_the_actual_manager_class_name() -> None:
    model = RBFSurrogate(GaussianKernel())
    for factory, expected in (
        (GlobalSurrogateManager, "GlobalSurrogateManager"),
        (LocalSurrogateManager, "LocalSurrogateManager"),
        (SingleSurrogateManager, "SingleSurrogateManager"),
    ):
        with pytest.raises(ValidationError, match=expected) as error:
            factory(model, targets=[])
        assert "SingleSurrogateManager" not in str(error.value) or (
            expected == "SingleSurrogateManager"
        )


def test_check_fit_docstring_mentions_unknown_feature_width() -> None:
    doc = Surrogate.check_fit.__doc__
    assert doc is not None
    assert "``n_features`` is the encoded width, or ``None`` when unknown;" in doc
