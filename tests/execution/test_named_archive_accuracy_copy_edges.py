"""Named archive writes from a nested component during accuracy copies."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from _support.shared_accuracy import shared_accuracy_problem

from saealib import (
    GA,
    CrossoverSBX,
    IndividualBasedStrategy,
    Islands,
    MutationPolynomial,
    Optimizer,
    RandomInitializer,
    TournamentSelection,
    TruncationSelection,
    max_gen,
)
from saealib.component import Component
from saealib.exceptions import ConfigurationError
from saealib.surrogate.accuracy_evaluator import KFoldAccuracyEvaluator
from saealib.surrogate.base import Surrogate
from saealib.surrogate.manager import GlobalSurrogateManager
from saealib.surrogate.metric import RMSE
from saealib.surrogate.prediction import SurrogatePrediction


class _ArchiveWriter(Component):
    reads = ("archives.main",)
    writes = ("archives.elite",)

    def main_view(self) -> Any:
        return self.archives["main"]

    def write_elite(self, rows: Any) -> None:
        self.archives["elite"] = rows


class _ArchiveSurrogate(Surrogate):
    active: ClassVar[bool] = False

    def __init__(self) -> None:
        self.writer = _ArchiveWriter()

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y
        main = self.writer.main_view()
        if type(self).active:
            self.writer.write_elite(main)

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        return SurrogatePrediction.objective(
            value=np.zeros((len(test_x), 1), dtype=float)
        )


def _island_root(surrogate: Surrogate) -> Islands:
    problem = shared_accuracy_problem(2)
    algorithm = GA(
        CrossoverSBX(prob=0.9, eta=15),
        MutationPolynomial(eta=20),
        TournamentSelection(2),
        TruncationSelection(),
    )
    strategy = IndividualBasedStrategy(
        0.5,
        algorithm=algorithm,
        surrogate_manager=GlobalSurrogateManager(surrogate),
    )
    island = Optimizer(
        strategy=strategy,
        initializer=RandomInitializer(2, 2),
        termination=max_gen(1),
    )
    return Islands([island], problem=problem)


class _DynamicReaderSurrogate(Surrogate):
    @property
    def reads(self) -> tuple[str, ...]:
        return (f"archives.{self.read_name}",)

    def __init__(self) -> None:
        self.read_name = "main"

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y
        self.read_name = "ghost"
        self.archives[self.read_name]

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        return SurrogatePrediction.objective(
            value=np.zeros((len(test_x), 1), dtype=float)
        )


class _DynamicWriterSurrogate(Surrogate):
    lengths: ClassVar[list[int]] = []

    @property
    def writes(self) -> tuple[str, ...]:
        return (f"archives.{self.write_name}",)

    @property
    def reads(self) -> tuple[str, ...]:
        return ("archives.main",)

    def __init__(self) -> None:
        self.write_name = "elite"

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y
        main = self.archives["main"]
        self.archives[self.write_name] = main
        type(self).lengths.append(len(self.archives[self.write_name]))

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        return SurrogatePrediction.objective(
            value=np.zeros((len(test_x), 1), dtype=float)
        )


class _DynamicParentSurrogate(Surrogate):
    reads = ("archives.main",)
    active: ClassVar[bool] = False
    mode: ClassVar[str] = "read"

    def __init__(self) -> None:
        self.child = (
            _DynamicReaderSurrogate()
            if type(self).mode == "read"
            else _DynamicWriterSurrogate()
        )

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        del train_x, train_y
        if type(self).active:
            self.child.fit(np.empty((0, 1)), np.empty((0, 1)))

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        return SurrogatePrediction.objective(
            value=np.zeros((len(test_x), 1), dtype=float)
        )


def test_accuracy_copy_refuses_archive_write_from_a_nested_component(
    checked_runtime: Any,
) -> None:
    _ArchiveSurrogate.active = False
    root = _island_root(_ArchiveSurrogate())
    x = np.arange(6.0).reshape(-1, 1)
    y = x**2
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
        placed = runtime.optimizer.islands[0].strategy.surrogate_manager.surrogate
        _ArchiveSurrogate.active = True
        with pytest.raises(ConfigurationError) as refused:
            KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(placed, x, y)
        assert refused.value.code == "archive_write_outside_step"
        assert "archive 'elite'" in str(refused.value)
    _ArchiveSurrogate.active = False


def test_accuracy_copy_refuses_a_dynamic_read_of_a_missing_archive(
    checked_runtime: Any,
) -> None:
    _DynamicParentSurrogate.active = False
    _DynamicParentSurrogate.mode = "read"
    root = _island_root(_DynamicParentSurrogate())
    x = np.arange(6.0).reshape(-1, 1)
    y = x**2
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
        placed = runtime.optimizer.islands[0].strategy.surrogate_manager.surrogate
        _DynamicParentSurrogate.active = True
        with pytest.raises(ConfigurationError) as refused:
            KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(placed, x, y)
        assert refused.value.code == "unknown_archive_name"
        assert "ghost" in str(refused.value)
    _DynamicParentSurrogate.active = False


def test_accuracy_copy_keeps_a_dynamic_new_archive_local(
    checked_runtime: Any,
) -> None:
    _DynamicParentSurrogate.active = False
    _DynamicParentSurrogate.mode = "write"
    _DynamicWriterSurrogate.lengths.clear()
    root = _island_root(_DynamicParentSurrogate())
    x = np.arange(6.0).reshape(-1, 1)
    y = x**2
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
        placed = runtime.optimizer.islands[0].strategy.surrogate_manager.surrogate
        object.__setattr__(placed.child, "write_name", "ghost")
        _DynamicParentSurrogate.active = True
        KFoldAccuracyEvaluator(metrics=[RMSE()], n_splits=3).evaluate(placed, x, y)
        assert len(_DynamicWriterSurrogate.lengths) == 3
        assert all(length > 0 for length in _DynamicWriterSurrogate.lengths)
        assert "ghost" not in runtime.optimizer.islands[0].observation.archives
    _DynamicParentSurrogate.active = False
