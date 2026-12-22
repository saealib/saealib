"""Acquisition roles inside the driven runtime.

An acquisition child of a strategy draws from the generator of its own position
unless the caller passes one, and records its role calls at its own and its
children's positions in call order.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
from test_driver import Strategy, _make

from saealib.acquisition.base import CompositeAcquisition
from saealib.acquisition.ehvi import EHVIAcquisition
from saealib.acquisition.mean import MeanPrediction
from saealib.acquisition.parego import ParEGOAcquisition
from saealib.execution.driving import StepStatus
from saealib.population import Archive, PopulationAttribute
from saealib.surrogate.prediction import PredictionChannel, SurrogatePrediction

CANDIDATES = np.array([[0.1, 0.2], [0.3, 0.4]])
PREDICTION = SurrogatePrediction(
    {
        "objective": PredictionChannel(np.array([[1.0], [2.0]])),
        "constraint": PredictionChannel(np.array([[0.5], [0.25]])),
    }
)
MOO_PREDICTION = SurrogatePrediction(
    {
        "objective": PredictionChannel(
            np.array([[0.5, 1.0], [1.5, 0.5]]),
            std=np.array([[0.25, 0.25], [0.25, 0.25]]),
        )
    }
)


def _archive() -> Archive:
    attributes = [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (2,)),
    ]
    archive = Archive(attributes, init_capacity=6)
    for row in range(3):
        archive.add(
            x=np.array([0.1 * row, -0.1 * row]),
            f=np.array([float(row), 1.0 - 0.5 * row]),
        )
    return archive


def _first_score(scores: list[np.ndarray]) -> np.ndarray:
    return scores[0]


class Drawing(Strategy):
    """A strategy that holds two pointwise acquisition children."""

    def __init__(self) -> None:
        super().__init__()
        self.first = ParEGOAcquisition(alpha=0.1)
        self.second = ParEGOAcquisition(alpha=0.1)
        self.streams: dict[str, np.random.Generator] = {}
        self.references: dict[str, object] = {}
        self.progress = None

    def _propose(self, population, progress, limit):
        self.progress = progress
        test_archive = _archive()
        for name in ("first", "second"):
            acquisition = getattr(self, name)
            self.streams[name] = copy.deepcopy(acquisition.rng)
            self.references[name] = acquisition.prepare(test_archive, progress=progress)
        return super()._propose(population, progress, limit)


class Composite(Strategy):
    """A strategy that holds one composite acquisition over two children."""

    def __init__(self) -> None:
        super().__init__()
        self.acquisition = CompositeAcquisition(
            {"objective": MeanPrediction(), "constraint": MeanPrediction()},
            _first_score,
        )

    def _propose(self, population, progress, limit):
        self.acquisition.evaluate(CANDIDATES, PREDICTION, _archive(), progress=progress)
        return super()._propose(population, progress, limit)


class Pointwise(Strategy):
    """A strategy that holds one pointwise acquisition prepared by evaluate."""

    def __init__(self) -> None:
        super().__init__()
        self.acquisition = MeanPrediction()

    def _propose(self, population, progress, limit):
        self.acquisition.evaluate(CANDIDATES, PREDICTION, _archive(), progress=progress)
        return super()._propose(population, progress, limit)


def _records(runtime, role: str) -> list[tuple[str, str, str]]:
    """Return (position, method, status) of the trace records of one role."""
    return [
        (str(record.position), record.method, record.status)
        for record in runtime.hooks.trace or []
        if record.role == role
    ]


def test_two_acquisition_positions_draw_from_their_own_streams() -> None:
    node = Drawing()
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        assert node.first.rng is not node.second.rng
        for name in ("first", "second"):
            acquisition = getattr(node, name)
            expected = ParEGOAcquisition(alpha=0.1).prepare(
                _archive(), rng=node.streams[name], progress=node.progress
            )
            np.testing.assert_array_equal(
                np.asarray(node.references[name][1]), np.asarray(expected[1])
            )
            assert acquisition.rng is not node.streams[name]
        assert not np.array_equal(
            np.asarray(node.references["first"][1]),
            np.asarray(node.references["second"][1]),
        )
    finally:
        runtime.close()


class _AcquisitionNode(Strategy):
    def __init__(self, acquisition: Any) -> None:
        super().__init__()
        self.acquisition = acquisition
        self.result: Any = None

    def _propose(self, population: Any, progress: Any, limit: Any) -> Any:
        self.result = self.acquisition.evaluate(
            CANDIDATES,
            MOO_PREDICTION,
            _archive(),
            progress=progress,
        )
        return super()._propose(population, progress, limit)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda rng: ParEGOAcquisition(alpha=0.1, rng=rng), id="parego"),
        pytest.param(lambda rng: EHVIAcquisition(n_samples=16, rng=rng), id="ehvi"),
    ],
)
def test_run_bound_stream_replaces_the_constructor_rng(factory: Any) -> None:
    outputs = []
    for seed in (1, 999):
        acquisition = factory(np.random.default_rng(seed))
        held = copy.deepcopy(acquisition._rng.bit_generator.state)
        node = _AcquisitionNode(acquisition)
        runtime = _make(node)
        try:
            assert runtime.step() is StepStatus.ADVANCED
            assert node.result is not None
            outputs.append(np.asarray(node.result.scores))
            assert acquisition._rng.bit_generator.state == held
        finally:
            runtime.close()
    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_an_explicit_generator_leaves_the_bound_stream_alone() -> None:
    node = Drawing()
    runtime = _make(node)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        archive = _archive()
        held = copy.deepcopy(node.first.rng.bit_generator.state)
        explicit = np.random.default_rng(5)
        result = node.first.prepare(archive, rng=explicit, progress=node.progress)
        expected = ParEGOAcquisition(alpha=0.1).prepare(
            archive, rng=np.random.default_rng(5), progress=node.progress
        )
        np.testing.assert_array_equal(np.asarray(result[1]), np.asarray(expected[1]))
        assert node.first.rng.bit_generator.state == held
    finally:
        runtime.close()


def test_a_composite_records_at_its_own_and_its_children_positions() -> None:
    node = Composite()
    runtime = _make(node, trace=True)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        position = runtime.tree.position_of(node.acquisition)
        first = runtime.tree.position_of(node.acquisition.acquisitions["objective"])
        second = runtime.tree.position_of(node.acquisition.acquisitions["constraint"])
        assert {str(first), str(second)} != {str(position)}
        assert _records(runtime, "acquisition") == [
            (str(position), "evaluate", "ok"),
            (str(position), "prepare", "ok"),
            (str(first), "prepare", "ok"),
            (str(second), "prepare", "ok"),
            (str(first), "evaluate", "ok"),
            (str(second), "evaluate", "ok"),
        ]
    finally:
        runtime.close()


def test_evaluate_and_the_prepare_it_calls_record_at_one_position() -> None:
    node = Pointwise()
    runtime = _make(node, trace=True)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        position = runtime.tree.position_of(node.acquisition)
        trace = [
            record
            for record in runtime.hooks.trace or []
            if record.position == position
        ]
        assert [(record.role, record.method, record.status) for record in trace] == [
            ("acquisition", "evaluate", "ok"),
            ("acquisition", "prepare", "ok"),
        ]
        evaluate, prepare = trace
        assert prepare.parent == evaluate.sequence
    finally:
        runtime.close()
