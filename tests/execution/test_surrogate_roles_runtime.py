"""Surrogate and constraint-handler roles inside the driven runtime.

A surrogate or handler child of a strategy records each role call at its own
position, and a per-objective surrogate records at its children's positions
too.
"""

from __future__ import annotations

import numpy as np
from _support.driven_runtimes import scripted_runtime
from _support.strategy_nodes import ScriptedStrategy

from saealib.execution.driving import StepStatus
from saealib.problem.constraint import InequalityConstraint
from saealib.repair import GradientRepair
from saealib.surrogate.per_objective import PerObjectiveSurrogate
from saealib.surrogate.rbf import RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel
from saealib.surrogate.sklearn_surrogate import SklearnSVCClassificationSurrogate

X = np.array(
    [
        [-1.0, -1.0],
        [-1.0, 1.0],
        [0.0, 0.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [0.5, 0.25],
        [0.25, -0.5],
        [-0.5, 0.25],
    ]
)
Y = np.sum(X**2, axis=1)[:, None]
LABELS = np.array([0, 1, 0, 1, 0, 1, 0, 1])
TEST = np.array([[0.1, 0.2], [0.3, 0.4]])
BOUNDS = (np.full(2, -2.0), np.full(2, 2.0))
CONSTRAINTS = [InequalityConstraint(lambda x: float(np.sum(x) - 0.5))]


class SurrogateAndRepair(ScriptedStrategy):
    """A strategy that holds one surrogate and one repair as direct children."""

    def __init__(self) -> None:
        super().__init__()
        self.model = RBFSurrogate(GaussianKernel())
        self.repair_part = GradientRepair()

    def _propose(self, population, progress, limit):
        self.model.fit(X, Y)
        self.model.predict(TEST)
        self.repair_part.repair(
            np.array([1.0, 1.0]),
            constraints=CONSTRAINTS,
            lb=BOUNDS[0],
            ub=BOUNDS[1],
        )
        return super()._propose(population, progress, limit)


class Classifier(ScriptedStrategy):
    """A strategy that holds a comparison surrogate as a direct child."""

    def __init__(self) -> None:
        super().__init__()
        self.classifier = SklearnSVCClassificationSurrogate(random_state=7)

    def _propose(self, population, progress, limit):
        self.classifier.fit(X, LABELS)
        self.classifier.predict(TEST)
        return super()._propose(population, progress, limit)


class PerObjective(ScriptedStrategy):
    """A strategy that holds a per-objective surrogate as a direct child."""

    def __init__(self) -> None:
        super().__init__()
        self.model = PerObjectiveSurrogate(
            [RBFSurrogate(GaussianKernel()), RBFSurrogate(GaussianKernel())]
        )

    def _propose(self, population, progress, limit):
        self.model.fit(X, np.column_stack([Y, Y + 1]))
        self.model.predict(TEST)
        return super()._propose(population, progress, limit)


def _records(runtime, role: str) -> list[tuple[str, str, str]]:
    """Return (position, method, status) of the trace records of one role."""
    return [
        (str(record.position), record.method, record.status)
        for record in runtime.hooks.trace or []
        if record.role == role
    ]


def test_a_surrogate_and_a_repair_record_at_their_positions() -> None:
    root = SurrogateAndRepair()
    runtime = scripted_runtime(root, trace=True)
    events: list[tuple[str, str, str]] = []
    runtime.hooks.subscribe(
        lambda event: events.append((str(event.position), event.method, event.phase)),
        role="surrogate",
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        model_position = runtime.tree.position_of(root.model)
        repair_position = runtime.tree.position_of(root.repair_part)
        assert _records(runtime, "surrogate") == [
            (str(model_position), "fit", "ok"),
            (str(model_position), "predict", "ok"),
        ]
        assert _records(runtime, "repair") == [
            (str(repair_position), "repair", "ok"),
        ]
        assert [item for item in events if item[2] == "before"] == [
            (str(model_position), "fit", "before"),
            (str(model_position), "predict", "before"),
        ]
    finally:
        runtime.close()


def test_predict_and_predict_proba_record_in_call_order() -> None:
    root = Classifier()
    runtime = scripted_runtime(root, trace=True)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        position = runtime.tree.position_of(root.classifier)
        trace = [
            record
            for record in runtime.hooks.trace or []
            if record.position == position
        ]
        assert [(record.role, record.method, record.status) for record in trace] == [
            ("surrogate", "fit", "ok"),
            ("surrogate", "predict", "ok"),
            ("comparison_surrogate", "predict_proba", "ok"),
        ]
        predict, proba = trace[1], trace[2]
        assert proba.parent == predict.sequence
    finally:
        runtime.close()


def test_a_per_objective_surrogate_records_at_its_own_and_its_children_positions() -> (
    None
):
    root = PerObjective()
    runtime = scripted_runtime(root, trace=True)
    try:
        assert runtime.step() is StepStatus.ADVANCED
        model_position = runtime.tree.position_of(root.model)
        children = [runtime.tree.position_of(item) for item in root.model.surrogates]
        assert len({str(child) for child in children}) == 2
        assert all(str(child).startswith(str(model_position)) for child in children)
        assert _records(runtime, "surrogate") == [
            (str(model_position), "fit", "ok"),
            (str(children[0]), "fit", "ok"),
            (str(children[1]), "fit", "ok"),
            (str(model_position), "predict", "ok"),
            (str(children[0]), "predict", "ok"),
            (str(children[1]), "predict", "ok"),
        ]
    finally:
        runtime.close()
