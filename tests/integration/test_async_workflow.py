from typing import Any, cast

import numpy as np

from saealib.context import OptimizationState
from saealib.core.contracts import (
    ComponentContract,
    FeedbackBatch,
    FeedbackContract,
    LifecycleContract,
)
from saealib.core.state import PROPOSALS_CURRENT, StatePatch, StateView
from saealib.execution import (
    EvaluationHandle,
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
    Evaluator,
    SerialEvaluator,
)
from saealib.policies.evaluation import (
    FidelityPromotion,
    RepeatedEvaluation,
)
from saealib.policies.feedback import TrueOnlyFeedback
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.stages import (
    ArchiveUpdateStage,
    EvaluationAcknowledgeStage,
    EvaluationApplyStage,
    EvaluationCollectStage,
    EvaluationPlanStage,
    EvaluationSubmitStage,
    FeedbackStage,
    TellStage,
)

ATTRS = [
    PopulationAttribute("id", np.int64, (), -1),
    PopulationAttribute("x", np.float64, (1,)),
    PopulationAttribute("f", np.float64, (1,)),
    PopulationAttribute("g", np.float64, (0,)),
    PopulationAttribute("cv", np.float64, (), 0.0),
]


class ReattachEvaluator(Evaluator):
    def __init__(self):
        self.acknowledged = []

    def evaluate_batch(self, x, problem):
        return SerialEvaluator().evaluate_batch(x, problem)

    def submit(self, request, problem):
        return EvaluationHandle(
            request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(request, problem),
        )

    def collect(self, handle, *, wait=True):
        if handle._acknowledged_sequence >= 0:
            return []
        request, problem = handle.backend_token
        result = SerialEvaluator().evaluate_batch(request.x, problem)
        result.candidate_ids = request.candidate_ids
        result.__post_init__()
        handle._delivered_sequence = 0
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.COMPLETED,
                request.candidate_ids,
                result,
                sequence=0,
            )
        ]

    def acknowledge(self, handle, sequence):
        self.acknowledged.append((int(handle.request_id), sequence))
        handle._acknowledged_sequence = sequence

    def can_reattach(self, pending):
        return True

    def reattach(self, pending, problem):
        return EvaluationHandle(
            pending.request.request_id,
            EvaluationStatus.PENDING,
            backend_token=(pending.request, problem),
        )


class FidelityValueEvaluator(ReattachEvaluator):
    def collect(self, handle, *, wait=True):
        return _add_fidelity_value(super().collect(handle, wait=wait), handle)


def _add_fidelity_value(updates, handle):
    if not updates:
        return updates
    request, _ = handle.backend_token
    fidelity = float(request.metadata.get("fidelity", 0))
    if fidelity == 0:
        return updates
    update = updates[0]
    assert update.result is not None
    result = EvaluationResult(
        update.result.f + fidelity * 10.0,
        update.result.g,
        update.result.cv,
        candidate_ids=update.candidate_ids,
    )
    return [
        EvaluationUpdate(
            update.request_id,
            update.status,
            update.candidate_ids,
            result,
            update.error,
            update.sequence,
        )
    ]


def make_state():
    problem = Problem(
        func=lambda x: np.array([x[0]]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    population = Population(ATTRS, 2)
    population._extend_internal(
        {
            "id": np.array([10, 11], dtype=np.int64),
            "x": np.array([[0.2], [0.1]], dtype=np.float64),
            "f": np.full((2, 1), np.nan),
            "g": np.empty((2, 0)),
            "cv": np.zeros(2),
        },
        preserve_ids=True,
    )
    state = OptimizationState(
        problem=problem,
        population=population,
        archive=Archive(ATTRS, 2),
        pareto_archive=ParetoArchive(ATTRS, 2, direction=np.array([-1.0])),
        rng=np.random.default_rng(0),
        offspring=population,
    )
    state.set_state(PROPOSALS_CURRENT, 0)
    return state


def test_repeated_sync_plan_uses_the_same_terminal_lifecycle():
    class Algorithm:
        def __init__(self):
            self.tell_count = 0

        def tell(self, feedback: FeedbackBatch, view: StateView) -> StatePatch:
            del feedback, view
            self.tell_count += 1
            return StatePatch(writes={})

    state = make_state()
    algorithm = Algorithm()
    evaluator = ReattachEvaluator()
    state = EvaluationPlanStage(RepeatedEvaluation(2)).execute(state)
    state = EvaluationSubmitStage(evaluator).execute(state)
    state = EvaluationCollectStage(evaluator).execute(state)
    state = EvaluationApplyStage().execute(state)
    state = ArchiveUpdateStage().execute(state)
    state = FeedbackStage(TrueOnlyFeedback()).execute(state)
    state = TellStage(cast(Any, algorithm)).execute(state)
    state = EvaluationAcknowledgeStage(evaluator).execute(state)

    assert algorithm.tell_count == 1
    assert state.fe == 4
    assert state.evaluation_plan is None


def test_sync_fidelity_promotion_delays_feedback_until_final_request():
    class Algorithm:
        def __init__(self):
            self.told = []

        def contract(self):
            return ComponentContract(
                lifecycle=LifecycleContract(
                    feedback=FeedbackContract(accepted_channels=frozenset({"true"}))
                )
            )

        def tell(self, feedback: FeedbackBatch, view: StateView) -> StatePatch:
            del feedback
            self.told.append(view.context.offspring.get_array("id").tolist())
            return StatePatch(writes={})

    state = make_state()
    evaluator = FidelityValueEvaluator()
    algorithm = Algorithm()
    planner = FidelityPromotion(0, 1, promotion_count=1)
    state = EvaluationPlanStage(planner).execute(state)
    low = state.evaluation_request
    assert low is not None
    state = EvaluationSubmitStage(evaluator).execute(state)
    state = EvaluationCollectStage(evaluator).execute(state)
    assert state.evaluation_updates == []
    assert algorithm.told == []

    state = EvaluationPlanStage(planner).execute(state)
    assert state.evaluation_plan is not None
    high = state.evaluation_plan.requests[1]
    assert int(high.request_id) != int(low.request_id)
    np.testing.assert_array_equal(high.candidate_ids, [11])
    state = EvaluationSubmitStage(evaluator).execute(state)
    state = EvaluationCollectStage(evaluator).execute(state)
    assert state.evaluation_plan_state is not None
    assert len(state.evaluation_updates) == 1
    assert algorithm.told == []

    for stage in (
        EvaluationApplyStage(),
        ArchiveUpdateStage(),
        FeedbackStage(TrueOnlyFeedback()),
        TellStage(cast(Any, algorithm)),
        EvaluationAcknowledgeStage(evaluator),
    ):
        state = stage.execute(state)

    assert len(algorithm.told) == 1
    assert state.evaluation_plan is None
    assert state.pending_evaluations == {}
    assert state.evaluation_handles == {}
    assert sorted(evaluator.acknowledged) == [(0, 0), (1, 0)]
    assert state.offspring is not None
    np.testing.assert_allclose(state.offspring.get_array("f"), [[0.2], [10.1]])
    high_row = int(np.flatnonzero(state.archive.id == 11)[0])
    np.testing.assert_allclose(state.archive.f[high_row], [10.1])


# ---------------------------------------------------------------------------
# Async callbacks observe the run's own state ctx
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Direct asynchronous submission goes through the scheduler seam
# ---------------------------------------------------------------------------


_TracedArchiveF = (
    [4.1619431748],
    [5.349115342],
    [12.7456084538],
    [14.2740182641],
    [22.2798947913],
    [33.5641720644],
    [10.9133891647],
    [6.8222656604],
    [29.5381728472],
    [10.5005935066],
    [6.4227245782],
    [3.1447090519],
    [11.5420617674],
    [28.3170226572],
)
