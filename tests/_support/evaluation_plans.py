"""Evaluation plan builders for scripted strategy proposals."""

from __future__ import annotations

from typing import Any

import numpy as np

from saealib.execution._ledger import EvaluationPlan, PlannedEvaluation
from saealib.planning import EvaluationPlanner
from saealib.population import Population


def two_request_plan(strategy: Any, offspring: Population) -> EvaluationPlan:
    ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(candidate_ids=ids[:2]),
            PlannedEvaluation(candidate_ids=ids[2:]),
        )
    )


def replicated_request_plan(strategy: Any, offspring: Population) -> EvaluationPlan:
    ids = np.asarray(offspring.get_array("id")[: len(offspring)], dtype=np.int64)
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(
                candidate_ids=ids,
                replicates=2,
                metadata={"replicate": 0, "plan_id": 1},
            ),
        )
    )


def promotion_plan(ids: Any) -> EvaluationPlan:
    """Return a plan that promotes rows from the low to a higher fidelity."""
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(
                candidate_ids=np.asarray(ids, dtype=np.int64),
                fidelity=0,
                metadata={"next_fidelity": 1, "promotion_count": 1},
            ),
        ),
        completion_rule="fidelity_promotion",
    )


def promotion_request_plan(strategy: Any, offspring: Population) -> EvaluationPlan:
    """Return the promotion plan of one proposal."""
    return promotion_plan(offspring.get_array("id")[: len(offspring)])


def replication_plan(ids: np.ndarray, *, replicates: int = 2) -> EvaluationPlan:
    """Return a plan with one request evaluated several times."""
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(
                candidate_ids=ids,
                replicates=replicates,
                metadata={"replicate": 0},
            ),
        )
    )


class EmptyPlan(EvaluationPlanner):
    """Plan nothing: the proposal's new candidates stay out of the archives."""

    def plan(self, candidates, acquisition, *, limit=None, ratio=None, k=None):
        del candidates, acquisition, limit, ratio, k
        return EvaluationPlan()


class SplitPlanner(EvaluationPlanner):
    """Ask for the candidates in two requests."""

    def plan(self, candidates, acquisition, *, limit=None, ratio=None, k=None):
        del acquisition, limit, ratio, k
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        split = (len(ids) + 1) // 2
        return EvaluationPlan(
            requests=(
                PlannedEvaluation(candidate_ids=ids[:split]),
                PlannedEvaluation(candidate_ids=ids[split:]),
            )
        )


class FidelityPlanPlanner(EvaluationPlanner):
    """Return fidelity or promotion plans without the unavailable planners."""

    _requires_acquisition_scores = False

    def __init__(
        self,
        fidelity: int | None = 0,
        next_fidelity: int | None = None,
        *,
        promotion_count: int | None = None,
        promotion_fraction: float = 0.5,
    ) -> None:
        self.fidelity = fidelity
        self.next_fidelity = next_fidelity
        self.promotion_count = promotion_count
        self.promotion_fraction = promotion_fraction

    def plan(
        self,
        candidates: Population,
        acquisition: Any,
        *,
        limit: int | None = None,
        ratio: float | None = None,
        k: int | None = None,
    ) -> EvaluationPlan:
        del acquisition, limit, ratio, k
        ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
        if not len(ids):
            return EvaluationPlan()
        if self.next_fidelity is None:
            return EvaluationPlan(
                requests=(PlannedEvaluation(candidate_ids=ids, fidelity=self.fidelity),)
            )
        metadata: Any = {
            "next_fidelity": self.next_fidelity,
            "promotion_count": self.promotion_count,
            "promotion_fraction": self.promotion_fraction,
        }
        return EvaluationPlan(
            requests=(
                PlannedEvaluation(
                    candidate_ids=ids,
                    fidelity=self.fidelity,
                    metadata=metadata,
                ),
            ),
            completion_rule="fidelity_promotion",
        )


class PromotionHolder(EvaluationPlanner):
    """Hold the promotion planner a test hands it and plan nothing."""

    def __init__(self, planner: Any) -> None:
        self.planner = planner

    def plan(self, candidates, acquisition, *, limit=None, ratio=None, k=None):
        del candidates, acquisition, limit, ratio, k
        return EvaluationPlan()


class ContractPlanner(EvaluationPlanner):
    """Return the plan a test builds from the candidate ids."""

    def __init__(self, build: Any) -> None:
        self.build = build

    def plan(self, candidates, acquisition, *, limit=None, ratio=None, k=None):
        del acquisition, limit, ratio, k
        return self.build(np.asarray(candidates.get_array("id"), dtype=np.int64))


def grouped_plan(*groups: Any) -> EvaluationPlan:
    return EvaluationPlan(
        requests=tuple(
            PlannedEvaluation(candidate_ids=np.asarray(group, dtype=np.int64))
            for group in groups
        )
    )


def repeated_evaluation_plan(ids: Any) -> EvaluationPlan:
    """Return a plan that evaluates every row twice."""
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(
                candidate_ids=np.asarray(ids, dtype=np.int64),
                replicates=2,
                metadata={"replicate": 0},
            ),
        )
    )
