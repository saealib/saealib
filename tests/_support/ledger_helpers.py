"""Shared ledger fixtures and one-shot evaluator scripts."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import numpy as np

from _support.ledger_evaluators import LedgerScriptedEvaluator
from _support.problems import constrained_sphere_problem
from _support.sticky import StickyList
from saealib.component.position import Position
from saealib.evaluation_planner import EvaluationPlan
from saealib.evaluator import (
    EvaluationErrorInfo,
    EvaluationHandle,
    EvaluationRequest,
    EvaluationStatus,
    EvaluationUpdate,
    Evaluator,
)
from saealib.execution._ledger import _EvaluationLedger
from saealib.population.genome import DenseVectorBatch
from saealib.problem import Problem


class CandidateRows:
    """Candidate rows whose genomes are ``[candidate_id, 0.0]``."""

    def __init__(self, candidate_ids: Any) -> None:
        self.ids = np.asarray(candidate_ids, dtype=np.int64)
        genomes = np.column_stack([self.ids, np.zeros(len(self.ids))]).astype(float)
        self.genomes = DenseVectorBatch(genomes)

    def get_array(self, name: str) -> np.ndarray:
        if name != "id":
            raise KeyError(name)
        return self.ids


def ledger_owner() -> Position:
    return Position.parse("strategy")


def assert_charged_within_limit(ledger: _EvaluationLedger) -> None:
    limit = getattr(ledger.problem, "hard_max_fe", None)
    if limit is not None:
        assert ledger.charged <= limit


def restore_ledger(
    state: Any, evaluator: Evaluator, problem: Problem
) -> _EvaluationLedger:
    return _EvaluationLedger.from_state(state, evaluator, {("", 0): problem})


class CheckedLedger(_EvaluationLedger):
    """Ledger wrapper that supplies its registered problem by default."""

    def issue(
        self,
        plan: EvaluationPlan,
        candidates: Any,
        *,
        owner: Position,
        step: int,
        problem: Any | None = None,
        hold: Any | None = None,
        adopt: Any | Iterable[Any] | None = None,
        terminal_on_failure: bool = False,
        aggregate: Any = None,
    ) -> Any:
        resolved = self.problem if problem is None else problem
        ticket = super().issue(
            plan,
            candidates,
            owner=owner,
            step=step,
            problem=resolved,
            hold=hold,
            adopt=adopt,
            terminal_on_failure=terminal_on_failure,
            aggregate=aggregate,
        )
        assert_charged_within_limit(self)
        return ticket

    def poll(self, *, wait: bool = False) -> list[Any]:
        arrivals = super().poll(wait=wait)
        assert_charged_within_limit(self)
        return arrivals

    def hold_budget(self, rows: int, *, problem: Any | None = None) -> Any:
        resolved = self.problem if problem is None else problem
        return super().hold_budget(rows, problem=resolved)

    def identities(
        self,
        plan: EvaluationPlan,
        candidates: Any,
        *,
        owner: Position,
        step: int,
        problem: Any | None = None,
    ) -> tuple[str | None, ...]:
        resolved = self.problem if problem is None else problem
        return super().identities(
            plan, candidates, owner=owner, step=step, problem=resolved
        )


def checked_ledger(evaluator: Evaluator, **kwargs: Any) -> CheckedLedger:
    hard_max_fe = kwargs.pop("hard_max_fe", None)
    problem = constrained_sphere_problem(hard_max_fe=hard_max_fe)
    kwargs.setdefault("on_failure", "skip")
    ledger = CheckedLedger(evaluator, problem, namespace="run-a", **kwargs)
    ledger.register_problem(Position.root(), problem)
    return ledger


def failed_update(request: EvaluationRequest, problem: Problem) -> EvaluationUpdate:
    del problem
    return EvaluationUpdate(
        request.request_id,
        EvaluationStatus.FAILED,
        np.empty(0, dtype=np.int64),
        None,
        EvaluationErrorInfo("Boom", "scripted failure"),
        0,
    )


class RetryingAttemptEvaluator(LedgerScriptedEvaluator):
    """Deliver the first attempt's blocks, then complete retries."""

    def __init__(self) -> None:
        super().__init__()
        self.rounds = 0
        self.attempts: list[tuple[int, tuple[tuple[int, int], ...]]] = StickyList()

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        self.attempts.append(
            (int(request.metadata.get("attempt", 0)), tuple(self.acknowledged))
        )
        return super().submit(request, problem)

    def collect(self, handle: EvaluationHandle, *, wait: bool = True):
        if self.available <= 0:
            return []
        self.available -= 1
        request, problem = handle.backend_token
        ids = np.asarray(request.candidate_ids, dtype=np.int64)
        if int(request.metadata.get("attempt", 0)) == 0:
            if self.rounds == 0:
                self.rounds = 1
                handle._delivered_sequence = 0
                return [
                    EvaluationUpdate(
                        request.request_id,
                        EvaluationStatus.FAILED,
                        ids,
                        None,
                        EvaluationErrorInfo("Boom", "failed without values"),
                        0,
                    )
                ]
            handle._delivered_sequence = 1
            return [
                EvaluationUpdate(
                    request.request_id,
                    EvaluationStatus.COMPLETED,
                    ids,
                    self._result(request, ids, problem),
                    None,
                    1,
                )
            ]
        result = self._result(request, ids, problem)
        handle._delivered_sequence = 0
        return [
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.COMPLETED,
                ids,
                result,
                None,
                0,
            )
        ]


def sequence_candidate_rows() -> Any:
    from saealib.population.genome import VariableLengthBatch

    return SimpleNamespace(
        ids=np.asarray([1, 2], dtype=np.int64),
        genomes=VariableLengthBatch([("a",), ("b", "a")]),
    )


class RefusingCandidateIdsEvaluator(LedgerScriptedEvaluator):
    """Refuse the submission whose candidate IDs are the chosen ones."""

    def __init__(self, refused: set[int]) -> None:
        super().__init__()
        self.refused = refused
        self.failure: BaseException = RuntimeError("the request cannot run")

    def submit(self, request: EvaluationRequest, problem: Problem) -> EvaluationHandle:
        if set(int(value) for value in request.candidate_ids) == self.refused:
            raise self.failure
        return super().submit(request, problem)
