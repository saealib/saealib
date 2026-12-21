"""Arrivals of other plans that a commit point polls while it waits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.narrowing import root_strategy
from test_driver import ScoreColumns, Strategy, _make, _settle
from test_driver_refill import PollEvaluator
from test_driver_refill import _make as _refill_make

from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import StepStatus
from saealib.execution.transition import (
    EvaluateRequest,
    EvaluationOutcome,
    Transition,
    TransitionContext,
)
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    SURROGATE,
)
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN


class Asker(Transition):
    """Ask for the rows it was built with and keep the outcome."""

    def __init__(self, ids: Any) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.outcomes: list[EvaluationOutcome] = []

    def apply(self, tctx: TransitionContext) -> Any:
        outcome = yield EvaluateRequest(self.ids)
        self.outcomes.append(outcome)


def _predicted(runtime: Any) -> np.ndarray:
    population = runtime.optimization.published.population
    ids = np.asarray(
        population.get_array("id")[: len(population)], dtype=np.int64
    ).copy()
    population.update_array(
        OBJECTIVE_SOURCE_COLUMN,
        np.full(len(population), OBJECTIVE_SOURCE_CODES[SURROGATE], dtype=np.uint8),
    )
    return ids


def _abandoned(runtime: Any) -> tuple[Any, np.ndarray]:
    """Begin a trial, issue its plan, and roll the trial back."""
    step = runtime.optimization.step_index
    trial = runtime.optimization._begin(step, None, None)
    runtime.optimization._propose(trial)
    entry = runtime.optimization._plan_of(trial)
    assert entry is not None
    runtime.optimization._issue(trial, entry)
    ids = np.asarray(entry.plan.requests[0].candidate_ids, dtype=np.int64).copy()
    runtime._undo_attempt()
    runtime.optimization._memory.pop(step, None)
    return entry.ticket, ids


def _replayed(runtime: Any) -> list[Any]:
    return [
        arrival
        for arrival in runtime.ledger.rewind()
        if runtime.optimization._arrival_plan(arrival) is not None
    ]


def _replace(runtime: Any, ids: np.ndarray, position: str = "strategy.target") -> Asker:
    transition = Asker(ids)
    runtime.request(ReplaceComponent(position, ScoreColumns(), transition))
    return transition


def test_the_commit_point_leaves_a_foreign_arrival_to_the_next_trial() -> None:
    runtime = _make(Strategy(n=6), max_pending=6)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        ticket, foreign_ids = _abandoned(runtime)
        ids = _predicted(runtime)
        transition = _replace(runtime, ids)
        archive = set(
            np.asarray(
                runtime.optimization.published.archive.get_array("id")[
                    : len(runtime.optimization.published.archive)
                ]
            ).tolist()
        )
        runtime._commit_point()
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
        replayed = _replayed(runtime)
        assert [arrival for arrival in replayed if arrival.ticket is ticket]
        assert not any(
            runtime.optimization._arrival_plan(arrival) is None for arrival in replayed
        )
        assert (
            not set(foreign_ids.tolist())
            & set(
                np.asarray(
                    runtime.optimization.published.archive.get_array("id")[
                        : len(runtime.optimization.published.archive)
                    ]
                ).tolist()
            )
            - archive
        )
        del ticket
    finally:
        runtime.close()


def test_a_failed_trial_keeps_the_foreign_arrival_for_its_retry() -> None:
    runtime = _make(Strategy(n=6), max_pending=6)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        ticket, foreign_ids = _abandoned(runtime)
        _replace(runtime, _predicted(runtime))
        runtime._commit_point()
        assert [arrival for arrival in _replayed(runtime) if arrival.ticket is ticket]
        root_strategy(runtime, Strategy).fail_apply_on[2] = RuntimeError(
            "the delivery failed"
        )
        with pytest.raises(RuntimeError):
            _settle(runtime)
        assert [arrival for arrival in _replayed(runtime) if arrival.ticket is ticket]
        assert _settle(runtime) is StepStatus.ADVANCED
        assert [
            arrival for arrival in _replayed(runtime) if arrival.ticket is ticket
        ] == []
        del foreign_ids
    finally:
        runtime.close()


def _refill_archive(transitioned: bool) -> list[int]:
    runtime = _refill_make(_refill_node(), PollEvaluator(delay=0), max_pending=2)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        ticket, ids = _abandoned(runtime)
        if transitioned:
            _replace(runtime, _predicted(runtime), position="strategy.recorder")
            runtime._commit_point()
            assert [
                arrival for arrival in _replayed(runtime) if arrival.ticket is ticket
            ]
        else:
            del ids
        runtime.step()
        if transitioned:
            assert any(
                arrival.ticket is ticket for arrival in runtime.optimization._arrivals
            )
        archive = runtime.optimization.published.archive
        return sorted(np.asarray(archive.get_array("id")[: len(archive)]).tolist())
    finally:
        runtime.close()


def test_a_refilling_run_keeps_what_the_run_without_the_transition_keeps() -> None:
    assert _refill_archive(True) == _refill_archive(False)


def test_the_trial_after_the_commit_point_archives_what_the_flow_archives() -> None:
    plain = _make(Strategy(n=6), max_pending=6)
    transitioned = _make(Strategy(n=6), max_pending=6)
    try:
        assert _settle(plain) is StepStatus.ADVANCED
        _abandoned(plain)
        assert _settle(plain) is StepStatus.ADVANCED

        assert _settle(transitioned) is StepStatus.ADVANCED
        ticket, ids = _abandoned(transitioned)
        _replace(transitioned, _predicted(transitioned))
        assert _settle(transitioned) is StepStatus.ADVANCED
        assert set(ids.tolist()) <= set(
            np.asarray(
                transitioned.optimization.published.archive.get_array("id")[
                    : len(transitioned.optimization.published.archive)
                ]
            ).tolist()
        )
        assert sorted(
            np.asarray(
                plain.optimization.published.archive.get_array("id")[
                    : len(plain.optimization.published.archive)
                ]
            ).tolist()
        ) == sorted(
            np.asarray(
                transitioned.optimization.published.archive.get_array("id")[
                    : len(transitioned.optimization.published.archive)
                ]
            ).tolist()
        )
        del ticket
    finally:
        plain.close()
        transitioned.close()


def test_a_request_splits_while_the_orphans_hold_every_slot() -> None:
    runtime = _make(Strategy(n=6), max_pending=2, max_reserved_fe=3)
    try:
        assert _settle(runtime) is StepStatus.ADVANCED
        _abandoned(runtime)
        ids = _predicted(runtime)
        transition = Asker(ids)
        runtime.request(ReplaceComponent("strategy.target", ScoreColumns(), transition))
        runtime._commit_point()
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
        sizes = [len(request.candidate_ids) for request in runtime.evaluator.submitted]
        assert max(sizes) <= 3
    finally:
        runtime.close()


def _refill_node() -> Any:
    from test_driver_refill import Node

    return Node(n=2)
