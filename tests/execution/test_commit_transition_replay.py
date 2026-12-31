"""Arrivals of other plans that a commit point polls while it waits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import ScoreColumns
from _support.driven_runtimes import polling_runtime as _refill_make
from _support.driven_runtimes import scripted_runtime
from _support.narrowing import root_strategy
from _support.polling_evaluators import PollEvaluator
from _support.runtime_control import (
    abandon_issued_trial,
    replayed_arrivals,
    settle_runtime,
)
from _support.state_checks import mark_predicted_rows as _predicted
from _support.strategy_nodes import ScriptedStrategy

from saealib.execution.commit import ReplaceComponent
from saealib.execution.driving import StepStatus
from saealib.execution.transition import (
    EvaluateRequest,
    EvaluationOutcome,
    Transition,
    TransitionContext,
)


class Asker(Transition):
    """Ask for the rows it was built with and keep the outcome."""

    def __init__(self, ids: Any) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.outcomes: list[EvaluationOutcome] = []

    def apply(self, tctx: TransitionContext) -> Any:
        outcome = yield EvaluateRequest(self.ids)
        self.outcomes.append(outcome)


def _replace(runtime: Any, ids: np.ndarray, position: str = "strategy.target") -> Asker:
    transition = Asker(ids)
    runtime.request(ReplaceComponent(position, ScoreColumns(), transition))
    return transition


def test_the_commit_point_leaves_a_foreign_arrival_to_the_next_trial() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6), max_pending=6)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ticket, foreign_ids = abandon_issued_trial(runtime)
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
        replayed = replayed_arrivals(runtime)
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
    runtime = scripted_runtime(ScriptedStrategy(n=6), max_pending=6)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ticket, foreign_ids = abandon_issued_trial(runtime)
        _replace(runtime, _predicted(runtime))
        runtime._commit_point()
        assert [
            arrival
            for arrival in replayed_arrivals(runtime)
            if arrival.ticket is ticket
        ]
        root_strategy(runtime, ScriptedStrategy).fail_apply_on[2] = RuntimeError(
            "the delivery failed"
        )
        with pytest.raises(RuntimeError):
            settle_runtime(runtime)
        assert [
            arrival
            for arrival in replayed_arrivals(runtime)
            if arrival.ticket is ticket
        ]
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert [
            arrival
            for arrival in replayed_arrivals(runtime)
            if arrival.ticket is ticket
        ] == []
        del foreign_ids
    finally:
        runtime.close()


def _refill_archive(transitioned: bool) -> list[int]:
    runtime = _refill_make(_refill_node(), PollEvaluator(delay=0), max_pending=2)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ticket, ids = abandon_issued_trial(runtime)
        if transitioned:
            _replace(runtime, _predicted(runtime), position="strategy.recorder")
            runtime._commit_point()
            assert [
                arrival
                for arrival in replayed_arrivals(runtime)
                if arrival.ticket is ticket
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
    plain = scripted_runtime(ScriptedStrategy(n=6), max_pending=6)
    transitioned = scripted_runtime(ScriptedStrategy(n=6), max_pending=6)
    try:
        assert settle_runtime(plain) is StepStatus.ADVANCED
        abandon_issued_trial(plain)
        assert settle_runtime(plain) is StepStatus.ADVANCED

        assert settle_runtime(transitioned) is StepStatus.ADVANCED
        ticket, ids = abandon_issued_trial(transitioned)
        _replace(transitioned, _predicted(transitioned))
        assert settle_runtime(transitioned) is StepStatus.ADVANCED
        assert set(ids.tolist()) <= set(
            np.asarray(
                transitioned.optimization.published.archive.get_array("id")[
                    : len(transitioned.optimization.published.archive)
                ]
            ).tolist()
        )

        def rows(runtime: Any) -> list[tuple[Any, ...]]:
            archive = runtime.optimization.published.archive
            count = len(archive)
            return sorted(
                zip(
                    np.asarray(archive.get_array("x")[:count]).round(12).tolist(),
                    np.asarray(archive.get_array("f")[:count]).round(12).tolist(),
                    archive.get_array("id")[:count].tolist(),
                )
            )

        plain_rows = rows(plain)
        transitioned_rows = rows(transitioned)
        assert [row[:2] for row in plain_rows] == [row[:2] for row in transitioned_rows]
        assert len({row[2] for row in plain_rows}) == len(plain_rows)
        del ticket
    finally:
        plain.close()
        transitioned.close()


def test_a_request_splits_while_the_orphans_hold_every_slot() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6), max_pending=2, max_reserved_fe=3)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        abandon_issued_trial(runtime)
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
    from _support.strategy_nodes import RefillingStrategy

    return RefillingStrategy(n=2)
