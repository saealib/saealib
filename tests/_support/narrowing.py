"""Small typed narrowing helpers for test fixtures and callback payloads."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeVar

import numpy as np

from saealib.callback import Event
from saealib.component.position import Position
from saealib.execution._driver import _Runtime
from saealib.execution._ledger import (
    _PlanTicket,
    _ProblemRecord,
    _Request,
    _RequestState,
)
from saealib.execution.observation import OptimizationState

T = TypeVar("T")


def require(value: T | None, message: str = "expected a value") -> T:
    """Return *value* after asserting that a required test value is present."""
    assert value is not None, message
    return value


def event_context(event: Event) -> OptimizationState:
    """Return the optimization state an event carries at runtime."""
    context = event.ctx
    assert isinstance(context, OptimizationState)
    return context


def root_strategy(runtime: _Runtime, expected: type[T]) -> T:
    """Return the runtime root strategy after asserting its fixture type."""
    strategy = runtime.optimization.root.strategy
    assert isinstance(strategy, expected)
    return strategy


def random_state_tuple(value: object) -> tuple[Any, ...]:
    """Narrow the dict-typed NumPy stubs to the tuple state returned at runtime."""
    assert isinstance(value, tuple)
    return value


def plan_ticket(
    requests: Sequence[tuple[int, object]], *, step: int = 0
) -> _PlanTicket:
    """Build a real plan ticket whose requests carry the given IDs and rows."""
    ticket = _PlanTicket(
        ticket_id=0,
        step=step,
        owner=Position.root(),
        plan_serial=0,
    )
    for index, (request_id, candidate_ids) in enumerate(requests):
        ids = np.asarray(candidate_ids, dtype=np.int64)
        ticket.requests.append(
            _Request(
                ticket=ticket,
                request_index=index,
                replicate=0,
                step=step,
                owner=ticket.owner,
                problem_record=_ProblemRecord(None, ("", 0)),
                plan_serial=0,
                candidate_ids=ids,
                payload=None,
                fidelity=None,
                metadata={},
                identity=None,
                input_digest="",
                request_id=np.int64(request_id),
                estimated_cost=0.0,
                unit_cost=0.0,
                external_id=f"request-{index}",
                attempt=0,
                state=_RequestState.WAITING,
                rows=ids,
                row_indices=np.arange(len(ids), dtype=np.intp),
                payload_rows=None,
                reserved_cost=0.0,
                charged_before=0,
                charged_after=0,
            )
        )
    return ticket
