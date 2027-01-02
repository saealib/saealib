"""Record committed publications and delivered results into a History container.

The runtime owns a plain :class:`~saealib.execution.history.History` and calls
the record functions here once a publication is committed and once a commit
point's own evaluations are committed.  The functions fill the same tables
and columns as the standard history recorders, with charges read from the
evaluation record delivered result.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from saealib.evaluator import request_origin_kind
from saealib.execution.history import (
    History,
    _arrival_record_key,
    _arrival_record_recorded,
    _decision_blocks,
    _empty_surrogate_accuracy_blocks,
    _evaluation_status_code,
    _front_blocks,
    _generation_summary,
    _population_blocks,
    _restore_evaluation_keys,
    _restore_surrogate_accuracy_keys,
)
from saealib.surrogate._prediction import _objective_values_only


def record_publication(
    history: History,
    observation: Any,
    *,
    advances: bool,
    decision: Any = None,
    arrivals: Iterable[tuple[Any, Any]] = (),
) -> None:
    """Record one committed publication and its delivered results.

    Parameters
    ----------
    history : History
        Container that receives the rows.
    observation : OptimizationState
        Observation the publication committed.
    advances : bool
        Whether the publication advances the step.  A delivery that does not
        advance records only the evaluation tables.
    decision : _Plan or None, optional
        Plan of a newly counted decision.  ``None`` when the publication counted
        no decision.
    delivered results : iterable of (delivered result, plan or None), optional
        Committed evaluation record delivered results and the plan entry that owns
        each delivered result.
    """
    if advances:
        _record_generation(history, observation)
        if decision is not None:
            _record_decision(history, observation, decision)
    _record_arrivals(history, observation, arrivals)


def record_commit_point(
    history: History,
    observation: Any,
    arrivals: Iterable[Any],
) -> None:
    """Record the delivered results a commit point's own evaluations confirmed."""
    _record_arrivals(history, observation, ((arrival, None) for arrival in arrivals))


def _record_generation(history: History, observation: Any) -> None:
    if history.is_enabled("summary"):
        summary = _generation_summary(
            observation.problem,
            observation.population,
            observation.archive,
            observation.pareto_archive,
        )
        columns: dict[str, float | int] = {
            "gen": int(observation.gen),
            "fe": int(observation.fe),
            "decision_count": int(observation.decision_count),
            "front_size": summary["front_size"],
        }
        columns.update(
            {name: value for name, value in summary.items() if name != "front_size"}
        )
        history.append("summary", **columns)
    if history.is_enabled("front"):
        history.append_block(
            "front",
            _front_blocks(observation.pareto_archive),
            gen=int(observation.gen),
            fe=int(observation.fe),
            decision_count=int(observation.decision_count),
        )
    if history.is_enabled("population"):
        population = observation.population
        history.append_block(
            "population",
            _population_blocks(observation.problem, population),
            gen=int(observation.gen),
            fe=int(observation.fe),
            decision_count=int(observation.decision_count),
            size=len(population),
        )


def _record_decision(history: History, observation: Any, entry: Any) -> None:
    if not history.is_enabled("decision_candidates"):
        return
    if not entry.plan.requests:
        return
    recorded = history.table("decision_candidates").get("decision_count")
    if (
        recorded is not None
        and len(recorded)
        and int(np.max(recorded)) >= int(observation.decision_count)
    ):
        return
    candidates = entry.candidates
    blocks = _decision_blocks(
        observation.problem,
        candidates,
        entry.plan,
        entry.scores,
        entry.predictions,
    )
    history.append_block(
        "decision_candidates",
        blocks,
        decision_count=int(observation.decision_count),
        gen=int(entry.decision_gen),
        fe=int(entry.decision_fe),
        size=len(candidates),
    )


def _record_arrivals(
    history: History,
    observation: Any,
    arrivals: Iterable[tuple[Any, Any]],
) -> None:
    evaluation_enabled = history.is_enabled("evaluation")
    surrogate_enabled = history.is_enabled("surrogate_accuracy")
    if not (evaluation_enabled or surrogate_enabled):
        return
    if evaluation_enabled:
        _restore_evaluation_keys(history)
    if surrogate_enabled:
        _restore_surrogate_accuracy_keys(history)
    for arrival, entry in arrivals:
        request_id = int(arrival.request_id)
        sequence = int(arrival.sequence)
        status_code = _evaluation_status_code(arrival.block_status)
        attempt = int(arrival.attempt)
        key = _arrival_record_key(arrival)
        if evaluation_enabled and not _arrival_record_recorded(
            history._evaluation_keys, key
        ):
            charged = _arrival_charged(history, arrival, request_id)
            blocks = _arrival_evaluation_blocks(arrival)
            origin_decision_count, origin_gen = _origin_context(entry)
            history.append_block(
                "evaluation",
                blocks,
                request_id=request_id,
                sequence=sequence,
                status_code=status_code,
                attempt=attempt,
                gen=int(observation.gen),
                fe_before=int(arrival.charged_before),
                fe_after=int(arrival.charged_after),
                decision_count=int(observation.decision_count),
                origin_decision_count=origin_decision_count,
                origin_gen=origin_gen,
                origin_kind=int(request_origin_kind(arrival)),
                size=len(arrival.candidate_ids),
                charged=charged,
                confirmed=int(arrival.size),
            )
            history._evaluation_keys.add(key)
        if (
            surrogate_enabled
            and not _arrival_record_recorded(history._surrogate_accuracy_keys, key)
            and (entry is None or entry.step != 0)
        ):
            blocks = _arrival_surrogate_blocks(arrival, entry, observation.problem)
            history.append_block(
                "surrogate_accuracy",
                blocks,
                request_id=request_id,
                sequence=sequence,
                status_code=status_code,
                attempt=attempt,
                gen=int(observation.gen),
                fe_before=int(arrival.charged_before),
                fe_after=int(arrival.charged_after),
                decision_count=int(observation.decision_count),
                size=len(blocks["predicted"]),
            )
            history._surrogate_accuracy_keys.add(key)


def _arrival_charged(history: History, arrival: Any, request_id: int) -> int:
    if not arrival.rows_charged:
        return 0
    before = int(arrival.charged_before)
    after = int(arrival.charged_after)
    table = history.table("evaluation")
    request_ids = table.get("request_id")
    fe_after = table.get("fe_after")
    recorded = before
    if request_ids is not None and fe_after is not None:
        prior = fe_after[request_ids == request_id]
        if len(prior):
            recorded = max(before, int(np.max(prior)))
    return max(0, after - recorded)


def _origin_context(entry: Any) -> tuple[int, int]:
    if entry is None:
        return -1, -1
    return int(entry.decision_count), int(entry.decision_gen)


def _arrival_evaluation_blocks(arrival: Any) -> dict[str, np.ndarray]:
    size = len(arrival.candidate_ids)
    return {
        "candidate_ids": np.array(
            arrival.candidate_ids, dtype=np.int64, copy=True
        ).reshape((size, 1)),
        "f": np.array(arrival.f, dtype=np.float64, copy=True),
        "g": np.array(arrival.g, dtype=np.float64, copy=True),
        "noise": np.array(arrival.noise, dtype=np.float64, copy=True),
        "cv": np.array(arrival.cv, dtype=np.float64, copy=True).reshape((size, 1)),
        "cost": np.array(arrival.cost, dtype=np.float64, copy=True).reshape((size, 1)),
    }


def _arrival_surrogate_blocks(
    arrival: Any, entry: Any, problem: Any
) -> dict[str, np.ndarray]:
    n_obj = int(problem.n_obj)
    empty = _empty_surrogate_accuracy_blocks(n_obj)
    if entry is None:
        return empty
    predictions = _objective_values_only(entry.predictions)
    if predictions is None:
        return empty
    candidates = entry.candidates
    objective_quantity = predictions.quantities.get("objective")
    if objective_quantity is None:
        return empty
    candidate_ids = np.asarray(candidates.get_array("id"))
    predicted_values = np.asarray(objective_quantity.value, dtype=np.float64)
    if candidate_ids.ndim != 1 or predicted_values.shape != (len(candidate_ids), n_obj):
        return empty
    lookup = {
        int(candidate_id): np.array(predicted_values[row], copy=True)
        for row, candidate_id in enumerate(candidate_ids)
    }
    valid = np.flatnonzero(np.asarray(arrival.valid, dtype=bool))
    valid_ids = np.asarray(arrival.candidate_ids, dtype=np.int64)[valid]
    true_values = np.asarray(arrival.f, dtype=np.float64)[valid]
    predicted_rows: list[np.ndarray] = []
    true_rows: list[np.ndarray] = []
    for position, candidate_id in enumerate(valid_ids):
        predicted = lookup.get(int(candidate_id))
        if predicted is None:
            continue
        predicted_rows.append(predicted)
        true_rows.append(np.array(true_values[position], copy=True))
    if not predicted_rows:
        return empty
    return {
        "predicted": np.asarray(predicted_rows, dtype=np.float64),
        "true": np.asarray(true_rows, dtype=np.float64),
    }
