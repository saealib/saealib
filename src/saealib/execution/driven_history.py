"""Record driven publications and ledger arrivals into a History container.

The runtime owns a plain :class:`~saealib.execution.history.History` and calls
the record functions here once a publication is committed and once a commit
point's own evaluations are committed.  The functions fill the same channels
and columns as the classic recorders, with charges read from the ledger
arrival.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import numpy as np

from saealib.execution.evaluator import request_origin_kind
from saealib.execution.history import (
    History,
    _evaluation_status_code,
    _front_blocks,
    _generation_summary,
    _population_blocks,
    _restore_evaluation_keys,
    _restore_surrogate_accuracy_keys,
)
from saealib.space import DenseNumericView


def record_publication(
    history: History,
    observation: Any,
    *,
    advances: bool,
    decision: Any = None,
    arrivals: Iterable[tuple[Any, Any]] = (),
) -> None:
    """Record one committed publication and its arrivals.

    Parameters
    ----------
    history : History
        Container that receives the rows.
    observation : OptimizationState
        Observation the publication committed.
    advances : bool
        Whether the publication advances the step.  A delivery that does not
        advance records only the evaluation channels.
    decision : _Plan or None, optional
        Plan of a newly counted decision.  ``None`` when the publication counted
        no decision.
    arrivals : iterable of (arrival, plan or None), optional
        Committed ledger arrivals and the plan entry that owns each arrival.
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
    """Record the arrivals a commit point's own evaluations confirmed."""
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
    plan = getattr(entry, "plan", None)
    if plan is None or not getattr(plan, "requests", ()):
        return
    recorded = history.channel("decision_candidates").get("decision_count")
    if (
        recorded is not None
        and len(recorded)
        and int(np.max(recorded)) >= int(observation.decision_count)
    ):
        return
    candidates = entry.candidates
    size = len(candidates)
    n_obj = int(observation.problem.n_obj)
    candidate_ids = np.array(candidates.get_array("id"), copy=True).reshape((size, 1))
    selected = np.zeros((size, 1), dtype=bool)
    candidate_rows = {
        int(candidate_id): row
        for row, candidate_id in enumerate(candidates.get_array("id"))
    }
    for request in plan.requests:
        for candidate_id in request.candidate_ids:
            row = candidate_rows.get(int(candidate_id))
            if row is not None:
                selected[row, 0] = True
    acquisition_scores = np.full((size, 1), np.nan, dtype=np.float64)
    scores = getattr(entry, "scores", None)
    if scores is not None:
        try:
            score_values = np.array(scores, dtype=np.float64, copy=True)
        except (TypeError, ValueError):
            score_values = None
        if score_values is not None and score_values.shape == (size,):
            acquisition_scores[:, 0] = score_values
    prediction_mean = np.full((size, n_obj), np.nan, dtype=np.float64)
    prediction_std = np.full((size, n_obj), np.nan, dtype=np.float64)
    predictions = getattr(entry, "predictions", None)
    if predictions is not None:
        objective_channel = predictions.channels.get("objective")
        if objective_channel is not None:
            try:
                mean_values = np.array(
                    objective_channel.value, dtype=np.float64, copy=True
                )
            except (TypeError, ValueError):
                mean_values = None
            if mean_values is not None and mean_values.shape == (size, n_obj):
                prediction_mean = mean_values
            if objective_channel.std is not None:
                try:
                    std_values = np.array(
                        objective_channel.std, dtype=np.float64, copy=True
                    )
                except (TypeError, ValueError):
                    std_values = None
                if std_values is not None and std_values.shape == (size, n_obj):
                    prediction_std = std_values
    blocks: dict[str, np.ndarray] = {
        "candidate_ids": candidate_ids,
        "selected": selected,
        "acquisition_scores": acquisition_scores,
        "prediction_mean": prediction_mean,
        "prediction_std": prediction_std,
    }
    dense_view = cast(
        DenseNumericView | None,
        observation.problem.space.services.get("DenseNumericView"),
    )
    if dense_view is not None:
        blocks["candidates"] = np.array(
            candidates.get_array("x"), dtype=np.float64, copy=True
        )
    history.append_block(
        "decision_candidates",
        blocks,
        decision_count=int(observation.decision_count),
        gen=int(entry.decision_gen),
        fe=int(entry.decision_fe),
        size=size,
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
        key = (request_id, sequence, status_code, attempt)
        if evaluation_enabled and key not in history._evaluation_keys:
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
        if surrogate_enabled and key not in history._surrogate_accuracy_keys:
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
    if any(key[0] == request_id for key in history._evaluation_keys):
        return 0
    return int(arrival.charged_after) - int(arrival.charged_before)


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


def _empty_surrogate_blocks(n_obj: int) -> dict[str, np.ndarray]:
    empty = np.empty((0, n_obj), dtype=np.float64)
    return {"predicted": empty, "true": empty.copy()}


def _arrival_surrogate_blocks(
    arrival: Any, entry: Any, problem: Any
) -> dict[str, np.ndarray]:
    n_obj = int(problem.n_obj)
    empty = _empty_surrogate_blocks(n_obj)
    if entry is None:
        return empty
    candidates = getattr(entry, "candidates", None)
    predictions = getattr(entry, "predictions", None)
    if candidates is None or predictions is None:
        return empty
    channels = getattr(predictions, "channels", None)
    if channels is None:
        return empty
    objective_channel = channels.get("objective")
    if objective_channel is None:
        return empty
    candidate_ids = np.asarray(candidates.get_array("id"))
    predicted_values = np.asarray(objective_channel.value, dtype=np.float64)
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
