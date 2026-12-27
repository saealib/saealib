"""Predicted constraint values on rows whose objective is a prediction."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from saealib._observations import SURROGATE
from saealib.execution._active import _current_optimization
from saealib.execution._derivation import aggregate_violations, collection_x
from saealib.feedback import (
    _FILLED_ROWS_KEY,
    OBJECTIVE_SOURCE_CODES,
    FeedbackResult,
)
from saealib.population.population import (
    _CONSTRAINT_SOURCE_CODES,
    CONSTRAINT_SOURCE_COLUMN,
)
from saealib.surrogate.prediction import _stored_kind

_PREDICTED_SOURCE = OBJECTIVE_SOURCE_CODES[SURROGATE]


def _constraint_matrices(prediction: Any) -> list[np.ndarray]:
    if prediction is None:
        return []
    return [
        channel.value
        for channel in prediction.channels.values()
        if _stored_kind(channel) == "constraint"
    ]


def _predicted_g(
    matrices: list[np.ndarray], n_constraints: int, n_rows: int
) -> np.ndarray | None:
    """Return the predicted constraint matrix when one channel holds all values."""
    if len(matrices) != 1:
        return None
    matrix = matrices[0]
    if matrix.shape != (n_rows, n_constraints):
        return None
    return matrix


def _population_cv_floor(population: Any) -> float | None:
    if population is None or "cv" not in getattr(population, "schema", {}):
        return None
    values = np.asarray(population.get_array("cv"), dtype=float)
    finite = values[np.isfinite(values)]
    return None if not len(finite) else float(np.max(finite))


def _warn_unusable_constraint_prediction(message: str) -> None:
    from saealib.execution._active import _current_optimization

    optimization = _current_optimization()
    run = getattr(optimization, "_run", None)
    if run is not None:
        if getattr(run, "_constraint_prediction_warned", False):
            return
        run._constraint_prediction_warned = True
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _excluded_mask(candidate_ids: Any, evaluated_ids: Any) -> np.ndarray:
    if evaluated_ids is None or not len(evaluated_ids):
        return np.zeros(len(candidate_ids), dtype=bool)
    evaluated = {
        int(value) for value in np.asarray(evaluated_ids, dtype=np.int64).tolist()
    }
    return np.fromiter(
        (int(value) in evaluated for value in candidate_ids),
        dtype=bool,
        count=len(candidate_ids),
    )


def _without_filled_mask(feedback: FeedbackResult) -> FeedbackResult:
    if _FILLED_ROWS_KEY not in feedback.artifacts:
        return feedback
    artifacts = dict(feedback.artifacts)
    artifacts.pop(_FILLED_ROWS_KEY, None)
    return FeedbackResult(
        feedback.candidate_ids,
        feedback.f,
        feedback.g,
        feedback.cv,
        feedback.evaluated_mask,
        feedback.source,
        artifacts,
    )


def _with_predicted_constraints(
    feedback: FeedbackResult,
    candidates: Any,
    prediction: Any,
    problem: Any,
    *,
    evaluated_ids: Any = None,
    population: Any = None,
) -> FeedbackResult:
    """Give predicted rows their constraint values and aggregated violations."""
    artifacts = dict(feedback.artifacts)
    artifacts.pop(_FILLED_ROWS_KEY, None)
    if feedback.g is not None or feedback.cv is not None:
        if CONSTRAINT_SOURCE_COLUMN in candidates.schema:
            excluded = _excluded_mask(feedback.candidate_ids, evaluated_ids)
            codes = np.full(
                len(feedback.candidate_ids),
                _CONSTRAINT_SOURCE_CODES["unrecorded"],
                dtype=np.uint8,
            )
            codes[feedback.evaluated_mask | excluded] = _CONSTRAINT_SOURCE_CODES["true"]
            artifacts[CONSTRAINT_SOURCE_COLUMN] = codes
        return FeedbackResult(
            feedback.candidate_ids,
            feedback.f,
            feedback.g,
            feedback.cv,
            feedback.evaluated_mask,
            feedback.source,
            artifacts,
        )
    n_constraints = len(problem.constraints or ())
    if not n_constraints:
        return _without_filled_mask(feedback)
    matrices = _constraint_matrices(prediction)
    predicted = None
    if matrices:
        predicted = _predicted_g(matrices, n_constraints, len(candidates))
        if predicted is None:
            if len(matrices) != 1:
                _warn_unusable_constraint_prediction(
                    f"{len(matrices)} prediction channels hold constraint values, "
                    "but only one constraint channel can be applied; the predicted "
                    "constraint values are not used. Provide one constraint channel "
                    "with one column per constraint."
                )
            else:
                matrix = matrices[0]
                if matrix.ndim == 2 and matrix.shape[1] != n_constraints:
                    detail = (
                        f"{matrix.shape[1]} column(s) for {n_constraints} constraint(s)"
                    )
                else:
                    detail = (
                        f"shape {matrix.shape} for {len(candidates)} rows and "
                        f"{n_constraints} constraints"
                    )
                _warn_unusable_constraint_prediction(
                    f"the constraint prediction channel has {detail}; the "
                    "predicted constraint values are not used. Use one channel "
                    "with one column per constraint."
                )
    if not len(feedback.candidate_ids):
        return _without_filled_mask(feedback)
    ids = (
        np.asarray(candidates.get_array("id"), dtype=np.int64)
        if "id" in candidates.schema
        else np.arange(len(candidates), dtype=np.int64)
    )
    row_of = {int(value): row for row, value in enumerate(ids)}
    try:
        rows = np.asarray(
            [row_of[int(value)] for value in feedback.candidate_ids], dtype=np.intp
        )
    except KeyError:
        return _without_filled_mask(feedback)
    excluded = _excluded_mask(feedback.candidate_ids, evaluated_ids)
    evaluated_rows = feedback.evaluated_mask | excluded
    mask = feedback.artifacts.get(_FILLED_ROWS_KEY)
    filled = (
        np.zeros(len(feedback.candidate_ids), dtype=bool)
        if mask is None
        else np.array(mask, dtype=bool, copy=True)
    )
    filled &= ~evaluated_rows
    predicted_rows = ~evaluated_rows & (feedback.source == _PREDICTED_SOURCE)
    guessed = (
        (predicted_rows | filled)
        if predicted is not None
        else np.zeros(len(feedback.candidate_ids), dtype=bool)
    )
    codes = np.full(
        len(feedback.candidate_ids),
        _CONSTRAINT_SOURCE_CODES["unrecorded"],
        dtype=np.uint8,
    )
    codes[evaluated_rows] = _CONSTRAINT_SOURCE_CODES["true"]
    if predicted is not None:
        codes[guessed & ~filled] = _CONSTRAINT_SOURCE_CODES["predicted"]
    if CONSTRAINT_SOURCE_COLUMN in candidates.schema:
        artifacts[CONSTRAINT_SOURCE_COLUMN] = codes
    if not guessed.any() and not filled.any():
        return FeedbackResult(
            feedback.candidate_ids,
            feedback.f,
            feedback.g,
            feedback.cv,
            feedback.evaluated_mask,
            feedback.source,
            artifacts,
        )
    f = np.array(feedback.f, dtype=np.float64, copy=True)
    g = np.array(candidates.get_array("g")[rows], dtype=np.float64, copy=True)
    cv = np.array(candidates.get_array("cv")[rows], dtype=np.float64, copy=True)
    if predicted is not None:
        at = rows[guessed]
        g_values = predicted[at]
        finite = np.isfinite(g_values).all(axis=1)
        cv_values = np.full(len(at), np.inf)
        if finite.any():
            x_rows = collection_x(candidates, at[finite])
            optimization = _current_optimization()
            cv_values[finite] = (
                aggregate_violations(
                    None, problem.constraints, g_values[finite], x_rows
                )
                if optimization is None
                else optimization.aggregate_cv(g_values[finite], x_rows)
            )
        g[guessed] = g_values
        cv[guessed] = cv_values
        f[np.flatnonzero(guessed)[~finite]] = np.nan
    if filled.any():
        floor = _population_cv_floor(population)
        if floor is not None:
            cv[filled] = np.maximum(cv[filled], floor)
    return FeedbackResult(
        feedback.candidate_ids,
        f,
        g,
        cv,
        feedback.evaluated_mask,
        feedback.source,
        artifacts,
    )
