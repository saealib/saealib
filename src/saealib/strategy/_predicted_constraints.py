"""Predicted constraint values on rows whose objective is a prediction."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np

from saealib._deprecation import _warn_outside_package
from saealib.acquisition.base import AcquisitionResult, _reading
from saealib.execution._active_optimization import _current_optimization
from saealib.execution._violation_values import aggregate_violations, collection_x
from saealib.feedback import (
    _FILLED_ROWS_KEY,
    OBJECTIVE_SOURCE_CODES,
    FeedbackResult,
)
from saealib.population._population import (
    _CONSTRAINT_SOURCE_CODES,
    CONSTRAINT_SOURCE_COLUMN,
)
from saealib.surrogate._prediction import (
    PredictedQuantity,
    _quantity_kind,
    _reading_quantity,
    _stored_kind,
)
from saealib.surrogate._prediction_meaning import _quantity_read

_PREDICTED_SOURCE = OBJECTIVE_SOURCE_CODES["surrogate"]


def _constraint_matrices(prediction: Any) -> list[np.ndarray]:
    if prediction is None:
        return []
    return [
        quantity.value
        for quantity in prediction.quantities.values()
        if _stored_kind(quantity) == "constraint"
    ]


def _predicted_g(
    matrices: list[np.ndarray], n_constraints: int, n_rows: int
) -> np.ndarray | None:
    """Return the predicted constraint matrix when one quantity holds all values."""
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


def _warn_unusable_constraint_prediction(
    message: str, *, flag: str = "_constraint_prediction_warned"
) -> None:
    from saealib.execution._active_optimization import _current_optimization

    optimization = _current_optimization()
    run = getattr(optimization, "_run", None)
    if run is not None:
        if getattr(run, flag, False):
            return
        setattr(run, flag, True)
    _warn_outside_package(message, RuntimeWarning)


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


def _predicted_cv(g: np.ndarray, x: Any, problem: Any) -> np.ndarray:
    """Aggregate predicted constraints; a non-finite row has positive infinity."""
    cv = np.full(len(g), np.inf, dtype=np.float64)
    finite = np.isfinite(g).reshape(len(g), -1).all(axis=1)
    if finite.any():
        x_rows = x[finite] if isinstance(x, np.ndarray) else x.take(finite)
        optimization = _current_optimization()
        cv[finite] = (
            aggregate_violations(None, problem.constraints, g[finite], x_rows)
            if optimization is None
            else optimization.aggregate_cv(g[finite], x_rows)
        )
    return cv


def _read_quantity_names(acquisition: Any) -> list[str]:
    """Return the prediction quantity names the acquisition or its parts read."""
    parts = getattr(acquisition, "acquisitions", None)
    names = list(parts) if isinstance(parts, Mapping) else [_quantity_read(acquisition)]
    return list(dict.fromkeys(names))


def _reads_constraint_prediction(acquisition: Any, prediction: Any) -> bool:
    """Return whether ``acquisition`` reads a quantity with constraint predictions."""
    return any(
        name in prediction.quantities
        and _quantity_kind(prediction.quantities[name]) == "constraint"
        for name in _read_quantity_names(acquisition)
    )


def _warn_ordering_prediction(message: str) -> None:
    _warn_unusable_constraint_prediction(message, flag="_candidate_ordering_warned")


def _objective_quantity_for_ordering(
    acquisition: Any, prediction: Any, problem: Any
) -> tuple[str, Any] | None:
    """Return the objective quantity to replace and order with, if unambiguous."""
    quantities = prediction.quantities
    read = [
        name
        for name in _read_quantity_names(acquisition)
        if name in quantities and _quantity_kind(quantities[name]) == "objective"
    ]
    if len(read) > 1:
        names = ", ".join(repr(name) for name in read)
        _warn_ordering_prediction(
            f"the acquisition reads several objective prediction quantities ({names}); "
            "the predicted constraints are not used to order the candidates because "
            "the objective quantity is ambiguous."
        )
        return None
    if read:
        name = read[0]
    else:
        named = quantities.get("objective")
        if named is not None and _quantity_kind(named) == "objective":
            name = "objective"
        else:
            available = [
                quantity_name
                for quantity_name, quantity in quantities.items()
                if _quantity_kind(quantity) == "objective"
            ]
            if not available:
                return None
            if len(available) > 1:
                names = ", ".join(repr(item) for item in available)
                _warn_ordering_prediction(
                    f"several objective prediction quantities ({names}) are available "
                    "and none is named 'objective'; the predicted constraints are "
                    "not used to order the candidates because the objective quantity "
                    "is ambiguous."
                )
                return None
            name = available[0]
    objective = quantities[name]
    n_obj = int(getattr(problem, "n_obj", objective.value.shape[1]))
    if objective.value.ndim != 2 or objective.value.shape[1] != n_obj:
        width = (
            objective.value.shape[1]
            if objective.value.ndim == 2
            else objective.value.ndim
        )
        _warn_ordering_prediction(
            f"objective prediction quantity {name!r} has {width} column(s) for "
            f"{n_obj} objective(s); the predicted constraints are not used to order "
            "the candidates because the quantity does not hold one column per "
            "objective."
        )
        return None
    return name, objective


def _predicted_rule_result(
    acquisition: Any,
    candidates: Any,
    prediction: Any,
    problem: Any,
    comparator: Any,
) -> tuple[str, Any, np.ndarray, np.ndarray] | None:
    """Return the predicted objective quantity and comparator rule result."""
    n_constraints = len(problem.constraints or ())
    if n_constraints == 0 or prediction is None:
        return None
    if not {"f", "g", "cv"} <= set(candidates.schema):
        return None
    matrices = _constraint_matrices(prediction)
    g = _predicted_g(matrices, n_constraints, len(candidates))
    if g is None or _reads_constraint_prediction(acquisition, prediction):
        return None
    selected = _objective_quantity_for_ordering(acquisition, prediction, problem)
    if selected is None:
        return None
    objective_name, objective = selected
    if objective.value.shape[0] != len(candidates):
        return None
    x = collection_x(candidates)
    cv = _predicted_cv(g, x, problem)
    finite = np.isfinite(objective.value).all(axis=1) & np.isfinite(g).all(axis=1)
    f = np.where(finite[:, None], objective.value, np.nan)
    rows = candidates.extract(np.arange(len(candidates), dtype=np.intp))
    rows.update_rows(
        np.arange(len(rows), dtype=np.intp),
        {
            "f": np.array(f, dtype=np.float64, copy=True),
            "g": np.array(g, dtype=np.float64, copy=True),
            "cv": cv,
        },
    )
    tier, values = comparator._rule_result(rows, problem)
    return objective_name, objective, tier, values


def _with_rule_values(
    prediction: Any, objective_name: str, objective: Any, values: np.ndarray
) -> Any:
    """Return ``prediction`` with comparison values in place of objective values."""
    columns = objective.value.shape[1]
    comparison = np.asarray(values[:, :columns], dtype=np.float64)
    if np.array_equal(comparison, objective.value, equal_nan=True):
        return prediction
    replaced = copy.copy(prediction)
    replaced.quantities = dict(prediction.quantities)
    replaced.quantities[objective_name] = PredictedQuantity(
        value=comparison,
        std=objective.std,
        covariance=objective.covariance,
        samples=objective.samples,
        metadata=objective.metadata,
        kind=_stored_kind(objective),
    )
    return replaced


def _with_tiered_scores(
    result: AcquisitionResult, tier: np.ndarray | None
) -> AcquisitionResult:
    """Replace scores with tier-then-score ranks when the rule creates tiers."""
    if tier is None or result.scores is None:
        return result
    unique, normalized = np.unique(tier, return_inverse=True)
    if len(unique) <= 1:
        return result
    scores = np.where(np.isfinite(result.scores), result.scores, -np.inf)
    keys = np.column_stack((-normalized, scores))
    _, places = np.unique(keys, axis=0, return_inverse=True)
    return AcquisitionResult(
        scores=np.asarray(places, dtype=np.float64).reshape(-1),
        artifacts=result.artifacts,
    )


def _score_candidates(
    acquisition: Any,
    candidates: Any,
    candidates_x: Any,
    prediction: Any,
    archive: Any,
    *,
    comparator: Any,
    problem: Any,
) -> AcquisitionResult:
    """Score candidates with predicted constraints ordered by the comparator rule."""
    evaluation_prediction = prediction
    tier = None
    ordered = _predicted_rule_result(
        acquisition, candidates, prediction, problem, comparator
    )
    if ordered is not None:
        objective_name, objective, tier, values = ordered
        evaluation_prediction = _with_rule_values(
            prediction, objective_name, objective, values
        )
    read = _reading_quantity(evaluation_prediction, _quantity_read(acquisition))
    with _reading(acquisition, read):
        result = acquisition.evaluate(candidates_x, read, archive)
    return _with_tiered_scores(result, tier)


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
                    f"{len(matrices)} prediction quantities hold constraint values, "
                    "but only one constraint quantity can be applied; the predicted "
                    "constraint values are not used. Provide one constraint quantity "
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
                    f"the constraint prediction quantity has {detail}; the "
                    "predicted constraint values are not used. Use one quantity "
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
