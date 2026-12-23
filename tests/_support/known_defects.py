"""Known wrong behaviours: single-condition defects and excluded factor pairs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from saealib.exceptions import ValidationError

DISCRETE_PROFILES = frozenset({"single_min_integer", "single_max_categorical"})


@dataclass(frozen=True)
class Defect:
    """One wrong behaviour, its configuration condition or pair, and failure cause."""

    name: str
    sentence: str
    failure_type: type[BaseException]
    markers: tuple[str, ...]
    condition: Callable[[Mapping[str, Any]], bool] | None = field(
        default=None, compare=False
    )
    pair: tuple[tuple[str, str], ...] = ()
    cause: str = ""

    def matches(self, config: Mapping[str, Any]) -> bool:
        if self.pair:
            return all(config.get(factor) == value for factor, value in self.pair)
        return self.condition is not None and bool(self.condition(config))

    def matches_failure(self, error: BaseException) -> bool:
        return type(error) is self.failure_type and all(
            marker in str(error) for marker in self.markers
        )


def _direction(config: Mapping[str, Any]) -> float:
    return (
        1.0
        if config.get("problem")
        in {"single_max_2d", "single_max_categorical", "multi_max_2d"}
        else -1.0
    )


DEFECTS: tuple[Defect, ...] = (
    Defect(
        "initial_points_not_repaired",
        (
            "initial candidates of integer and categorical variables reach the "
            "objective without rounding"
        ),
        AssertionError,
        ("objective call row id=", "column x: stored"),
        condition=lambda c: not c.get("guard_initial_design", True)
        and c.get("problem") in DISCRETE_PROFILES,
    ),
    Defect(
        "low_fidelity_rows_marked_true",
        "low-fidelity rows are stored in the archive with objective_source true",
        AssertionError,
        ("archive row id=", "column f: stored"),
        condition=lambda c: bool(c.get("fidelity_evaluator")),
    ),
    Defect(
        "stored_rows_without_g_feasible",
        "stored rows that carry no constraint values are recorded feasible with cv 0",
        AssertionError,
        ("archive row id=", "column cv: stored"),
        condition=lambda c: c.get("stored_rows") == "without_g",
    ),
    Defect(
        "stored_rows_outside_bounds",
        "stored rows outside the bounds are evaluated without clipping",
        AssertionError,
        ("objective call row id=", "column x: stored"),
        condition=lambda c: c.get("stored_rows") == "outside_bounds",
    ),
    Defect(
        "classification_label_minimisation_sign",
        (
            "classification-type training labels are multiplied by the minimisation "
            "sign and choose the worst candidate"
        ),
        AssertionError,
        ("oracle selected ", "instead of truly best"),
        condition=lambda c: bool(c.get("classification_labels"))
        and _direction(c) < 0.0,
    ),
    Defect(
        "pso_drops_generation_on_missing_row",
        (
            "PSO drops a whole generation with its successful rows when one row of "
            "the request is missing"
        ),
        AssertionError,
        ("PSO generation with a missing row",),
        condition=lambda c: c.get("algorithm") == "pso"
        and c.get("failing_rows") == "missing_row",
    ),
    Defect(
        "process_joblib_fails_whole_request",
        (
            "process Joblib drops every surviving row of a request when one row "
            "raises an exception"
        ),
        AssertionError,
        ("process Joblib dropped surviving rows",),
        condition=lambda c: bool(c.get("process_joblib")),
    ),
)

_RATIO_ACQ = ("an acquisition score array is required",)
_GEN_CAUSE = (
    "GenerationBasedStrategy.propose passes acquisition=None to the "
    "evaluation planner for the final true generation"
)
PAIR_EXCLUSIONS: tuple[Defect, ...] = (
    Defect(
        "generation_based_ratio_planner_without_scores",
        (
            "a generation-based strategy asks a score-requiring planner for the "
            "final true generation that carries no acquisition scores"
        ),
        ValidationError,
        _RATIO_ACQ,
        pair=(("strategy", "gb"), ("planner", "ratio")),
        cause=_GEN_CAUSE + "; RatioEvaluation requires acquisition scores",
    ),
    Defect(
        "generation_based_topk_planner_without_scores",
        (
            "a generation-based strategy asks a score-requiring planner for the "
            "final true generation that carries no acquisition scores"
        ),
        ValidationError,
        _RATIO_ACQ,
        pair=(("strategy", "gb"), ("planner", "topk")),
        cause=_GEN_CAUSE + "; TopKEvaluation requires acquisition scores",
    ),
    Defect(
        "generation_based_predicted_feedback_without_prediction",
        (
            "PredictedFeedback is accepted for a generation-based strategy whose "
            "outer true generation carries no predictions"
        ),
        ValidationError,
        ("PredictedFeedback requires an objective channel",),
        pair=(("strategy", "gb"), ("feedback", "predicted")),
        cause=(
            "PredictedFeedback.build requires the objective prediction channel, "
            "but GenerationBasedStrategy proposes its outer true generation with "
            "predictions=None"
        ),
    ),
    Defect(
        "pairwise_classifier_all_labels_equal",
        "the pairwise classifier breaks when every training label is equal",
        IndexError,
        ("index 0 is out of bounds for axis 1 with size 0",),
        pair=(("surrogate", "pairwise"), ("training_set", "default")),
        cause=(
            "PairwiseComparisonSet pairs (i<j) over a comparator-sorted archive so "
            "all labels are 1; SklearnRFCClassificationSurrogate.predict_proba "
            "selects a missing class-1 column"
        ),
    ),
)


def matching_defects(config: Mapping[str, Any]) -> tuple[Defect, ...]:
    return tuple(item for item in DEFECTS if item.matches(config))


def matching_exclusions(config: Mapping[str, Any]) -> tuple[Defect, ...]:
    return tuple(item for item in PAIR_EXCLUSIONS if item.matches(config))


def excluded_pair(config: Mapping[str, Any]) -> bool:
    return bool(matching_exclusions(config))


def matching_failure(config: Mapping[str, Any], error: BaseException) -> Defect | None:
    for item in (*matching_defects(config), *matching_exclusions(config)):
        if item.matches_failure(error):
            return item
    return None
