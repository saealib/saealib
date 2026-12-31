"""Feedback builders that record or alter the delivered feedback."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from _support.sticky import StickyList
from saealib.feedback import MixedFeedback, TrueOnlyFeedback


class RecordingFeedback(MixedFeedback):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[list[int], list[int]]] = StickyList()
        self.sources: list[list[int]] = StickyList()
        self.values: list[list[float]] = StickyList()

    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem=None,
        *,
        population,
        comparator,
    ):
        result = super().build(
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem,
            population=population,
            comparator=comparator,
        )
        self.calls.append(
            (
                np.asarray(result.candidate_ids, dtype=np.int64).tolist(),
                np.asarray(evaluated_indices, dtype=np.int64).tolist(),
            )
        )
        self.sources.append(np.asarray(result.source, dtype=np.uint8).tolist())
        self.values.append(np.asarray(result.f, dtype=float)[:, 0].tolist())
        return result


def slice_feedback(result: Any, index: slice) -> Any:
    """Return ``result`` with every aligned channel selected by ``index``."""
    return replace(
        result,
        candidate_ids=result.candidate_ids[index],
        f=result.f[index],
        g=None if result.g is None else result.g[index],
        cv=None if result.cv is None else result.cv[index],
        evaluated_mask=result.evaluated_mask[index],
        source=result.source[index],
    )


class TransformingFeedback(TrueOnlyFeedback):
    """Return the feedback a test builds from the successful rows and candidates."""

    def __init__(self, transform: Any) -> None:
        super().__init__()
        self.transform = transform

    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem=None,
        *,
        population,
        comparator,
    ):
        result = super().build(
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem,
            population=population,
            comparator=comparator,
        )
        return self.transform(result, candidates)


class UnknownCandidateFeedback(TrueOnlyFeedback):
    """Name a candidate the delivery did not evaluate in every feedback."""

    def build(
        self,
        candidates,
        prediction,
        evaluation,
        evaluated_indices,
        problem=None,
        *,
        population,
        comparator,
    ):
        result = super().build(
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem,
            population=population,
            comparator=comparator,
        )
        candidates_named = np.array(result.candidate_ids, dtype=np.int64, copy=True)
        candidates_named[-1] = 999
        return replace(result, candidate_ids=candidates_named)


def feedback_call_arguments(state):
    """Return the borrowed values a run passes to a feedback builder."""
    return {
        "problem": state.problem,
        "population": state.population,
        "comparator": state.comparator,
    }
