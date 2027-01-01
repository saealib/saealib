"""Fit scopes that group candidates into models."""

from __future__ import annotations

import numpy as np

from saealib.component.base import Component
from saealib.exceptions import ValidationError
from saealib.registry import register
from saealib.surrogate._learning import _role
from saealib.surrogate.training_set import Data


class FitScope(Component):
    """Split candidates into the groups that share one fitted model.

    ``groups(data)`` returns one group label per candidate.
    """

    one_fit = False

    def groups(self, data: Data) -> np.ndarray:
        """Return one group label per candidate."""
        raise NotImplementedError


_role(FitScope, "fit_scope", ("groups", "one group per candidate"))


def _candidate_count(data: Data) -> int:
    candidates = data.candidates
    if candidates is None:
        raise ValidationError("groups() needs candidates")
    return len(candidates)


def _candidate_count(data: Data) -> int:
    candidates = data.candidates
    if candidates is None:
        raise ValidationError("groups() needs candidates")
    return len(candidates)


@register("surrogate.fit_scope.Shared")
class Shared(FitScope):
    """Learn one model for all candidates together."""

    one_fit = True

    def groups(self, data: Data) -> np.ndarray:
        """Return one group holding every candidate."""
        return np.zeros(_candidate_count(data), dtype=np.intp)


@register("surrogate.fit_scope.PerCandidate")
class PerCandidate(FitScope):
    """Learn one model for each candidate."""

    def groups(self, data: Data) -> np.ndarray:
        """Return one distinct group for each candidate."""
        return np.arange(_candidate_count(data), dtype=np.intp)


__all__ = [
    "FitScope",
    "PerCandidate",
    "Shared",
]
