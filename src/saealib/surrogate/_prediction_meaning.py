"""Which parts can read labels, ranks, and constraint values, and what to advise."""

from __future__ import annotations

from typing import Any

_KIND_NAMES = {
    "": "no objective values",
    "score": "labels or ranks instead of objective values",
    "constraint": "constraint values instead of objective values",
}
_COMPARES = "compares predictions with the objective values of the archive"
_WORKING_PAIRS = {
    "": (
        "For example, add a manager named 'objective' that trains on "
        "ArchiveObjectiveSet."
    ),
    "score": (
        "For example, use PreSelectionStrategy or IndividualBasedStrategy with its "
        "default feedback builder and MeanPrediction, or train the surrogate on "
        "ArchiveObjectiveSet."
    ),
    "constraint": (
        "For example, use PreSelectionStrategy or IndividualBasedStrategy with its "
        "default feedback builder, SklearnGPRSurrogate, and ProbabilityOfFeasibility, "
        "or train the surrogate on ArchiveObjectiveSet."
    ),
}


def _declares(component: Any, flag: str, methods: tuple[str, ...]) -> bool:
    """Return whether ``flag`` is set and describes the methods in use.

    A subclass that overrides one of ``methods`` without repeating the flag has
    its own meaning, so the flag of its base does not count.
    """
    own = getattr(component, "__dict__", {})
    if flag in own:
        return own[flag] is True
    for cls in type(component).__mro__:
        if flag in vars(cls):
            return vars(cls)[flag] is True
        if any(name in vars(cls) for name in methods):
            return False
    return False


def _compares(acquisition: Any) -> bool:
    """Return whether scoring is certain to run a bundled comparison.

    Either the bundled score or the bundled reference from the archive is enough.
    """
    flag = "_compares_with_objectives"
    return _declares(acquisition, flag, ("evaluate", "score")) or (
        _declares(acquisition, flag, ("evaluate", "prepare", "compute_reference"))
        and getattr(acquisition, "reference", None) is None
    )


def _acquisition_mismatch(acquisition: Any, kind: str | None) -> str | None:
    """Return how ``acquisition`` misreads predictions of ``kind``, if it does."""
    if kind not in _KIND_NAMES:
        return None
    if _compares(acquisition):
        reads = _COMPARES
    elif kind == "constraint" and _declares(
        acquisition, "_reads_objective_direction", ("evaluate", "score")
    ):
        reads = "reads predictions in the direction of the objectives"
    else:
        return None
    return f"{type(acquisition).__name__} {reads}"


def _mismatch_message(reads: str, provider: str, kind: str, resolution: str) -> str:
    return f"{reads}, but {provider} predicts {_KIND_NAMES[kind]}. {resolution}"
