"""Who reads which kind of prediction, and what to advise."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from saealib._rules import _kind_is_read
from saealib.component._declared import _stating_class

_KIND_NAMES = {
    "objective": "objective values",
    "score": "labels or ranks",
    "constraint": "constraint values",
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
_BUNDLED_SETS = {"score": "TopKBipartitionSet", "constraint": "ConstraintObjectiveSet"}

# The attribute of an acquisition function that names the channel it reads.
_CHANNEL_ATTRIBUTE = "channel"


def _channel_read(acquisition: Any) -> str:
    value = getattr(acquisition, _CHANNEL_ATTRIBUTE, "objective")
    return value if isinstance(value, str) else "objective"


def _declares(component: Any, flag: str, methods: tuple[str, ...]) -> bool:
    """Return whether ``flag`` is set and describes the methods in use.

    A subclass that overrides one of ``methods`` without repeating the flag has
    its own meaning, so the flag of its base does not count.
    """
    own = getattr(component, "__dict__", {})
    if flag in own:
        return own[flag] is True
    cls = _stating_class(type(component), flag, methods)
    return cls is not None and vars(cls)[flag] is True


def _reads(acquisition: Any) -> tuple[str, ...] | None:
    """Return the kinds ``acquisition`` declares to read, ``None`` if unusable."""
    try:
        reads = acquisition.reads
        usable = isinstance(reads, tuple) and all(kind in _KIND_NAMES for kind in reads)
    except Exception:
        return None
    return reads if usable else None


def _misreading(
    acquisition: Any, kind: str | None
) -> tuple[str, tuple[str, ...]] | None:
    """Return how ``acquisition`` misreads predictions of ``kind``, if it does.

    The kinds it can read come second. The bundled reference value is compared
    with the prediction whatever the scoring declares.
    """
    if (
        _declares(
            acquisition,
            "_compares_with_objectives",
            ("evaluate", "prepare", "compute_reference"),
        )
        and getattr(acquisition, "reference", None) is None
        and _kind_is_read(("objective",), kind) is False
    ):
        return f"{type(acquisition).__name__} {_COMPARES}", ("objective",)
    reads = _reads(acquisition)
    if reads is None or _kind_is_read(reads, kind) is not False:
        return None
    names = " and ".join(_KIND_NAMES[read] for read in reads)
    return f"{type(acquisition).__name__} reads only {names}", reads


def _mismatch_message(
    text: str, provider: str, kind: str, advice: str, reads: Sequence[str]
) -> str:
    held = _KIND_NAMES.get(kind, "no objective values")
    if kind and "objective" in reads:
        held += " instead of objective values"
    return f"{text}, but {provider} predicts {held}. {advice}"


def _advice(kind: str, reads: Sequence[str]) -> str:
    """Return a combination that works for a reader of ``reads``."""
    if "objective" in reads:
        return _WORKING_PAIRS[kind]
    return (
        f"For example, train the surrogate on {_BUNDLED_SETS[reads[0]]}, or use an "
        "acquisition function that reads what it predicts."
    )


def _channel_hint(acquisition: Any, reads: Sequence[str]) -> str:
    """Return what to write when a user-written scoring reads another channel."""
    for cls in type(acquisition).__mro__:
        if "score" in vars(cls) or "evaluate" in vars(cls):
            if cls.__module__.partition(".")[0] == __name__.partition(".")[0]:
                return ""
            break
    name = _channel_read(acquisition)
    if name == "objective":
        return (
            f" If {type(acquisition).__name__} reads another prediction channel, "
            f"write {_CHANNEL_ATTRIBUTE} = '<name>' in it."
        )
    return (
        f" If channel {name!r} holds {_KIND_NAMES[reads[0]]}, write "
        f"predicts = {{{name!r}: {reads[0]!r}, ...}} in the manager class that "
        "defines predict()."
    )
