"""Who reads which kind of prediction, and what to advise."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from saealib._component_names import _component_name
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
        "surrogate.training_set.ArchiveObjective."
    ),
    "score": (
        "For example, use strategy.PreSelection or strategy.IndividualBased with its "
        "default feedback builder and acquisition.MeanPrediction, or train the "
        "surrogate on surrogate.training_set.ArchiveObjective."
    ),
    "constraint": (
        "For example, use strategy.PreSelection or strategy.IndividualBased with its "
        "default feedback builder, surrogate.SklearnGPR, and "
        "acquisition.ProbabilityOfFeasibility, or train the surrogate on "
        "surrogate.training_set.ArchiveObjective."
    ),
}
_BUNDLED_SETS = {
    "score": "surrogate.training_set.TopKBipartition",
    "constraint": "surrogate.training_set.ConstraintObjective",
}

# The attributes an acquisition function uses to state its prediction quantities.
_QUANTITY_ATTRIBUTE = "quantities"


def _quantities(acquisition: Any) -> tuple[str, ...]:
    """Return the prediction quantity names ``acquisition`` reads."""
    from saealib.exceptions import ConfigurationError

    try:
        value = getattr(acquisition, _QUANTITY_ATTRIBUTE, ("objective",))
    except Exception as error:
        raise ConfigurationError(
            f"{_component_name(acquisition)}.quantities cannot be read "
            f"({type(error).__name__}: {error})",
            code="unknown_declared_value",
        ) from error
    if (
        type(value) is not tuple
        or not value
        or len(set(value)) != len(value)
        or any(not isinstance(name, str) or not name for name in value)
    ):
        raise ConfigurationError(
            f"{_component_name(acquisition)}.quantities must be a non-empty tuple "
            f"of distinct strings, or a property, not {value!r}",
            code="unknown_declared_value",
        )
    return value


def _quantity_read(acquisition: Any) -> str:
    quantities = _quantities(acquisition)
    return quantities[0] if len(quantities) == 1 else "objective"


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


def _accepts(acquisition: Any, quantity: str | None = None) -> tuple[str, ...] | None:
    """Return the kinds ``acquisition`` accepts for ``quantity``, or ``None``."""
    try:
        value = acquisition.accepts
    except Exception:
        return None
    if isinstance(value, Mapping):
        if quantity is None:
            names = _quantities(acquisition)
            quantity = names[0] if names else None
        if quantity not in value:
            return ()
        value = value[quantity]
    if not isinstance(value, tuple):
        return None
    usable = type(value) is tuple and all(kind in _KIND_NAMES for kind in value)
    return value if usable else None


def _reads(acquisition: Any, quantity: str | None = None) -> tuple[str, ...] | None:
    """Return the kinds ``acquisition`` declares to read, ``None`` if unusable."""
    return _accepts(acquisition, quantity)


def _misreading(
    acquisition: Any, kind: str | None, quantity: str | None = None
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
        return f"{_component_name(acquisition)} {_COMPARES}", ("objective",)
    reads = _reads(acquisition, quantity)
    if reads is None or _kind_is_read(reads, kind) is not False:
        return None
    names = " and ".join(_KIND_NAMES[read] for read in reads)
    return f"{_component_name(acquisition)} reads only {names}", reads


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


def _quantity_hint(acquisition: Any, reads: Sequence[str]) -> str:
    """Return what to write when a user-written scoring reads another quantity."""
    for cls in type(acquisition).__mro__:
        if "score" in vars(cls) or "evaluate" in vars(cls):
            if cls.__module__.partition(".")[0] == __name__.partition(".")[0]:
                return ""
            break
    name = _quantity_read(acquisition)
    if name == "objective":
        return (
            f" If {_component_name(acquisition)} reads another prediction quantity, "
            f"write {_QUANTITY_ATTRIBUTE} = ('<name>',) in it."
        )
    return (
        f" If quantity {name!r} holds {_KIND_NAMES[reads[0]]}, write "
        f"predicts = {{{name!r}: {reads[0]!r}, ...}} in the manager class that "
        "defines predict()."
    )
