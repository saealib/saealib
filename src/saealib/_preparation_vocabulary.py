"""Assumption, runtime-capability, and completion vocabularies."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TypeAlias

from saealib._vocabulary import Vocabulary, VocabularyDescriptor
from saealib.exceptions import ValidationError

__all__ = [
    "ASSUMPTION_KEYS",
    "COMPLETE_BATCH",
    "COMPLETION_MODES",
    "DEFAULT_COMPLETION_MODE",
    "PARTIAL_ALLOWED",
    "RUNTIME_CAPABILITIES",
    "AssumptionDescriptor",
    "CompletionMode",
    "RuntimeCapability",
    "register_assumption",
    "validate_assumption_name",
]


_ASSUMPTION_PART = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def validate_assumption_name(name: str) -> str:
    """Validate a dotted assumption key name."""
    if not isinstance(name, str):
        raise ValidationError("Assumption names must be strings")
    parts = name.split(".")
    if len(parts) < 2 or any(
        _ASSUMPTION_PART.fullmatch(part) is None for part in parts
    ):
        raise ValidationError(
            "Assumption names must contain identifier parts separated by dots"
        )
    return name


@dataclass(frozen=True, kw_only=True)
class AssumptionDescriptor(VocabularyDescriptor):
    """Describe an assumption and its unaware-contract default."""

    unaware_default: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.unaware_default, bool):
            raise ValidationError("Assumption defaults must be booleans")


ASSUMPTION_KEYS: Vocabulary[AssumptionDescriptor] = Vocabulary(
    name_validator=validate_assumption_name
)


def register_assumption(
    name: str,
    *,
    description: str,
    unaware_default: bool,
    registry: Vocabulary[AssumptionDescriptor] | None = None,
) -> AssumptionDescriptor:
    """Register an assumption key with its unaware default."""
    target = ASSUMPTION_KEYS if registry is None else registry
    descriptor = AssumptionDescriptor(
        name=name,
        description=description,
        unaware_default=unaware_default,
    )
    target.register(name, descriptor)
    return descriptor


register_assumption(
    "observation_schema.fixed",
    description="The observation schema remains fixed during a run.",
    unaware_default=True,
)
register_assumption(
    "evaluation.deterministic",
    description="Re-evaluating a genome yields the same observation.",
    unaware_default=True,
)
register_assumption(
    "population.fixed_size",
    description="The main population size remains fixed across generations.",
    unaware_default=True,
)
register_assumption(
    "population.accepts_injected_rows",
    description=(
        "The component accepts rows added to the main population from outside "
        "its own proposals."
    ),
    unaware_default=True,
)
register_assumption(
    "archive.accepts_injected_rows",
    description=(
        "The component accepts rows added to the main archive from outside "
        "its own proposals."
    ),
    unaware_default=True,
)
register_assumption(
    "state.checkpointable",
    description=(
        "The component holds no internal state that cannot be written to a "
        "portable checkpoint."
    ),
    unaware_default=True,
)


RuntimeCapability: TypeAlias = str
RUNTIME_CAPABILITIES: Vocabulary[VocabularyDescriptor] = Vocabulary()
RUNTIME_CAPABILITIES.register(
    "partial_feedback",
    VocabularyDescriptor(
        name="partial_feedback",
        description="accept feedback for only part of a previously proposed batch",
    ),
)


CompletionMode: TypeAlias = str
COMPLETE_BATCH: CompletionMode = "complete_batch"
PARTIAL_ALLOWED: CompletionMode = "partial_allowed"
DEFAULT_COMPLETION_MODE: CompletionMode = COMPLETE_BATCH
COMPLETION_MODES: Vocabulary[VocabularyDescriptor] = Vocabulary()
for _name, _description in (
    (COMPLETE_BATCH, "Wait for a complete batch."),
    (PARTIAL_ALLOWED, "Allow partial feedback."),
):
    COMPLETION_MODES.register(
        _name, VocabularyDescriptor(name=_name, description=_description)
    )
