from __future__ import annotations

from saealib._vocabulary import Vocabulary, VocabularyDescriptor
from saealib.core.contracts.data import DataSpec
from saealib.exceptions import ValidationError
from saealib.space.representation import (
    SCHEMA_CONFLICT_REASONS,
    SCHEMA_VARIABLES,
    SchemaConstraint,
    Substitution,
    UnificationResult,
    unify_bindings,
)

__all__ = [
    "SCHEMA_CONFLICT_REASONS",
    "SCHEMA_VARIABLES",
    "SchemaConstraint",
    "Substitution",
    "UnificationResult",
    "unify_bindings",
    "unify_data_specs",
]


def unify_data_specs(
    provided: DataSpec,
    required: DataSpec,
    *,
    substitution: Substitution | None = None,
    registry: Vocabulary[VocabularyDescriptor] | None = None,
) -> UnificationResult:
    """Unify the schema bindings declared by two data specifications."""
    if not isinstance(provided, DataSpec) or not isinstance(required, DataSpec):
        raise ValidationError("Unification requires DataSpec values")
    return unify_bindings(
        provided.bindings,
        required.bindings,
        substitution=substitution,
        registry=registry,
    )
