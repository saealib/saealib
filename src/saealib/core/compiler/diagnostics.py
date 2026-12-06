"""Re-export the diagnostic vocabulary from :mod:`saealib.diagnostics`."""

from __future__ import annotations

from saealib.diagnostics import (
    DIAGNOSTIC_CODES,
    ContractPath,
    Diagnostic,
    DiagnosticBag,
    DiagnosticCodeDescriptor,
    DiagnosticCodeVocabulary,
    Severity,
    near_miss_suggestions,
)

__all__ = [
    "DIAGNOSTIC_CODES",
    "ContractPath",
    "Diagnostic",
    "DiagnosticBag",
    "DiagnosticCodeDescriptor",
    "DiagnosticCodeVocabulary",
    "Severity",
    "near_miss_suggestions",
]
