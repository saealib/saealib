"""Tests for validation-time contract diagnostics."""

from __future__ import annotations

from saealib.core.compiler.diagnostics import DIAGNOSTIC_CODES


def test_pymoo_diagnostic_code_is_persistently_registered() -> None:
    assert DIAGNOSTIC_CODES.get("pymoo_partial_feedback_unsupported") is not None
