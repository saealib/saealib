"""Diagnostics accept tree positions and register the structural codes."""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import pytest

from saealib.component import Attribute, Position
from saealib.diagnostics import (
    DIAGNOSTIC_CODES,
    ContractPath,
    Diagnostic,
    DiagnosticCodeDescriptor,
    Severity,
)
from saealib.exceptions import ValidationError

NEW_CODES = [
    ("duplicate_component_placement", Severity.ERROR),
    ("component_cycle", Severity.ERROR),
    ("unsupported_container", Severity.ERROR),
    ("unaddressable_attribute", Severity.ERROR),
    ("reserved_attribute", Severity.ERROR),
    ("configuration_not_captured", Severity.WARNING),
    ("component_unbound", Severity.ERROR),
    ("component_already_bound", Severity.ERROR),
    ("stale_component_write", Severity.ERROR),
    ("uninferable_attribute", Severity.WARNING),
    ("column_drop_deferred", Severity.WARNING),
    ("replacement_evaluation_unavailable", Severity.ERROR),
    ("parameter_not_settable", Severity.ERROR),
]


def test_the_compiler_path_reexports_the_same_diagnostic_objects() -> None:
    from saealib.core.compiler import diagnostics as compiler_diagnostics

    assert compiler_diagnostics.Diagnostic is Diagnostic
    assert compiler_diagnostics.DIAGNOSTIC_CODES is DIAGNOSTIC_CODES
    assert compiler_diagnostics.Severity is Severity


def test_a_diagnostic_accepts_a_contract_path_or_a_position() -> None:
    contract_path = Diagnostic(
        severity=Severity.ERROR,
        code="unknown_data_spec",
        message="Unknown kind",
        path=ContractPath(components=("algorithm",)),
    )
    position = Diagnostic(
        severity=Severity.ERROR,
        code="duplicate_component_placement",
        message="Placed twice",
        path=Position.parse("strategy.algorithm"),
        related=(
            ContractPath(components=("optimizer", "strategy")),
            Position.parse("surrogate_manager.surrogates[0]"),
        ),
    )

    assert str(contract_path.path) == "algorithm"
    assert isinstance(position.path, Position)
    assert position.path.parts[-1] == Attribute(name="algorithm")
    assert str(position.related[0]) == "optimizer.strategy"
    assert str(position.related[1]) == "surrogate_manager.surrogates[0]"


def test_a_diagnostic_renders_a_dotted_position() -> None:
    diagnostic = Diagnostic(
        severity=Severity.WARNING,
        code="column_drop_deferred",
        message="Columns stay",
        path=Position.parse("strategy.algorithm.crossover"),
    )

    assert str(diagnostic) == (
        "warning [column_drop_deferred] at strategy.algorithm.crossover: Columns stay"
    )


def test_a_diagnostic_renders_the_root_position_as_root() -> None:
    diagnostic = Diagnostic(
        severity=Severity.WARNING,
        code="column_drop_deferred",
        message="Columns stay",
        path=Position.root(),
    )

    assert str(diagnostic) == ("warning [column_drop_deferred] at <root>: Columns stay")
    assert str(Position.root()) == ""


def test_a_position_path_survives_dataclasses_asdict() -> None:
    diagnostic = Diagnostic(
        severity=Severity.ERROR,
        code="duplicate_component_placement",
        message="Placed twice",
        path=Position.parse('items[0][int:-1]["ridge"]'),
    )

    converted = dataclasses.asdict(diagnostic)
    converted_path = converted["path"]

    assert isinstance(converted_path, Position)
    assert converted_path == diagnostic.path
    assert converted_path.parts == Position.parse('items[0][int:-1]["ridge"]').parts


def test_a_diagnostic_rejects_paths_that_are_neither_contract_paths_nor_positions() -> (
    None
):
    with pytest.raises(ValidationError, match="ContractPath or Position"):
        Diagnostic(
            severity=Severity.ERROR,
            code="duplicate_component_placement",
            message="Placed twice",
            path=cast(Any, ("algorithm",)),
        )
    with pytest.raises(ValidationError, match="ContractPath or Position"):
        Diagnostic(
            severity=Severity.ERROR,
            code="duplicate_component_placement",
            message="Placed twice",
            path=Position.root(),
            related=(cast(Any, ("algorithm",)),),
        )


@pytest.mark.parametrize(("code", "severity"), NEW_CODES)
def test_a_structural_code_is_registered_with_its_severity(
    code: str, severity: Severity
) -> None:
    descriptor = DIAGNOSTIC_CODES.get(code)

    assert isinstance(descriptor, DiagnosticCodeDescriptor)
    assert descriptor.severity is severity
    assert descriptor.description
    assert "\n" not in descriptor.description
    assert descriptor.resolution
