"""Diagnostics accept tree positions and register the structural codes."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, ClassVar, cast

import numpy as np
import pytest

from saealib.component import Attribute, Position
from saealib.diagnostics import (
    DIAGNOSTIC_CODES,
    ContractPath,
    Diagnostic,
    DiagnosticCodeDescriptor,
    Severity,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.runtime import _OptimizerEnvironment
from saealib.identity import PopulationAttribute
from saealib.problem import Problem
from saealib.transition import AlignColumns, EvaluateRequest, TransitionContext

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


class _Component:
    def __init__(self, columns: tuple[str, ...]) -> None:
        self._columns = columns

    def get_required_attrs(self, problem: Problem) -> tuple[PopulationAttribute, ...]:
        return tuple(
            PopulationAttribute(name=name, dtype=float) for name in self._columns
        )


class _State:
    def get_state(self, key: str) -> None:
        return None


class _Staged:
    def __init__(self) -> None:
        self.added: list[PopulationAttribute] = []

    def planned_schema(self) -> dict[str, PopulationAttribute]:
        return {}

    def add_columns(self, attributes: list[PopulationAttribute]) -> None:
        self.added.extend(attributes)


def test_the_column_alignment_warning_carries_the_deferred_drop_code(
    caplog: pytest.LogCaptureFixture,
) -> None:
    problem = Problem(
        func=lambda _: np.zeros(1),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    staged = _Staged()
    context = TransitionContext(
        state=cast(Any, _State()),
        problem=problem,
        rng=None,
        outgoing={"algorithm": _Component(("velocity",))},
        incoming={"algorithm": _Component(("acceleration",))},
        replaced_slots=("algorithm",),
        write_targets=frozenset(),
        population=cast(Any, staged),
    )

    with caplog.at_level(logging.WARNING):
        list(AlignColumns().apply(context))

    assert staged.added
    records = [
        record
        for record in caplog.records
        if "cannot drop columns" in record.getMessage()
    ]
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING
    assert records[0].getMessage() == (
        "[column_drop_deferred] Column alignment cannot drop columns because the "
        "state has no record of the columns the initializer created."
    )


def _environment(state: Any) -> _OptimizerEnvironment:
    runtime = object.__new__(_OptimizerEnvironment)
    runtime._last_state = state
    runtime.optimizer = type("_Optimizer", (), {"evaluator": None})()
    return runtime


class _Genomes:
    def take(self, rows: np.ndarray) -> np.ndarray:
        return np.zeros((len(rows), 2))


class _Population:
    schema: ClassVar[set[str]] = {"id"}
    genomes = _Genomes()

    def get_array(self, name: str) -> np.ndarray:
        return np.array([7, 8])


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (None, "a transition evaluation requires a running state"),
        (
            type("_RunningState", (), {"population": None})(),
            "a transition evaluation requires a population",
        ),
        (
            type("_RunningState", (), {"population": _Population()})(),
            "a transition evaluation requires an evaluator",
        ),
    ],
)
def test_a_replacement_evaluation_failure_carries_its_code(
    state: Any, message: str
) -> None:
    runtime = _environment(state)

    with pytest.raises(ConfigurationError) as error:
        runtime._evaluate_transition_request(
            EvaluateRequest(candidate_ids=np.array([7]))
        )

    assert error.value.code == "replacement_evaluation_unavailable"
    assert str(error.value) == message
    assert error.value.args == (message,)
