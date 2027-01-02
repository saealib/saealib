"""Acquisition declarations validate quantity mappings and post-creation changes."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import (
    diagnostics_root,
    individual_strategy,
    rbf_surrogate_manager,
)

from saealib import AcquisitionResult
from saealib.acquisition import (
    AcquisitionFunction,
    PointwiseAcquisition,
)
from saealib.diagnostics import Severity
from saealib.exceptions import ConfigurationError
from saealib.execution.preparation import preparation_diagnostics
from saealib.surrogate.manager import Composite


def _no_reference(self: Any, archive: Any, rng: Any = None) -> None:
    del self, archive, rng
    return None


def _score(self: Any, prediction: Any, reference: Any = None, rng: Any = None) -> Any:
    del self, reference, rng
    return prediction.value[:, 0]


def _pointwise(**attributes: Any) -> Any:
    return type(
        "PointwiseOwn",
        (PointwiseAcquisition,),
        {
            "compute_reference": _no_reference,
            "score": _score,
            **attributes,
        },
    )


def test_an_empty_accepts_mapping_is_refused() -> None:
    class Own(PointwiseAcquisition):
        accepts = ("objective",)
        quantities = ("objective",)
        requires_uncertainty = False

        compute_reference = _no_reference
        score = _score

    with pytest.raises(ConfigurationError) as raised:
        Own.accepts = {}
    assert raised.value.code == "unknown_declared_value"
    assert "accepts is {}" in str(raised.value)


def test_requires_uncertainty_mapping_rejects_kinds_outside_accepts() -> None:
    with pytest.raises(ConfigurationError) as raised:
        _pointwise(
            accepts=("objective",),
            requires_uncertainty={"objective": ("constraint",)},
        )
    assert raised.value.code == "unknown_declared_value"
    assert "'constraint'" in str(raised.value)


def test_quantity_declarations_accept_computed_values_and_check_assignments() -> None:
    class Mapping(PointwiseAcquisition):
        accepts = cast(Any, {"objective": ("objective",)})
        quantities = ("objective",)
        requires_uncertainty = False

        compute_reference = _no_reference
        score = _score

    instance = Mapping()
    instance.quantities = property(lambda self: ("objective",))  # type: ignore[assignment]
    assert isinstance(instance.quantities, property)

    with pytest.raises(ConfigurationError) as mismatch:
        Mapping.quantities = ("secondary",)
    assert mismatch.value.code == "unknown_declared_value"
    assert "accepts names quantities" in str(mismatch.value)

    class TupleAccepts(PointwiseAcquisition):
        accepts = ("objective",)
        quantities = ("objective",)
        requires_uncertainty = False

        compute_reference = _no_reference
        score = _score

    with pytest.raises(ConfigurationError) as multiple:
        TupleAccepts.quantities = ("first", "second")
    assert multiple.value.code == "unknown_declared_value"
    assert "more than one quantity" in str(multiple.value)


def test_subsequent_accepts_assignments_are_validated_against_quantities() -> None:
    class Mapping(PointwiseAcquisition):
        accepts = cast(Any, {"objective": ("objective",)})
        quantities = ("objective",)
        requires_uncertainty = False

        compute_reference = _no_reference
        score = _score

    with pytest.raises(ConfigurationError) as mismatch:
        Mapping.accepts = {"secondary": ("objective",)}
    assert mismatch.value.code == "unknown_declared_value"
    assert "accepts names quantities" in str(mismatch.value)

    Mapping.accepts = {"objective": ("objective", "score")}
    assert Mapping.accepts == {"objective": ("objective", "score")}

    class MultipleQuantities(PointwiseAcquisition):
        accepts = cast(
            Any,
            {
                "first": ("objective",),
                "second": ("score",),
            },
        )
        quantities = ("first", "second")
        requires_uncertainty = False

        compute_reference = _no_reference
        score = _score

    with pytest.raises(ConfigurationError) as tuple_without_quantities:
        MultipleQuantities.accepts = ("objective",)
    assert tuple_without_quantities.value.code == "unknown_declared_value"
    assert "more than one quantity" in str(tuple_without_quantities.value)

    MultipleQuantities.requires_uncertainty = True
    assert MultipleQuantities.requires_uncertainty is True
    with pytest.raises(ConfigurationError) as bad_requirement:
        Mapping.requires_uncertainty = cast(Any, "yes")
    assert bad_requirement.value.code == "unknown_declared_value"


class _MappingUncertainty(AcquisitionFunction):
    accepts = cast(
        Any,
        {
            "objective": ("objective",),
            "secondary": ("objective",),
            "third": ("objective",),
        },
    )
    quantities = ("objective", "secondary", "third")
    requires_uncertainty = cast(
        Any,
        {
            "objective": True,
            "secondary": ("objective",),
        },
    )

    def evaluate(
        self,
        candidates_x: np.ndarray,
        prediction: Any,
        archive: Any,
        rng: Any = None,
        *,
        prepared: Any = None,
        direction: Any = None,
    ) -> AcquisitionResult:
        del prediction, archive, rng, prepared, direction
        return AcquisitionResult(scores=np.zeros(len(candidates_x)))


def test_requires_uncertainty_mapping_checks_each_quantity() -> None:
    problem = optional_constraint_sphere_problem()
    manager = Composite(
        {
            "objective": rbf_surrogate_manager(),
            "secondary": rbf_surrogate_manager(),
            "third": rbf_surrogate_manager(),
        }
    )
    acquisition = _MappingUncertainty()
    root = diagnostics_root(
        individual_strategy(problem, manager=manager, acquisition=acquisition)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    uncertainties = [
        item for item in diagnostics if item.code == "surrogate_uncertainty_mismatch"
    ]
    assert len(uncertainties) == 2
    messages = [item.message for item in uncertainties]
    assert any("quantity 'objective'" in message for message in messages)
    assert any("quantity 'secondary'" in message for message in messages)
    assert all("quantity 'third'" not in message for message in messages)


def test_invalid_requires_uncertainty_mapping_warns_with_quantity_problem() -> None:
    class InvalidMapping(PointwiseAcquisition):
        accepts = ("objective",)
        quantities = ("objective",)

        def __init__(self) -> None:
            self.value = 1

        @property
        def requires_uncertainty(self) -> Any:
            return {"objective": 3}

        @requires_uncertainty.setter
        def requires_uncertainty(self, value: Any) -> None:
            del value
            self.value = 2

        compute_reference = _no_reference
        score = _score

    problem = optional_constraint_sphere_problem()
    manager = Composite({"objective": rbf_surrogate_manager()})
    root = diagnostics_root(
        individual_strategy(problem, manager=manager, acquisition=InvalidMapping())
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    warnings = [
        item
        for item in diagnostics
        if item.code == "cannot_verify_component_requirement"
    ]
    assert len(warnings) == 1
    assert warnings[0].severity is Severity.WARNING
    assert "not a quantity-to-boolean or tuple mapping" in warnings[0].message


def test_requires_uncertainty_without_accepts_checks_against_objective_quantities() -> (
    None
):
    with pytest.raises(ConfigurationError) as raised:

        class Own(AcquisitionFunction):
            requires_uncertainty = ("score",)

            def evaluate(
                self,
                candidates_x: np.ndarray,
                prediction: Any,
                archive: Any,
                rng: Any = None,
                *,
                prepared: Any = None,
                direction: Any = None,
            ) -> AcquisitionResult:
                return AcquisitionResult(scores=np.zeros(len(candidates_x)))

    assert raised.value.code == "unknown_declared_value"
    assert "requires_uncertainty names 'score'" in str(raised.value)


def test_multiple_quantities_refuse_tuple_accepts_at_class_definition() -> None:
    with pytest.raises(ConfigurationError) as raised:

        class Multi(PointwiseAcquisition):
            accepts = ("objective",)
            quantities = ("first", "second")
            requires_uncertainty = False

            compute_reference = _no_reference
            score = _score

    assert raised.value.code == "unknown_declared_value"
    assert "accepts must map each quantity" in str(raised.value)
