"""Preparation diagnostics for acquisition uncertainty and prediction quantities."""

from __future__ import annotations

from typing import Any

import pytest
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import (
    diagnostics_root,
    individual_strategy,
    rbf_surrogate_manager,
)

import saealib.acquisition as _sl_acquisition
import saealib.surrogate.manager as _sl_surrogate_manager
from saealib.acquisition import (
    ExpectedImprovement,
    MeanPrediction,
)
from saealib.core import Position
from saealib.diagnostics import Severity
from saealib.execution.preparation import preparation_diagnostics, validate_preparation
from saealib.surrogate import (
    RBF,
    SklearnGPR,
)
from saealib.surrogate.manager import (
    SurrogateManager,
    product_combine,
)
from saealib.surrogate.rbf_kernel import Gaussian

_CODES = frozenset(
    {
        "surrogate_uncertainty_mismatch",
        "missing_acquisition_quantity",
        "cannot_verify_acquisition_quantity",
        "cannot_verify_surrogate_uncertainty",
    }
)
_ACQUISITION = Position.parse("strategy.acquisition")
_MANAGER = Position.parse("strategy.surrogate_manager")


class _UndeclaredSurrogate(RBF):
    provides_uncertainty: Any = None


class _UndeclaredManager(SurrogateManager):
    pass


class _DeclaredManager(SurrogateManager):
    def __init__(self, provides_uncertainty: bool) -> None:
        self.provides_uncertainty = provides_uncertainty
        self.surrogate = RBF(Gaussian())


class _UnreadableProviderManager(SurrogateManager):
    def __init__(self) -> None:
        self.surrogate = SklearnGPR()

    @property
    def provides_uncertainty(self):  # ty: ignore[incompatible-property-override]
        raise RuntimeError("provider lookup failed")


class _UnreadableRequiresUncertainty(MeanPrediction):
    @property
    def requires_uncertainty(self):
        raise RuntimeError("requirement lookup failed")

    @requires_uncertainty.setter
    def requires_uncertainty(self, value: Any) -> None:
        raise AttributeError("requires_uncertainty is read-only")


class _AttributeErrorRequiresUncertainty(MeanPrediction):
    @property
    def requires_uncertainty(self):
        raise AttributeError("requirement lookup failed")

    @requires_uncertainty.setter
    def requires_uncertainty(self, value: Any) -> None:
        raise AttributeError("requires_uncertainty is read-only")


class _NonBooleanRequiresUncertainty(MeanPrediction):
    @property
    def requires_uncertainty(self) -> Any:
        return "yes"

    @requires_uncertainty.setter
    def requires_uncertainty(self, value: Any) -> None:
        raise AttributeError("requires_uncertainty is read-only")


def _gpr_manager():
    return rbf_surrogate_manager(SklearnGPR())


def _composite_manager(managers):
    return _sl_surrogate_manager.Composite(managers)


def _selected(diagnostics):
    return [item for item in diagnostics if item.code in _CODES]


def _rooted(problem, manager, acquisition):
    root = diagnostics_root(
        individual_strategy(problem, manager=manager, acquisition=acquisition)
    )
    tree, diagnostics = preparation_diagnostics(root, problem)
    assert tree.root is root
    return root, diagnostics


def test_uncertainty_mismatch_is_error_and_valid_roots_have_none() -> None:
    problem = optional_constraint_sphere_problem()
    root, diagnostics = _rooted(problem, rbf_surrogate_manager(), ExpectedImprovement())

    selected = _selected(diagnostics)
    assert len(selected) == 1
    mismatch = selected[0]
    assert (mismatch.severity, mismatch.code) == (
        Severity.ERROR,
        "surrogate_uncertainty_mismatch",
    )
    assert mismatch.path == _ACQUISITION
    assert mismatch.related == (_MANAGER,)
    assert "ExpectedImprovement" in mismatch.message
    assert "RBF" in mismatch.message
    assert "quantity 'objective'" in mismatch.message
    assert "needs the standard deviation of prediction quantity 'objective'" in (
        mismatch.message
    )
    assert validate_preparation(root, problem) == [str(mismatch)]

    for manager, acquisition in (
        (_gpr_manager(), ExpectedImprovement()),
        (rbf_surrogate_manager(), MeanPrediction()),
    ):
        valid_problem = optional_constraint_sphere_problem()
        valid_root, valid_diagnostics = _rooted(valid_problem, manager, acquisition)
        assert _selected(valid_diagnostics) == []
        assert validate_preparation(valid_root, valid_problem) == []


def test_composite_quantities_are_matched_by_name() -> None:
    problem = optional_constraint_sphere_problem()
    manager = _composite_manager(
        {"objective": rbf_surrogate_manager(), "secondary": _gpr_manager()}
    )
    acquisition = _sl_acquisition.Composite(
        {"objective": ExpectedImprovement(), "secondary": MeanPrediction()},
        product_combine,
    )
    _, diagnostics = _rooted(problem, manager, acquisition)

    selected = _selected(diagnostics)
    assert len(selected) == 1
    mismatch = selected[0]
    assert (mismatch.severity, mismatch.code) == (
        Severity.ERROR,
        "surrogate_uncertainty_mismatch",
    )
    assert "ExpectedImprovement" in mismatch.message
    assert "quantity 'objective'" in mismatch.message

    valid_problem = optional_constraint_sphere_problem()
    valid_manager = _composite_manager(
        {"objective": rbf_surrogate_manager(), "secondary": _gpr_manager()}
    )
    valid_acquisition = _sl_acquisition.Composite(
        {"secondary": ExpectedImprovement(), "objective": MeanPrediction()},
        product_combine,
    )
    _, valid_diagnostics = _rooted(valid_problem, valid_manager, valid_acquisition)
    assert _selected(valid_diagnostics) == []


def test_missing_composite_quantity_is_error_and_valid_root_has_none() -> None:
    problem = optional_constraint_sphere_problem()
    root, diagnostics = _rooted(
        problem,
        _composite_manager({"objective": _gpr_manager()}),
        _sl_acquisition.Composite(
            {"secondary": ExpectedImprovement()}, product_combine
        ),
    )

    selected = _selected(diagnostics)
    assert len(selected) == 1
    missing = selected[0]
    assert (missing.severity, missing.code) == (
        Severity.ERROR,
        "missing_acquisition_quantity",
    )
    assert missing.path == _ACQUISITION
    assert missing.related == (_MANAGER,)
    assert "'secondary'" in missing.message
    assert "does not provide it" in missing.message
    assert validate_preparation(root, problem) == [str(missing)]

    valid_problem = optional_constraint_sphere_problem()
    _, valid_diagnostics = _rooted(
        valid_problem,
        _composite_manager({"secondary": _gpr_manager()}),
        _sl_acquisition.Composite(
            {"secondary": ExpectedImprovement()}, product_combine
        ),
    )
    assert _selected(valid_diagnostics) == []


@pytest.mark.parametrize("acquisition_type", [ExpectedImprovement, MeanPrediction])
def test_nested_composite_without_objective_quantity_is_error(
    acquisition_type,
) -> None:
    problem = optional_constraint_sphere_problem()
    manager = _composite_manager(
        {"objective": _composite_manager({"x": _gpr_manager()})}
    )
    acquisition = _sl_acquisition.Composite(
        {"objective": acquisition_type()}, product_combine
    )
    _, diagnostics = _rooted(problem, manager, acquisition)

    selected = _selected(diagnostics)
    assert len(selected) == 1
    missing = selected[0]
    assert (missing.severity, missing.code) == (
        Severity.ERROR,
        "missing_acquisition_quantity",
    )
    assert missing.path == _ACQUISITION
    assert missing.related == (_MANAGER,)
    assert "nested" in missing.message
    assert "required 'objective' quantity" in missing.message

    valid_problem = optional_constraint_sphere_problem()
    valid_manager = _composite_manager(
        {"objective": _composite_manager({"objective": _gpr_manager()})}
    )
    valid_acquisition = _sl_acquisition.Composite(
        {"objective": acquisition_type()}, product_combine
    )
    _, valid_diagnostics = _rooted(valid_problem, valid_manager, valid_acquisition)
    assert _selected(valid_diagnostics) == []


def test_nested_composite_surrogate_uncertainty_mismatch_is_error() -> None:
    problem = optional_constraint_sphere_problem()
    manager = _composite_manager(
        {"objective": _composite_manager({"objective": rbf_surrogate_manager()})}
    )
    root, diagnostics = _rooted(
        problem,
        manager,
        _sl_acquisition.Composite(
            {"objective": ExpectedImprovement()}, product_combine
        ),
    )

    selected = _selected(diagnostics)
    assert len(selected) == 1
    mismatch = selected[0]
    assert (mismatch.severity, mismatch.code) == (
        Severity.ERROR,
        "surrogate_uncertainty_mismatch",
    )
    assert mismatch.path == _ACQUISITION
    assert mismatch.related == (_MANAGER,)
    assert "RBF" in mismatch.message
    assert "quantity 'objective'" in mismatch.message
    assert validate_preparation(root, problem) == [str(mismatch)]


def _inside(acquisition: Any, name: str = "objective") -> _sl_acquisition.Composite:
    return _sl_acquisition.Composite(
        {"objective": _sl_acquisition.Composite({name: acquisition}, product_combine)},
        product_combine,
    )


@pytest.mark.parametrize(
    ("surrogate", "expected"),
    [
        (
            RBF(Gaussian()),
            [(Severity.ERROR, "surrogate_uncertainty_mismatch")],
        ),
        (
            _UndeclaredSurrogate(Gaussian()),
            [(Severity.WARNING, "cannot_verify_surrogate_uncertainty")],
        ),
        (SklearnGPR(), []),
    ],
    ids=("without", "undeclared", "with"),
)
def test_uncertainty_is_checked_for_the_acquisition_inside_nested_composites(
    surrogate: Any, expected: list[tuple[Severity, str]]
) -> None:
    _, diagnostics = _rooted(
        optional_constraint_sphere_problem(),
        rbf_surrogate_manager(surrogate),
        _inside(ExpectedImprovement()),
    )

    selected = _selected(diagnostics)
    assert [(item.severity, item.code) for item in selected] == expected


@pytest.mark.parametrize("outer", ["objective", "absent"])
def test_a_quantity_a_nested_composite_cannot_get_is_always_an_error(
    outer: str,
) -> None:
    acquisition = _sl_acquisition.Composite(
        {
            outer: _sl_acquisition.Composite(
                {"objective": MeanPrediction(), "secondary": MeanPrediction()},
                product_combine,
            )
        },
        product_combine,
    )
    _, diagnostics = _rooted(
        optional_constraint_sphere_problem(),
        _composite_manager({"objective": _gpr_manager(), "secondary": _gpr_manager()}),
        acquisition,
    )

    selected = _selected(diagnostics)
    names = ["'secondary'"] if outer == "objective" else ["'absent'", "'secondary'"]
    assert [(item.severity, item.code) for item in selected] == [
        (Severity.ERROR, "missing_acquisition_quantity")
    ] * len(names)
    for name in names:
        assert any(
            f"requires prediction quantity {name}" in i.message for i in selected
        )


def test_manager_uncertainty_declaration_takes_precedence_over_surrogate() -> None:
    problem = optional_constraint_sphere_problem()
    root, diagnostics = _rooted(problem, _DeclaredManager(False), ExpectedImprovement())

    selected = _selected(diagnostics)
    assert len(selected) == 1
    mismatch = selected[0]
    assert (mismatch.severity, mismatch.code) == (
        Severity.ERROR,
        "surrogate_uncertainty_mismatch",
    )
    assert mismatch.path == _ACQUISITION
    assert mismatch.related == (_MANAGER,)
    assert "_DeclaredManager" in mismatch.message
    assert "RBF" not in mismatch.message
    assert validate_preparation(root, problem) == [str(mismatch)]

    valid_problem = optional_constraint_sphere_problem()
    valid_root, valid_diagnostics = _rooted(
        valid_problem, _DeclaredManager(True), ExpectedImprovement()
    )
    assert _selected(valid_diagnostics) == []
    assert validate_preparation(valid_root, valid_problem) == []


def test_undeclared_quantity_names_emit_cannot_verify_warning() -> None:
    problem = optional_constraint_sphere_problem()
    root, diagnostics = _rooted(
        problem,
        rbf_surrogate_manager(),
        _sl_acquisition.Composite({"secondary": MeanPrediction()}, product_combine),
    )

    selected = _selected(diagnostics)
    assert len(selected) == 1
    warning = selected[0]
    assert (warning.severity, warning.code) == (
        Severity.WARNING,
        "cannot_verify_acquisition_quantity",
    )
    assert warning.path == _ACQUISITION
    assert warning.related == (_MANAGER,)
    assert "'secondary'" in warning.message
    assert "does not declare its quantity names" in warning.message
    assert warning.resolutions == (
        "If surrogate.manager.Global defines predict(), name every quantity it "
        "returns, "
        "as in predicts = {'objective': 'objective', 'secondary': 'score'}. "
        "Otherwise check that its surrogate returns this quantity.",
    )
    assert validate_preparation(root, problem) == []

    valid_problem = optional_constraint_sphere_problem()
    _, valid_diagnostics = _rooted(
        valid_problem,
        _composite_manager({"secondary": _gpr_manager()}),
        _sl_acquisition.Composite({"secondary": MeanPrediction()}, product_combine),
    )
    assert _selected(valid_diagnostics) == []


def _cannot_verify(diagnostics: list[Any]) -> list[Any]:
    return [
        item
        for item in diagnostics
        if item.code == "cannot_verify_component_requirement"
    ]


@pytest.mark.parametrize(
    ("acquisition", "reason"),
    (
        (
            _UnreadableRequiresUncertainty(),
            "RuntimeError: requirement lookup failed",
        ),
        (
            _AttributeErrorRequiresUncertainty(),
            "AttributeError: requirement lookup failed",
        ),
        (
            _NonBooleanRequiresUncertainty(),
            "requires_uncertainty is not a boolean, a tuple of names, or a "
            "mapping, but str",
        ),
    ),
    ids=("unreadable", "attribute-error", "non-boolean"),
)
def test_malformed_requires_uncertainty_is_a_warning(
    acquisition: Any, reason: str
) -> None:
    problem = optional_constraint_sphere_problem()
    root, diagnostics = _rooted(problem, rbf_surrogate_manager(), acquisition)

    warnings = _cannot_verify(diagnostics)
    assert len(warnings) == 1
    warning = warnings[0]
    assert warning.severity is Severity.WARNING
    assert warning.path == _ACQUISITION
    assert reason in warning.message
    assert validate_preparation(root, problem) == []


def test_unreadable_provider_uncertainty_does_not_fall_through_to_surrogate() -> None:
    problem = optional_constraint_sphere_problem()
    root, diagnostics = _rooted(
        problem, _UnreadableProviderManager(), ExpectedImprovement()
    )

    selected = _selected(diagnostics)
    assert len(selected) == 1
    warning = selected[0]
    assert (warning.severity, warning.code) == (
        Severity.WARNING,
        "cannot_verify_surrogate_uncertainty",
    )
    assert warning.path == _ACQUISITION
    assert warning.related == (_MANAGER,)
    assert "_UnreadableProviderManager" in warning.message
    assert validate_preparation(root, problem) == []


def test_undeclared_surrogate_uncertainty_emits_cannot_verify_warning() -> None:
    cases = (
        (
            rbf_surrogate_manager(_UndeclaredSurrogate(Gaussian())),
            "_UndeclaredSurrogate",
        ),
        (_UndeclaredManager(), "_UndeclaredManager"),
    )
    for manager, provider_name in cases:
        problem = optional_constraint_sphere_problem()
        root, diagnostics = _rooted(problem, manager, ExpectedImprovement())

        selected = _selected(diagnostics)
        assert len(selected) == 1
        warning = selected[0]
        assert (warning.severity, warning.code) == (
            Severity.WARNING,
            "cannot_verify_surrogate_uncertainty",
        )
        assert warning.path == _ACQUISITION
        assert warning.related == (_MANAGER,)
        assert "quantity 'objective'" in warning.message
        assert provider_name in warning.message
        assert validate_preparation(root, problem) == []

    valid_problem = optional_constraint_sphere_problem()
    _, valid_diagnostics = _rooted(valid_problem, _gpr_manager(), ExpectedImprovement())
    assert _selected(valid_diagnostics) == []
