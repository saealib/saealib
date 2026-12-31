"""Preparation checks for component representation requirements."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from _support.narrowing import require
from _support.problems import (
    linear_permutation_problem,
    optional_constraint_sphere_problem,
    short_sequence_problem,
)
from _support.state_checks import tree_state
from _support.strategy_builders import diagnostics_for_code

from saealib import MutationUniform, SequenceMutation, SwapMutation
from saealib.acquisition import MeanPrediction
from saealib.component._bindings import _binding_of
from saealib.component.base import Component
from saealib.component.config import capture_configuration
from saealib.component.position import Position
from saealib.component.tree import build_tree
from saealib.diagnostics import ContractPath, Severity
from saealib.execution.driving import Optimizer
from saealib.execution.preparation import validate_preparation
from saealib.mutation import PostMutation
from saealib.problem import Problem
from saealib.space import ObjectSpace, SearchSpace
from saealib.space.representation import (
    Fixed,
    ParameterSpec,
    RepresentationSpec,
    Var,
)
from saealib.strategies import OptimizationStrategy


class _Strategy(OptimizationStrategy):
    requires_surrogate = False


class _UnreadableSpace:
    dim = 2

    @property
    def representation(self) -> Any:
        raise RuntimeError("representation unavailable")


class _MissingSpace:
    dim = 2


class _NonSpecSpace:
    dim = 2
    representation = "vector"


class _NoSpaceProblem:
    n_obj = 1
    direction = (-1.0,)


class _RaisingSpaceProblem:
    n_obj = 1
    direction = (-1.0,)

    @property
    def space(self) -> Any:
        raise RuntimeError("space unavailable")


class _CountingRequirement(Component):
    def __init__(self, requirement: RepresentationSpec) -> None:
        self.read_count = 0
        self._requirement = requirement

    @property
    def _representation_requirement(self) -> RepresentationSpec:
        self.read_count += 1
        return self._requirement


class _RaisingRequirement(Component):
    def __init__(self) -> None:
        self.read_count = 0

    @property
    def _representation_requirement(self) -> RepresentationSpec:
        self.read_count += 1
        raise RuntimeError("requirement unavailable")


def _extra_root(extra: Component) -> Optimizer:
    strategy = _Strategy()
    strategy.extra = extra
    return Optimizer(strategy=strategy, initializer=None, termination=None)


def _problem_with_space(space: object) -> Problem:
    return Problem(
        func=lambda x: np.asarray([1.0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        # Malformed space fixtures exercise preparation diagnostics.
        space=cast(SearchSpace, space),
    )


def _malformed_problem(problem: object) -> Problem:
    """Treat a malformed problem fixture as a Problem for diagnostic checks."""
    return cast(Problem, problem)


def _malformed_mutation() -> MutationUniform:
    mutation = MutationUniform()
    mutation._representation_requirement = "vector"
    return mutation


def _representation_diagnostics(root: Optimizer, problem: Problem) -> list[Any]:
    return [
        *diagnostics_for_code(root, problem, "incompatible_representation"),
        *diagnostics_for_code(root, problem, "cannot_verify_component_requirement"),
    ]


def test_kind_mismatch_is_error_and_matching_component_has_none() -> None:
    problem = optional_constraint_sphere_problem()
    root = _extra_root(SwapMutation())

    diagnostics = _representation_diagnostics(root, problem)

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.code == "incompatible_representation"
    assert diagnostic.path == Position.parse("strategy.extra")
    assert "SwapMutation requires representation kind 'permutation'" in (
        diagnostic.message
    )
    assert "the space provides 'vector'" in diagnostic.message
    assert "representation_kind_mismatch" in diagnostic.message
    assert "provided kind='vector'" in diagnostic.message
    assert "required kind='permutation'" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]

    valid_problem = optional_constraint_sphere_problem()
    valid_root = _extra_root(MutationUniform())
    assert _representation_diagnostics(valid_root, valid_problem) == []
    assert validate_preparation(valid_root, valid_problem) == []


def test_parameter_mismatch_is_error_and_matching_lengths_have_none() -> None:
    problem = short_sequence_problem()
    root = _extra_root(SequenceMutation(min_length=3, max_length=4))

    diagnostics = _representation_diagnostics(root, problem)

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.code == "incompatible_representation"
    assert diagnostic.path == Position.parse("strategy.extra")
    assert "requires representation kind 'sequence'" in diagnostic.message
    assert "and the space provides 'sequence'" in diagnostic.message
    assert "fixed_mismatch" in diagnostic.message
    assert "provided=2" in diagnostic.message
    assert "required=3" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]

    valid_problem = short_sequence_problem()
    valid_root = _extra_root(SequenceMutation(min_length=2, max_length=4))
    assert _representation_diagnostics(valid_root, valid_problem) == []
    assert validate_preparation(valid_root, valid_problem) == []


def test_deferred_unification_conflict_is_error() -> None:
    space = ObjectSpace(
        RepresentationSpec(
            kind="sequence",
            parameters=(ParameterSpec(name="alphabet", value=Var(name="alphabet")),),
        )
    )
    problem = _problem_with_space(space)
    root = _extra_root(SequenceMutation(alphabet=("a",)))

    diagnostics = _representation_diagnostics(root, problem)

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.code == "incompatible_representation"
    assert diagnostic.path == Position.parse("strategy.extra")
    assert "containment_undecided" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_unknown_representation_parameter_is_error() -> None:
    space = ObjectSpace(
        RepresentationSpec(
            kind="vector",
            parameters=(ParameterSpec(name="bogus", value=Fixed(value=1)),),
        )
    )
    problem = _problem_with_space(space)
    root = _extra_root(MutationUniform())

    diagnostics = _representation_diagnostics(root, problem)

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.code == "incompatible_representation"
    assert diagnostic.path == Position.parse("strategy.extra")
    assert "unknown variable 'bogus'" in diagnostic.message
    assert validate_preparation(root, problem) == [str(diagnostic)]


def test_unreadable_requirement_is_cannot_verify_warning() -> None:
    problem = optional_constraint_sphere_problem()
    root = _extra_root(_malformed_mutation())

    diagnostics = _representation_diagnostics(root, problem)

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.code == "cannot_verify_component_requirement"
    assert diagnostic.path == Position.parse("strategy.extra")
    assert "The representation requirement for MutationUniform" in (diagnostic.message)
    assert "cannot be read: ValidationError:" in diagnostic.message
    assert validate_preparation(root, problem) == []

    valid_problem = optional_constraint_sphere_problem()
    valid_root = _extra_root(MutationUniform())
    assert _representation_diagnostics(valid_root, valid_problem) == []
    assert validate_preparation(valid_root, valid_problem) == []


def test_undeclared_requirement_is_ignored() -> None:
    problem = linear_permutation_problem()
    root = _extra_root(MeanPrediction())

    assert _representation_diagnostics(root, problem) == []
    assert validate_preparation(root, problem) == []


def test_unreadable_space_representation_is_cannot_verify_warning() -> None:
    problem = _problem_with_space(_UnreadableSpace())
    root = _extra_root(MutationUniform())
    require(root.strategy).other = SwapMutation()

    diagnostics = _representation_diagnostics(root, problem)

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.code == "cannot_verify_component_requirement"
    assert diagnostic.path == ContractPath(components=("problem", "space"))
    assert "cannot be verified because problem.space.representation" in (
        diagnostic.message
    )
    assert "RuntimeError: representation unavailable" in diagnostic.message
    assert validate_preparation(root, problem) == []

    undeclared_problem = _problem_with_space(_UnreadableSpace())
    undeclared_root = _extra_root(MeanPrediction())
    assert _representation_diagnostics(undeclared_root, undeclared_problem) == []
    assert validate_preparation(undeclared_root, undeclared_problem) == []


@pytest.mark.parametrize("space", (_MissingSpace(), _NonSpecSpace()))
def test_missing_or_non_spec_space_representation_is_cannot_verify_warning(
    space: object,
) -> None:
    problem = _problem_with_space(space)
    root = _extra_root(MutationUniform())

    diagnostics = _representation_diagnostics(root, problem)

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.code == "cannot_verify_component_requirement"
    assert diagnostic.path == ContractPath(components=("problem", "space"))
    assert "has no RepresentationSpec representation" in diagnostic.message
    assert validate_preparation(root, problem) == []


def test_representation_requirement_is_read_once_on_mismatch() -> None:
    problem = optional_constraint_sphere_problem()
    component = _CountingRequirement(RepresentationSpec(kind="permutation"))
    root = _extra_root(component)

    diagnostics = diagnostics_for_code(root, problem, "incompatible_representation")

    assert len(diagnostics) == 1
    assert component.read_count == 1


def test_representation_requirement_is_read_once_on_error() -> None:
    problem = optional_constraint_sphere_problem()
    component = _RaisingRequirement()
    root = _extra_root(component)

    diagnostics = diagnostics_for_code(
        root, problem, "cannot_verify_component_requirement"
    )

    assert len(diagnostics) == 1
    assert component.read_count == 1


def test_wrapped_representation_mismatch_reports_once_at_wrapper() -> None:
    problem = optional_constraint_sphere_problem()
    root = _extra_root(PostMutation(SwapMutation()))

    diagnostics = _representation_diagnostics(root, problem)

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.ERROR
    assert diagnostic.code == "incompatible_representation"
    assert diagnostic.path == Position.parse("strategy.extra")
    assert validate_preparation(root, problem) == [str(diagnostic)]


@pytest.mark.parametrize(
    ("problem", "reason"),
    (
        (_NoSpaceProblem(), "problem.space is not available"),
        (_RaisingSpaceProblem(), "RuntimeError: space unavailable"),
    ),
    ids=("missing-space", "raising-space"),
)
def test_missing_or_unreadable_problem_space_is_cannot_verify_warning(
    problem: object, reason: str
) -> None:
    root = _extra_root(MutationUniform())

    diagnostics = _representation_diagnostics(root, _malformed_problem(problem))

    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.code == "cannot_verify_component_requirement"
    assert diagnostic.path == ContractPath(components=("problem", "space"))
    assert reason in diagnostic.message
    assert validate_preparation(root, _malformed_problem(problem)) == []


@pytest.mark.parametrize(
    "problem",
    (_NoSpaceProblem(), _RaisingSpaceProblem()),
    ids=("missing-space", "raising-space"),
)
def test_missing_or_unreadable_problem_space_is_ignored_without_requirement(
    problem: object,
) -> None:
    root = _extra_root(MeanPrediction())

    assert _representation_diagnostics(root, _malformed_problem(problem)) == []
    assert validate_preparation(root, _malformed_problem(problem)) == []


def test_representation_check_does_not_change_tree_or_bindings() -> None:
    problem = optional_constraint_sphere_problem()
    root = _extra_root(SwapMutation())
    before_tree = build_tree(root)
    before_fingerprint = capture_configuration(before_tree).fingerprint()
    before_state = tree_state(before_tree)
    assert all(_binding_of(component) is None for component in before_tree.values())

    diagnostics = _representation_diagnostics(root, problem)

    assert [item.code for item in diagnostics] == ["incompatible_representation"]
    after_tree = build_tree(root)
    assert capture_configuration(after_tree).fingerprint() == before_fingerprint
    assert tree_state(after_tree) == before_state
    assert all(_binding_of(component) is None for component in after_tree.values())
