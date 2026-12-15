"""Representation requirements declared by built-in components."""

from __future__ import annotations

import numpy as np
import pytest

from saealib.algorithms import (
    GA,
    PSO,
    DeapGenerateUpdateAlgorithm,
    PymooAlgorithm,
)
from saealib.component import Component
from saealib.component.representation import (
    _component_representation_match,
    _component_representation_requirement,
)
from saealib.core.contracts import (
    Contained,
    Fixed,
    ParameterSpec,
    RepresentationSpec,
)
from saealib.exceptions import ValidationError
from saealib.execution.initializer import (
    GenomeInitializer,
    LHSInitializer,
    RandomInitializer,
    SobolInitializer,
)
from saealib.operators import (
    CrossoverBLXAlpha,
    CrossoverCategorical,
    CrossoverIntegerSBX,
    CrossoverOnePoint,
    CrossoverSBX,
    CrossoverTwoPoint,
    CrossoverUniform,
    DuplicateElimination,
    MutationCategorical,
    MutationGaussian,
    MutationIntegerUniform,
    MutationPolynomial,
    MutationUniform,
    OrderCrossover,
    SequenceMutation,
    SwapMutation,
)
from saealib.operators.selection import SequentialSelection, TruncationSelection
from saealib.problem import Problem
from saealib.space import PermutationSpace, SequenceSpace, VectorSpace
from saealib.surrogate.base import ComparisonSurrogate
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.wrappers import (
    _PostCrossover,
    _PostFitComparisonSurrogate,
    _PostFitSurrogate,
    _PostMutation,
)


class _Undeclared(Component):
    pass


class _NoneRequirement(Component):
    _representation_requirement = None


class _ClassRequirement(Component):
    _representation_requirement = RepresentationSpec(kind="vector")


class _InstanceRequirement(Component):
    def __init__(self) -> None:
        self._representation_requirement = RepresentationSpec(kind="permutation")


class _MalformedRequirement(Component):
    _representation_requirement = "vector"


class _DeclaringComparison(ComparisonSurrogate):
    _representation_requirement = RepresentationSpec(kind="permutation")

    def fit(self, train_x, train_y) -> None:
        return None

    def predict_proba(self, test_x) -> SurrogatePrediction:
        raise NotImplementedError


def _vector_space(dim: int = 2) -> VectorSpace:
    return VectorSpace(dim=dim, lb=[-1.0] * dim, ub=[1.0] * dim)


def _vector_problem(dim: int = 3) -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0] * dim,
        ub=[1.0] * dim,
    )


def _single_reason(result, reason: str) -> bool:
    return len(result.findings) == 1 and result.findings[0].reason == reason


def _assert_matches_and_rejects(
    component: object,
    matching: RepresentationSpec,
    mismatching: RepresentationSpec,
) -> None:
    accepted = _component_representation_match(component, matching)
    assert accepted is not None and accepted.unified
    rejected = _component_representation_match(component, mismatching)
    assert rejected is not None and not rejected.unified
    assert _single_reason(rejected, "representation_kind_mismatch")


def test_undeclared_or_none_requirement_reads_and_matches_as_no_requirement() -> None:
    space = _vector_space().representation
    for component in (_Undeclared(), _NoneRequirement()):
        assert _component_representation_requirement(component) is None
        assert _component_representation_match(component, space) is None


def test_requirement_reads_class_and_instance_attributes() -> None:
    requirement = _component_representation_requirement(_ClassRequirement())
    assert requirement == RepresentationSpec(kind="vector")
    instance = _component_representation_requirement(_InstanceRequirement())
    assert instance == RepresentationSpec(kind="permutation")


def test_malformed_requirement_raises_validation_error() -> None:
    component = _MalformedRequirement()
    space = _vector_space().representation
    with pytest.raises(ValidationError):
        _component_representation_requirement(component)
    with pytest.raises(ValidationError):
        _component_representation_match(component, space)


@pytest.mark.parametrize(
    "component",
    [
        CrossoverBLXAlpha(prob=1.0, alpha=0.5),
        CrossoverSBX(prob=1.0, eta=2.0),
        CrossoverUniform(prob=1.0),
        CrossoverOnePoint(prob=1.0),
        CrossoverTwoPoint(prob=1.0),
        CrossoverIntegerSBX(prob=1.0, eta=2.0),
        CrossoverCategorical(prob=1.0),
        MutationUniform(),
        MutationPolynomial(eta=20.0),
        MutationGaussian(sigma=0.5),
        MutationIntegerUniform(),
        MutationCategorical(),
        DuplicateElimination(),
    ],
    ids=lambda component: type(component).__name__,
)
def test_vector_operators_match_vector_spaces_and_reject_other_kinds(
    component: Component,
) -> None:
    requirement = _component_representation_requirement(component)
    assert requirement == RepresentationSpec(kind="vector")
    _assert_matches_and_rejects(
        component,
        _vector_space().representation,
        PermutationSpace(3).representation,
    )


def test_genetic_and_particle_swarm_components_declare_vector_requirement() -> None:
    problem = _vector_problem(3)
    components = (
        GA(
            CrossoverSBX(0.9, 15.0),
            MutationUniform(),
            SequentialSelection(),
            TruncationSelection(),
        )._for_driver(problem=problem),
        PSO()._for_driver(problem=problem),
    )
    matching = _vector_space(3).representation
    mismatching = PermutationSpace(3).representation
    for component in components:
        requirement = _component_representation_requirement(component)
        assert requirement == RepresentationSpec(kind="vector")
        _assert_matches_and_rejects(component, matching, mismatching)


def test_pymoo_component_declares_vector_requirement() -> None:
    pytest.importorskip("pymoo")
    from pymoo.algorithms.soo.nonconvex import ga as pymoo_ga

    problem = _vector_problem(3)
    component = PymooAlgorithm(pymoo_ga.GA(pop_size=4))._for_driver(problem=problem)
    requirement = _component_representation_requirement(component)
    assert requirement == RepresentationSpec(kind="vector")
    _assert_matches_and_rejects(
        component,
        _vector_space(3).representation,
        PermutationSpace(3).representation,
    )


def test_deap_component_declares_vector_requirement() -> None:
    pytest.importorskip("deap")
    from deap import cma

    problem = _vector_problem(3)
    component = DeapGenerateUpdateAlgorithm(
        cma.Strategy([0.3, 0.3, 0.3], 1.0, lambda_=4)
    )._for_driver(problem=problem)
    requirement = _component_representation_requirement(component)
    assert requirement == RepresentationSpec(kind="vector")
    _assert_matches_and_rejects(
        component,
        _vector_space(3).representation,
        PermutationSpace(3).representation,
    )


def test_vector_initializers_match_vector_spaces_and_reject_other_kinds() -> None:
    matching = _vector_space().representation
    mismatching = PermutationSpace(3).representation
    initializers = (
        LHSInitializer(4, 2),
        RandomInitializer(4, 2),
        SobolInitializer(4, 2),
    )
    for initializer in initializers:
        requirement = _component_representation_requirement(initializer)
        assert requirement == RepresentationSpec(kind="vector")
        _assert_matches_and_rejects(initializer, matching, mismatching)
    genome = GenomeInitializer(4, 2)
    assert _component_representation_requirement(genome) is None
    assert _component_representation_match(genome, matching) is None


def test_permutation_operators_match_permutation_and_reject_vector_spaces() -> None:
    matching = PermutationSpace(3).representation
    other_length = PermutationSpace(4).representation
    mismatching = _vector_space(3).representation
    for component in (OrderCrossover(), SwapMutation()):
        requirement = _component_representation_requirement(component)
        assert requirement == RepresentationSpec(kind="permutation")
        _assert_matches_and_rejects(component, matching, mismatching)
        accepted_other_length = _component_representation_match(component, other_length)
        assert accepted_other_length is not None and accepted_other_length.unified


def test_sequence_mutation_declares_configured_alphabet_and_lengths() -> None:
    mutation = SequenceMutation(alphabet=("a", "b"), min_length=1, max_length=3)
    requirement = _component_representation_requirement(mutation)
    assert requirement == RepresentationSpec(
        kind="sequence",
        parameters=(
            ParameterSpec(
                name="alphabet", value=Contained(values=frozenset({"a", "b"}))
            ),
            ParameterSpec(name="min_length", value=Fixed(value=1)),
            ParameterSpec(name="max_length", value=Fixed(value=3)),
        ),
    )
    matching = SequenceSpace(("a", "b", "c"), min_length=1, max_length=3)
    accepted = _component_representation_match(mutation, matching.representation)
    assert accepted is not None and accepted.unified

    missing_alphabet = SequenceSpace(("a", "z"), min_length=1, max_length=3)
    rejected_alphabet = _component_representation_match(
        mutation, missing_alphabet.representation
    )
    assert rejected_alphabet is not None and not rejected_alphabet.unified
    assert _single_reason(rejected_alphabet, "containment_unsatisfied")

    wrong_min = SequenceSpace(("a", "b", "c"), min_length=2, max_length=3)
    rejected_min = _component_representation_match(mutation, wrong_min.representation)
    assert rejected_min is not None and not rejected_min.unified
    assert _single_reason(rejected_min, "fixed_mismatch")
    assert rejected_min.findings[0].variable == "min_length"

    wrong_max = SequenceSpace(("a", "b", "c"), min_length=1, max_length=4)
    rejected_max = _component_representation_match(mutation, wrong_max.representation)
    assert rejected_max is not None and not rejected_max.unified
    assert _single_reason(rejected_max, "fixed_mismatch")
    assert rejected_max.findings[0].variable == "max_length"

    alphabet_only = SequenceMutation(alphabet=("a",), min_length=2)
    assert _component_representation_requirement(alphabet_only) == (
        RepresentationSpec(
            kind="sequence",
            parameters=(
                ParameterSpec(
                    name="alphabet", value=Contained(values=frozenset({"a"}))
                ),
            ),
        )
    )
    accepted_alphabet = _component_representation_match(
        alphabet_only, matching.representation
    )
    assert accepted_alphabet is not None and accepted_alphabet.unified

    length_only = SequenceMutation(min_length=2, max_length=3)
    assert _component_representation_requirement(length_only) == RepresentationSpec(
        kind="sequence",
        parameters=(
            ParameterSpec(name="min_length", value=Fixed(value=2)),
            ParameterSpec(name="max_length", value=Fixed(value=3)),
        ),
    )
    matching_lengths = SequenceSpace(("x", "y"), min_length=2, max_length=3)
    accepted_lengths = _component_representation_match(
        length_only, matching_lengths.representation
    )
    assert accepted_lengths is not None and accepted_lengths.unified
    wrong_lengths = SequenceSpace(("x", "y"), min_length=2, max_length=4)
    rejected_lengths = _component_representation_match(
        length_only, wrong_lengths.representation
    )
    assert rejected_lengths is not None and not rejected_lengths.unified
    assert _single_reason(rejected_lengths, "fixed_mismatch")

    generic = SequenceMutation()
    assert _component_representation_requirement(generic) == RepresentationSpec(
        kind="sequence"
    )
    accepted_generic = _component_representation_match(generic, matching.representation)
    assert accepted_generic is not None and accepted_generic.unified


def test_wrappers_carry_inner_representation_requirement() -> None:
    crossover = _PostCrossover(CrossoverBLXAlpha(prob=1.0, alpha=0.5))
    assert _component_representation_requirement(crossover) == RepresentationSpec(
        kind="vector"
    )
    mutation = _PostMutation(MutationUniform())
    assert _component_representation_requirement(mutation) == RepresentationSpec(
        kind="vector"
    )
    surrogate = _PostFitSurrogate(_DeclaringComparison())
    assert _component_representation_requirement(surrogate) == RepresentationSpec(
        kind="permutation"
    )
    comparison = _PostFitComparisonSurrogate(_DeclaringComparison())
    assert _component_representation_requirement(comparison) == RepresentationSpec(
        kind="permutation"
    )
