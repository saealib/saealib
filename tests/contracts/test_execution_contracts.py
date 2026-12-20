from __future__ import annotations

from typing import Any, cast

from saealib._preparation_vocabulary import RUNTIME_CAPABILITIES
from saealib.core.contracts import (
    StateContract,
)
from saealib.core.state import (
    ARCHIVES_MAIN,
    EVALUATIONS_COUNT,
    RUNTIME_GENERATION,
    RUNTIME_STEP,
)
from saealib.decomposition import (
    Decomposition,
    PBIDecomposition,
    TchebycheffDecomposition,
    WeightedSumDecomposition,
)
from saealib.space.representation import (
    Var,
)
from saealib.termination import (
    Termination,
    f_target,
    max_fe,
    max_gen,
    max_steps,
    stalled,
)


def test_pymoo_partial_tell_capability_is_configuration_dependent() -> None:
    from saealib.algorithms.pymoo_algorithm import PymooAlgorithm

    baseline = PymooAlgorithm(cast(Any, object()), allow_partial_tell=False)
    partial = PymooAlgorithm(cast(Any, object()), allow_partial_tell=True)
    assert baseline._requires_complete_batch
    assert not partial._requires_complete_batch


def test_only_partial_feedback_runtime_capability_is_registered() -> None:
    assert RUNTIME_CAPABILITIES.names() == ("partial_feedback",)


def test_decomposition_contract_declares_objective_to_score_flow() -> None:
    contract = PBIDecomposition().contract()
    role = contract.ports["decomposition"]

    assert role.inputs[0].name == "objectives"
    assert role.inputs[0].data.kind == "FeatureBatch"
    assert isinstance(role.inputs[0].data.bindings["objective_schema"], Var)
    assert role.outputs[0].name == "scores"
    assert role.outputs[0].data.kind == "RowPredicate"
    assert contract.state == StateContract()
    assert WeightedSumDecomposition.contract is Decomposition.contract
    assert TchebycheffDecomposition.contract is Decomposition.contract
    assert PBIDecomposition.contract is Decomposition.contract


def test_termination_contract_tracks_registered_condition_state() -> None:
    assert Termination(max_fe(10)).contract().state == StateContract(
        reads=(EVALUATIONS_COUNT,)
    )
    assert Termination(max_gen(10)).contract().state == StateContract(
        reads=(RUNTIME_GENERATION,)
    )
    assert Termination(max_steps(10)).contract().state == StateContract(
        reads=(RUNTIME_STEP,)
    )
    assert Termination(f_target(0.0)).contract().state == StateContract(
        reads=(ARCHIVES_MAIN,)
    )
    assert Termination(stalled(2)).contract().state == StateContract(
        reads=(ARCHIVES_MAIN, RUNTIME_GENERATION)
    )
    assert Termination(max_fe(10)).contract().ports == {}


def test_termination_contract_is_conservative_for_unknown_callables() -> None:
    called = False

    def condition(_ctx):
        nonlocal called
        called = True
        return False

    assert Termination(condition).contract().state == StateContract(
        reads=(EVALUATIONS_COUNT, RUNTIME_GENERATION, RUNTIME_STEP, ARCHIVES_MAIN),
        reads_enumerable=False,
    )
    assert not called
