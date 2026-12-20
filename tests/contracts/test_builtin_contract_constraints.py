"""Constraint locks for built-in contract overrides.

Every built-in ``contract()`` override must add information its family base
does not express.  The representation-fixing operators are the load-bearing
example: their ``Fixed`` representation bindings are what lets the compiler
reject incompatible pairings, so the tests lock them at the contract level
and through the compiler's schema-conflict path.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from saealib import (
    CrossoverCategorical,
    CrossoverIntegerSBX,
    CrossoverSBX,
    MutationCategorical,
    MutationGaussian,
    MutationIntegerUniform,
    MutationPolynomial,
    MutationUniform,
)
from saealib.core.contracts import (
    ComponentContract,
    DataSpec,
    PortContract,
    PortDirection,
    PortSpec,
)
from saealib.operators.crossover import Crossover
from saealib.operators.mutation import Mutation
from saealib.operators.representation import OrderCrossover, SwapMutation
from saealib.space.representation import (
    Fixed,
    Var,
)

_REAL_MUTATIONS = (
    MutationUniform(),
    MutationPolynomial(eta=20.0),
    MutationGaussian(sigma=1.0),
)


@pytest.mark.parametrize("operator", _REAL_MUTATIONS, ids=lambda op: type(op).__name__)
def test_real_mutations_fix_representation_real_on_input_and_output(operator) -> None:
    role = operator.contract().ports["mutation"]
    assert role.inputs[0].data.bindings["representation"] == Fixed(value="real")
    assert role.outputs[0].data.bindings["representation"] == Fixed(value="real")


def test_discrete_representation_operators_fix_their_representation() -> None:
    integer = MutationIntegerUniform().contract().ports["mutation"]
    assert integer.inputs[0].data.bindings["representation"] == Fixed(value="integer")
    assert integer.outputs[0].data.bindings["representation"] == Fixed(value="integer")
    categorical = MutationCategorical().contract().ports["mutation"]
    assert categorical.inputs[0].data.bindings["representation"] == Fixed(
        value="categorical"
    )
    assert categorical.outputs[0].data.bindings["representation"] == Fixed(
        value="categorical"
    )
    permutation = SwapMutation().contract().ports["mutation"]
    for port in (*permutation.inputs, *permutation.outputs):
        assert port.data.bindings["representation"] == Fixed(value="permutation")
    order = OrderCrossover().contract().ports["crossover"]
    for port in (*order.inputs, *order.outputs):
        assert port.data.bindings["representation"] == Fixed(value="permutation")


def test_base_contracts_leave_the_representation_free() -> None:
    mutation = Mutation.contract(MutationUniform())
    binding = mutation.ports["mutation"].inputs[0].data.bindings["representation"]
    assert isinstance(binding, Var)
    crossover = Crossover.contract(CrossoverSBX(0.9, 15.0))
    binding = crossover.ports["crossover"].inputs[0].data.bindings["representation"]
    assert isinstance(binding, Var)


@dataclass(frozen=True)
class _PortEndpoint:
    data: DataSpec
    direction: PortDirection

    def contract(self) -> ComponentContract:
        port = PortSpec(
            name="value",
            direction=self.direction,
            data=self.data,
            cardinality="many",
        )
        role = (
            PortContract(outputs=(port,))
            if self.direction is PortDirection.OUTPUT
            else PortContract(inputs=(port,))
        )
        return ComponentContract(ports={"role": role})


_BUILTIN_CONTRACT_OVERRIDES: tuple[tuple[type, type], ...] = (
    (MutationUniform, Mutation),
    (MutationPolynomial, Mutation),
    (MutationGaussian, Mutation),
    (MutationIntegerUniform, Mutation),
    (MutationCategorical, Mutation),
    (CrossoverSBX, Crossover),
    (CrossoverIntegerSBX, Crossover),
    (CrossoverCategorical, Crossover),
    (SwapMutation, Mutation),
    (OrderCrossover, Crossover),
)


def _construct(operator_class: type):
    construction: dict[type, tuple[tuple, dict]] = {
        MutationUniform: ((), {}),
        MutationPolynomial: ((), {"eta": 20.0}),
        MutationGaussian: ((), {"sigma": 1.0}),
        MutationIntegerUniform: ((), {}),
        MutationCategorical: ((), {}),
        SwapMutation: ((), {}),
        OrderCrossover: ((), {}),
        CrossoverSBX: ((0.9, 15.0), {}),
        CrossoverIntegerSBX: ((0.9, 15.0), {}),
        CrossoverCategorical: ((0.9,), {}),
    }
    positional, keywords = construction[operator_class]
    return operator_class(*positional, **keywords)
