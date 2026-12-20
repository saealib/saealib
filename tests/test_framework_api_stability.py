"""Drift guards for the framework-extension API surface."""

from __future__ import annotations

from typing import cast

from saealib.core.compiler import (
    CompileContext,
    Compiler,
    ComponentGraph,
    ComponentNode,
    NodeRef,
)
from saealib.core.contracts import (
    MANY,
    AssumptionSet,
    ComponentContract,
    DataSpec,
    PortContract,
    PortDirection,
    PortSpec,
    ServiceRequirement,
    StateContract,
)
from saealib.core.state import USER_DATA, StateView
from saealib.core.state.patch import StatePatch
from saealib.space import VectorSpace


class _CountingComponent:
    def __init__(self) -> None:
        self.contract_calls = 0

    def contract(self) -> ComponentContract:
        self.contract_calls += 1
        return ComponentContract(
            state=StateContract(reads=(USER_DATA,), writes=(USER_DATA,))
        )

    def execute(self, state: StateView) -> StatePatch:
        return StatePatch(writes={USER_DATA: cast(int, state.get(USER_DATA)) + 1})


class _MutableContractComponent(_CountingComponent):
    def __init__(self) -> None:
        super().__init__()
        self.fixed_size = False

    def contract(self) -> ComponentContract:
        self.contract_calls += 1
        return ComponentContract(
            state=StateContract(reads=(USER_DATA,), writes=(USER_DATA,)),
            assumptions=AssumptionSet({"population.fixed_size": self.fixed_size}),
        )


class _ServiceCountingComponent(_CountingComponent):
    def contract(self) -> ComponentContract:
        self.contract_calls += 1
        return ComponentContract(
            ports={
                "provider": PortContract(
                    outputs=(
                        PortSpec(
                            name="value",
                            direction=PortDirection.OUTPUT,
                            data=DataSpec(kind="Population"),
                            cardinality=MANY,
                            required_services=(
                                ServiceRequirement(name="BoundsService"),
                            ),
                        ),
                    ),
                ),
            },
        )


def _graph(component: object) -> ComponentGraph:
    return ComponentGraph(
        nodes=(ComponentNode(component_id="component", component=component),),
        entry_points=(NodeRef(component_id="component"),),
    )


def test_graph_mutation_is_reflected_in_each_compile_snapshot() -> None:
    component = _MutableContractComponent()
    graph = _graph(component)
    assert component.contract_calls == 0

    component.fixed_size = True
    first = Compiler().compile(
        graph,
        CompileContext(initial_state_keys=frozenset({USER_DATA})),
    )
    assert component.contract_calls == 1
    assert first.contract_snapshots[0][1].assumptions["population.fixed_size"]

    component.fixed_size = False
    second = Compiler().compile(
        first.graph,
        CompileContext(initial_state_keys=frozenset({USER_DATA})),
    )
    assert component.contract_calls == 2
    assert not second.contract_snapshots[0][1].assumptions["population.fixed_size"]


def test_service_resolution_preserves_the_compile_snapshot() -> None:
    component = _ServiceCountingComponent()
    plan = Compiler().compile(
        _graph(component),
        CompileContext(space=VectorSpace(dim=1, lb=[0.0], ub=[1.0])),
    )

    assert component.contract_calls == 1
    assert plan.graph.node_by_id("component").resolved_services["BoundsService"]
    assert plan.contract_snapshots[0][1] is plan.graph.node_by_id("component").contract
