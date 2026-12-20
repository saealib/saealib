from __future__ import annotations

from dataclasses import dataclass

from saealib.core.compiler import (
    Compiler,
    lower_pipeline,
)
from saealib.core.compiler.graph import DataEdge
from saealib.core.contracts import (
    ComponentContract,
    DataSpec,
    PortContract,
    PortDirection,
    PortSpec,
    StageFlowSummary,
    StateContract,
    Transform,
)
from saealib.core.state import StateKey
from saealib.pipeline import Branch, Loop, Pipeline, Repeat
from saealib.space.representation import Fixed
from saealib.stages import (
    _builtin_stage_instances_for_contracts,
    discover_builtin_stages,
)


def test_builtin_stages_declare_known_or_state_only_flow() -> None:
    stages = _builtin_stage_instances_for_contracts()
    assert len(stages) == len(discover_builtin_stages()) == 20
    assert all(isinstance(stage.flow_summary(), StageFlowSummary) for stage in stages)
    for stage in stages:
        summary = stage.flow_summary()
        assert summary is not None
        part_names = {part.name for part in stage.contract().parts}
        assert all(call.attribute in part_names for call in summary.calls if part_names)


_FLOW_STATE = StateKey[object](namespace="tests", name="flow_value", schema_version=1)


class _Always:
    def contract(self) -> StateContract:
        return StateContract()

    def evaluate(self, view) -> bool:
        del view
        return True


def test_zero_repeat_keeps_inner_edges_and_does_not_export_inputs() -> None:
    class Node:
        def __init__(self, *, reads: bool = False, writes: bool = False) -> None:
            inputs = (
                (
                    PortSpec(
                        name="value",
                        direction=PortDirection.INPUT,
                        data=DataSpec(kind="Population"),
                        cardinality="MANY",
                    ),
                )
                if reads
                else ()
            )
            outputs = (
                (
                    PortSpec(
                        name="value",
                        direction=PortDirection.OUTPUT,
                        data=DataSpec(kind="Population"),
                        cardinality="MANY",
                    ),
                )
                if writes
                else ()
            )
            self._contract = ComponentContract(
                ports={"node": PortContract(inputs=inputs, outputs=outputs)}
            )

        def contract(self) -> ComponentContract:
            return self._contract

        def execute(self, state):
            return state

    internal = Compiler().compile(
        lower_pipeline(
            Pipeline(
                [
                    Repeat(
                        Pipeline([Node(writes=True), Node(reads=True)]),
                        count=0,
                        name="skip",
                    )
                ]
            )
        )
    )
    assert [
        (edge.source.component_id, edge.target.component_id)
        for edge in internal.graph.data_edges
    ] == [("skip.node0", "skip.node1")]

    unresolved = Compiler().compile(
        lower_pipeline(
            Pipeline([Repeat(Pipeline([Node(reads=True)]), count=0, name="skip")])
        )
    )
    assert any(item.code == "unresolved_input" for item in unresolved.diagnostics)
    assert not unresolved.graph.data_edges


def test_extract_population_genomes_preserves_representation_binding() -> None:
    from saealib.core.compiler import ComponentGraph, ComponentNode, NodeRef

    @dataclass
    class Endpoint:
        kind: str
        output: bool

        def contract(self) -> ComponentContract:
            port = PortSpec(
                name="value",
                direction=(
                    PortDirection.OUTPUT if self.output else PortDirection.INPUT
                ),
                data=DataSpec(
                    kind=self.kind,
                    bindings={"representation": Fixed(value="real")},
                ),
                cardinality="MANY",
            )
            return ComponentContract(
                ports={
                    "role": (
                        PortContract(outputs=(port,))
                        if self.output
                        else PortContract(inputs=(port,))
                    )
                }
            )

    graph = ComponentGraph(
        nodes=(
            ComponentNode(
                component_id="population", component=Endpoint("Population", True)
            ),
            ComponentNode(
                component_id="evaluator", component=Endpoint("GenomeBatch", False)
            ),
        ),
        data_edges=(
            DataEdge(
                source=NodeRef(component_id="population", role="role"),
                target=NodeRef(component_id="evaluator", role="role"),
                source_port="value",
                target_port="value",
                transforms=(Transform(name="extract_population_genomes"),),
            ),
        ),
        entry_points=(NodeRef(component_id="population", role="role"),),
    )
    plan = Compiler().compile(graph)
    assert not [
        item
        for item in plan.diagnostics
        if item.code in {"producer_binding_missing", "incompatible_port"}
    ]


def test_encode_features_does_not_carry_the_input_representation_binding() -> None:
    from saealib.core.compiler import ComponentGraph, ComponentNode, DataEdge, NodeRef

    @dataclass
    class Endpoint:
        kind: str
        output: bool
        representation: str

        def contract(self) -> ComponentContract:
            port = PortSpec(
                name="value",
                direction=(
                    PortDirection.OUTPUT if self.output else PortDirection.INPUT
                ),
                data=DataSpec(
                    kind=self.kind,
                    bindings={"representation": Fixed(value=self.representation)},
                ),
                cardinality="MANY",
            )
            return ComponentContract(
                ports={
                    "role": PortContract(
                        outputs=(port,) if self.output else (),
                        inputs=() if self.output else (port,),
                    )
                }
            )

    graph = ComponentGraph(
        nodes=(
            ComponentNode(
                component_id="population",
                component=Endpoint("Population", True, "categorical"),
            ),
            ComponentNode(
                component_id="model",
                component=Endpoint("FeatureBatch", False, "real"),
            ),
        ),
        data_edges=(
            DataEdge(
                source=NodeRef(component_id="population", role="role"),
                target=NodeRef(component_id="model", role="role"),
                source_port="value",
                target_port="value",
                transforms=(Transform(name="encode_features"),),
            ),
        ),
        entry_points=(NodeRef(component_id="population", role="role"),),
    )
    plan = Compiler().compile(graph)
    schema_errors = [
        item
        for item in plan.diagnostics
        if item.code in {"incompatible_port", "invalid_flow_transform"}
    ]
    assert len(schema_errors) == 1
    assert "producer_binding_missing" in schema_errors[0].message


def test_repeat_and_loop_do_not_export_branch_component_producers() -> None:
    class PortNode:
        def __init__(self, *, reads: bool = False, writes: bool = False) -> None:
            self.reads = reads
            self.writes = writes

        def contract(self) -> ComponentContract:
            input_ports = (
                (
                    PortSpec(
                        name="value",
                        direction=PortDirection.INPUT,
                        data=DataSpec(kind="Population"),
                        cardinality="MANY",
                    ),
                )
                if self.reads
                else ()
            )
            output_ports = (
                (
                    PortSpec(
                        name="value",
                        direction=PortDirection.OUTPUT,
                        data=DataSpec(kind="Population"),
                        cardinality="MANY",
                    ),
                )
                if self.writes
                else ()
            )
            return ComponentContract(
                ports={
                    "node": PortContract(
                        inputs=input_ports,
                        outputs=output_ports,
                    )
                },
                state=StateContract(),
            )

        def execute(self, state):
            return state

    def branch() -> Branch:
        return Branch(
            _Always(),
            then=Pipeline([PortNode(writes=True)]),
            else_=Pipeline([PortNode(writes=True)]),
        )

    cases = (
        Pipeline(
            [
                branch(),
                Loop(Pipeline([PortNode(reads=True)]), until=_Always()),
            ]
        ),
        Pipeline(
            [
                branch(),
                Repeat(Pipeline([PortNode()]), count=1),
                PortNode(reads=True),
            ]
        ),
        Pipeline([Repeat(Pipeline([PortNode(reads=True)]), count=0)]),
    )
    for pipeline in cases:
        plan = Compiler().compile(lower_pipeline(pipeline))
        assert any(item.code == "unresolved_input" for item in plan.diagnostics)
        assert not plan.graph.data_edges
