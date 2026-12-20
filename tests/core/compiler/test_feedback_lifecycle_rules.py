"""Tests for lifecycle verification and compile-time accumulation."""

from __future__ import annotations

from dataclasses import dataclass

from saealib._preparation_vocabulary import COMPLETE_BATCH, PARTIAL_ALLOWED
from saealib.core.compiler import (
    CompileContext,
    Compiler,
    ComponentGraph,
    ComponentNode,
    DataEdge,
    NodeRef,
)
from saealib.core.compiler.adapters import (
    DEFAULT_ADAPTER_REGISTRY,
)
from saealib.core.contracts import (
    MANY,
    ComponentContract,
    DataSpec,
    FeedbackContract,
    LifecycleContract,
    PortContract,
    PortDirection,
    PortSpec,
)


@dataclass(frozen=True)
class _Endpoint:
    data: DataSpec
    direction: PortDirection
    completion: str | None = None

    def contract(self) -> ComponentContract:
        port = PortSpec(
            name="value",
            direction=self.direction,
            data=self.data,
            cardinality=MANY,
        )
        role = (
            PortContract(outputs=(port,))
            if self.direction is PortDirection.OUTPUT
            else PortContract(inputs=(port,))
        )
        feedback = (
            None
            if self.completion is None
            else FeedbackContract(
                accepted_channels=frozenset({"true"}),
                completion=self.completion,
            )
        )
        return ComponentContract(
            ports={"role": role},
            lifecycle=LifecycleContract(feedback=feedback),
        )


def _feedback_graph(completion: str) -> ComponentGraph:
    return ComponentGraph(
        nodes=(
            ComponentNode(
                component_id="producer",
                component=_Endpoint(
                    data=DataSpec(kind="FeedbackBatch"),
                    direction=PortDirection.OUTPUT,
                ),
            ),
            ComponentNode(
                component_id="consumer",
                component=_Endpoint(
                    data=DataSpec(kind="FeedbackBatch"),
                    direction=PortDirection.INPUT,
                    completion=completion,
                ),
            ),
        ),
        data_edges=(
            DataEdge(
                source=NodeRef(component_id="producer", role="role"),
                target=NodeRef(component_id="consumer", role="role"),
                source_port="value",
                target_port="value",
            ),
        ),
        entry_points=(NodeRef(component_id="producer"),),
    )


def test_partial_allowed_consumer_does_not_get_accumulator() -> None:
    plan = Compiler().compile(
        _feedback_graph(PARTIAL_ALLOWED),
        CompileContext(offered_runtime_capabilities=frozenset({"partial_feedback"})),
    )

    assert not plan.inserted_adapters
    assert not any(
        node.component_id.startswith("__adapter_feedback_accumulator_")
        for node in plan.graph.nodes
    )


def test_accumulator_registry_matcher_requires_both_runtime_and_consumer() -> None:
    graph = _feedback_graph(COMPLETE_BATCH)
    producer = graph.node_by_id("producer")
    consumer = graph.node_by_id("consumer")
    source_port = producer.contract.ports["role"].outputs[0]
    target_port = consumer.contract.ports["role"].inputs[0]

    partial = DEFAULT_ADAPTER_REGISTRY.candidates(
        source_port.data,
        target_port.data,
        compile_context=CompileContext(
            offered_runtime_capabilities=frozenset({"partial_feedback"})
        ),
        source_node=producer,
        target_node=consumer,
        source_port=source_port,
        target_port=target_port,
        graph=graph,
    )
    assert tuple(item.name for item in partial) == ("feedback_accumulator",)

    plan = Compiler().compile(
        graph,
        CompileContext(offered_runtime_capabilities=frozenset({"partial_feedback"})),
    )
    assert [getattr(item, "adapter_name", None) for item in plan.inserted_adapters] == [
        "feedback_accumulator"
    ]
    assert not [
        diagnostic
        for diagnostic in plan.diagnostics
        if diagnostic.severity.value == "error"
    ]

    allowed = _feedback_graph(PARTIAL_ALLOWED)
    partial_target = allowed.node_by_id("consumer")
    partial_candidates = DEFAULT_ADAPTER_REGISTRY.candidates(
        source_port.data,
        partial_target.contract.ports["role"].inputs[0].data,
        compile_context=CompileContext(
            offered_runtime_capabilities=frozenset({"partial_feedback"})
        ),
        source_node=allowed.node_by_id("producer"),
        target_node=partial_target,
        source_port=source_port,
        target_port=partial_target.contract.ports["role"].inputs[0],
        graph=allowed,
    )
    assert not partial_candidates
