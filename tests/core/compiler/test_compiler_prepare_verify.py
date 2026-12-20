"""Compile composition over the prepare/verify split."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import pytest

from saealib.core.compiler import (
    CompileContext,
    Compiler,
    ComponentGraph,
    ComponentNode,
    NodeRef,
    ResolutionResult,
    RuleContext,
    RuleRegistry,
)
from saealib.core.compiler.compiler import (
    ExecutablePlan,
    _diagnostic_sort_key,
    _verification_registrations,
)
from saealib.core.compiler.diagnostics import Severity
from saealib.core.compiler.graph import ControlEdge
from saealib.core.contracts import ComponentContract
from saealib.exceptions import ValidationError


class _Component:
    def contract(self) -> ComponentContract:
        return ComponentContract()


def _simple_graph() -> ComponentGraph:
    return ComponentGraph(
        nodes=(ComponentNode(component_id="start", component=_Component()),),
        entry_points=(NodeRef(component_id="start"),),
    )


def _graph_with_wellformedness_error() -> ComponentGraph:
    return ComponentGraph(
        nodes=(ComponentNode(component_id="a", component=_Component()),),
        entry_points=(NodeRef(component_id="a"),),
        control_edges=(
            ControlEdge(
                source=NodeRef(component_id="a"),
                target=NodeRef(component_id="ghost"),
            ),
        ),
    )


def _composed_plan(
    compiler: Compiler, graph: ComponentGraph, context: CompileContext
) -> ExecutablePlan:
    prepared = compiler._prepare(graph, context)
    if prepared.wellformedness_failed:
        return ExecutablePlan(
            graph=prepared.graph,
            diagnostics=tuple(
                sorted(dict.fromkeys(prepared.diagnostics), key=_diagnostic_sort_key)
            ),
            required_runtime_capabilities=frozenset(
                capability
                for node in prepared.graph.nodes
                for capability in node.contract.execution.required_runtime_capabilities
            ),
            active_rule_namespaces=frozenset(),
            active_rule_names=(),
            contract_snapshots=tuple(
                (node.component_id, node.contract) for node in prepared.graph.nodes
            ),
        )
    diagnostics = compiler._verify(prepared)
    verification = _verification_registrations(
        compiler.registry.registrations(), prepared.graph, prepared.context
    )
    active = tuple(
        sorted(
            (*prepared.resolution, *verification),
            key=lambda item: (item.namespace, item.name, item.phase),
        )
    )
    return ExecutablePlan(
        graph=prepared.graph,
        diagnostics=tuple(sorted(dict.fromkeys(diagnostics), key=_diagnostic_sort_key)),
        required_runtime_capabilities=frozenset(
            capability
            for node in prepared.graph.nodes
            for capability in node.contract.execution.required_runtime_capabilities
        ),
        active_rule_namespaces=frozenset(item.namespace for item in active),
        active_rule_names=tuple(f"{item.namespace}:{item.name}" for item in active),
        inserted_adapters=tuple(
            sorted(
                (
                    insertion
                    for node in prepared.graph.nodes
                    if (insertion := getattr(node.component, "insertion", None))
                    is not None
                ),
                key=str,
            )
        ),
        contract_snapshots=tuple(
            (node.component_id, node.contract) for node in prepared.graph.nodes
        ),
    )


def test_prepare_composition_wellformedness_error() -> None:
    compiler = Compiler()
    graph = _graph_with_wellformedness_error()
    context = CompileContext()

    compiled = compiler.compile(graph, context)
    prepared = compiler._prepare(graph, context)
    composed = _composed_plan(compiler, graph, context)

    assert prepared.wellformedness_failed
    assert compiled == composed
    assert compiled.active_rule_namespaces == frozenset()
    assert compiled.active_rule_names == ()


def test_verification_setting_does_not_affect_context_repr_or_equality() -> None:
    enabled = CompileContext()
    disabled = replace(enabled, _verification_enabled=False)

    assert enabled == disabled
    assert "_verification_enabled" not in repr(enabled)
    assert "_verification_enabled" not in repr(disabled)


@dataclass
class _RewritingVerificationRule:
    name: str = "rewriter"
    namespace: str = "test"
    phase: Literal["verification"] = "verification"

    def apply(self, context: RuleContext) -> ResolutionResult:
        node = replace(context.graph.nodes[0], role="rewritten")
        return ResolutionResult(
            graph=replace(context.graph, nodes=(node,)),
            claims=frozenset({context.claim("node", "start")}),
        )


def test_verification_rule_returning_rewrites_is_rejected() -> None:
    compiler = Compiler(RuleRegistry([_RewritingVerificationRule()]))
    graph = _simple_graph()
    context = CompileContext(enabled_rule_namespaces=frozenset({"test"}))

    with pytest.raises(ValidationError):
        compiler.compile(graph, context)

    prepared = compiler._prepare(graph, context)
    with pytest.raises(ValidationError):
        compiler._verify(prepared)


def test_verify_of_a_malformed_graph_keeps_only_the_preparation_diagnostics() -> None:
    compiler = Compiler()
    prepared = compiler._prepare(_graph_with_wellformedness_error(), CompileContext())

    verified = compiler._verify(prepared)

    assert prepared.wellformedness_failed
    assert list(verified) == list(prepared.diagnostics)
    assert any(item.severity is Severity.ERROR for item in verified)
