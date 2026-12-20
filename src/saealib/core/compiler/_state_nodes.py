"""Compiler nodes for external state values and state-flow transforms."""

from __future__ import annotations

from types import SimpleNamespace

from saealib.core.compiler.graph import ComponentNode
from saealib.core.contracts.contract import ComponentContract
from saealib.core.contracts.data import DataSpec
from saealib.core.contracts.flow import _transform_input_data
from saealib.core.contracts.ports import PortContract, PortDirection, PortSpec
from saealib.core.state import StateKey


def _unique_id(base: str, used: set[str]) -> str:
    candidate = base
    occurrence = 2
    while candidate in used:
        candidate = f"{base}_{occurrence}"
        occurrence += 1
    used.add(candidate)
    return candidate


def state_source_node(
    key: StateKey[object],
    target_id: str,
    target_port: PortSpec,
    transforms=(),
    *,
    used_ids: set[str] | None = None,
) -> ComponentNode:
    """Create the external state node feeding a compiler dataflow input."""
    source_id = _state_id(key, target_id)
    if used_ids is not None:
        source_id = _unique_id(source_id, used_ids)
    contract = ComponentContract(
        ports={
            "state": PortContract(
                outputs=(
                    PortSpec(
                        name="value",
                        direction=PortDirection.OUTPUT,
                        data=_transform_input_data(target_port.data, tuple(transforms)),
                        cardinality=target_port.cardinality,
                    ),
                )
            )
        }
    )
    component = SimpleNamespace(
        state_key=key,
        target_id=target_id,
        contract=lambda: contract,
    )
    return ComponentNode(component_id=source_id, component=component, role="state")


def state_flow_node(
    key: StateKey[object], node_id: str, data: DataSpec, *, used_ids: set[str]
) -> ComponentNode:
    """Create a compiler node carrying transformed state between calls."""
    component_id = _unique_id(_state_id(key, node_id) + "__flow", used_ids)
    contract = ComponentContract(
        ports={
            "state": PortContract(
                inputs=(
                    PortSpec(
                        name="value",
                        direction=PortDirection.INPUT,
                        data=data,
                        cardinality="MANY",
                    ),
                ),
                outputs=(
                    PortSpec(
                        name="value",
                        direction=PortDirection.OUTPUT,
                        data=data,
                        cardinality="MANY",
                    ),
                ),
            )
        }
    )
    component = SimpleNamespace(
        state_key=key, flow_origin=node_id, contract=lambda: contract
    )
    return ComponentNode(component_id=component_id, component=component, role="state")


def _state_id(key: StateKey[object], target_id: str) -> str:
    namespace = key.namespace.encode("utf-8").hex()
    name = key.name.encode("utf-8").hex()
    target = target_id.encode("utf-8").hex()
    return f"__state_{namespace}_{name}_{key.schema_version}_{target}"
