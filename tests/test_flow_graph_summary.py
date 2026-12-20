from __future__ import annotations

from saealib.core.contracts import (
    StageFlowSummary,
    StateContract,
)
from saealib.core.state import StateKey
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
