from __future__ import annotations

from saealib.core.contracts import (
    StageFlowSummary,
)
from saealib.stages import (
    _builtin_stage_instances_for_contracts,
    discover_builtin_stages,
)


def test_builtin_stages_declare_known_or_state_only_flow() -> None:
    stages = _builtin_stage_instances_for_contracts()
    assert len(stages) == len(discover_builtin_stages()) == 19
    assert all(isinstance(stage.flow_summary(), StageFlowSummary) for stage in stages)
    for stage in stages:
        summary = stage.flow_summary()
        assert summary is not None
        part_names = {part.name for part in stage.contract().parts}
        assert all(call.attribute in part_names for call in summary.calls if part_names)
