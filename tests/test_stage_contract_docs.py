"""Focused checks for generated operational Stage contract documentation."""

from __future__ import annotations

from pathlib import Path

import saealib.stages as stages_module
from saealib._stage_docs import (
    render_stage_contracts,
)
from saealib.pipeline import Stage
from saealib.stages import discover_builtin_stages

DOCS_ROOT = Path(__file__).parents[1] / "docs"
STAGE_PAGE = "concepts/observation_and_state/stage.md"
DOCS_PATH = DOCS_ROOT / "en" / STAGE_PAGE
EXTENSION_DOCS_PATH = DOCS_ROOT / "en/concepts/extension_guidelines.md"


def test_production_discovery_lists_all_operational_stages() -> None:
    stages = discover_builtin_stages()
    module_classes = tuple(
        cls
        for cls in vars(stages_module).values()
        if isinstance(cls, type)
        and cls is not Stage
        and issubclass(cls, Stage)
        and cls.__module__ == stages_module.__name__
        and "contract" in cls.__dict__
    )

    # Independent floor: dropping one current built-in from production
    # discovery must fail even if the module scan below is changed with it.
    assert len(stages) >= 8
    assert len(set(stages)) == len(stages)
    assert all(issubclass(stage, Stage) for stage in stages)
    assert stages == module_classes


def test_generated_table_is_contract_driven() -> None:
    table = render_stage_contracts()
    assert "| CountGenerationStage | count_generation |" in table
    assert "`proposals.offspring`" in table
