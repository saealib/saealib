"""Tests for the comparator as an Optimizer binding slot."""

from __future__ import annotations

from pathlib import Path

import pytest

from saealib.comparator import SingleObjectiveComparator
from saealib.comparator.constraint_rule import FeasibilityFirst
from saealib.registry import build, to_spec

_SRC = Path(__file__).parents[1] / "src" / "saealib"


def test_runtime_reads_the_comparator_from_the_state() -> None:
    problems = sorted(_SRC.rglob("*.py"))
    direct_reads = {
        path.relative_to(_SRC).as_posix(): line
        for path in problems
        for line in path.read_text(encoding="utf-8").splitlines()
        if "problem.comparator" in line
    }

    assert set(direct_reads) <= {"optimizer.py"}, direct_reads


def test_comparator_spec_round_trip() -> None:
    comparator = SingleObjectiveComparator(
        eps_obj=1e-3,
        constraint_rule=FeasibilityFirst(eps_cv=0.5),
    )

    rebuilt = build(to_spec(comparator))

    assert isinstance(rebuilt, SingleObjectiveComparator)
    assert rebuilt.constraint_rule.eps_cv == pytest.approx(0.5)
    assert rebuilt.eps_obj == pytest.approx(1e-3)
