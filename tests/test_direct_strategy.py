"""Tests for DirectStrategy."""

from __future__ import annotations

from saealib.strategies.base import OptimizationStrategy
from saealib.strategies.direct import DirectStrategy


class TestDirectStrategy:
    def test_requires_surrogate_is_false(self):
        assert DirectStrategy().requires_surrogate is False

    def test_is_optimization_strategy_subclass(self):
        assert isinstance(DirectStrategy(), OptimizationStrategy)

    def test_pipeline_initially_none(self):
        assert DirectStrategy().pipeline is None


def test_importable_from_top_level():
    import saealib

    assert hasattr(saealib, "DirectStrategy")
    assert saealib.DirectStrategy is DirectStrategy  # type: ignore[attr-defined]


def test_importable_from_strategies():
    import saealib.strategies as m

    assert m.DirectStrategy is DirectStrategy
