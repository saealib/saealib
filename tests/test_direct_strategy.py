"""Tests for DirectStrategy."""

from __future__ import annotations

from saealib.strategy.base import OptimizationStrategy
from saealib.strategy.direct import DirectStrategy


class TestDirectStrategy:
    def test_requires_surrogate_is_false(self):
        assert DirectStrategy().requires_surrogate is False

    def test_is_optimization_strategy_subclass(self):
        assert isinstance(DirectStrategy(), OptimizationStrategy)


def test_importable_from_top_level():
    import saealib

    assert hasattr(saealib, "DirectStrategy")
    assert saealib.DirectStrategy is DirectStrategy  # type: ignore[attr-defined]


def test_importable_from_strategies():
    import saealib.strategy as m

    assert m.DirectStrategy is DirectStrategy
