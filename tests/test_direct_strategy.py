"""Tests for Direct."""

from __future__ import annotations

from saealib.strategy.base import OptimizationStrategy
from saealib.strategy.direct import Direct


class TestDirect:
    def test_requires_surrogate_is_false(self):
        assert Direct().requires_surrogate is False

    def test_is_optimization_strategy_subclass(self):
        assert isinstance(Direct(), OptimizationStrategy)


def test_not_exported_from_top_level():
    import saealib

    assert not hasattr(saealib, "Direct")
    assert "Direct" not in saealib.__all__


def test_importable_from_strategies():
    import saealib.strategy as m

    assert m.Direct is Direct
