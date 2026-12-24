"""Algorithm context and provider doubles used by algorithm tests."""

from __future__ import annotations

from _algorithm_boundary import StandaloneState


class PopulationCountingContext:
    def __init__(self, ctx: StandaloneState) -> None:
        self._ctx = ctx
        self.population_lookups = 0

    @property
    def population(self):
        self.population_lookups += 1
        return self._ctx.population

    def __getattr__(self, name):
        return getattr(self._ctx, name)


class DiscardingProvider:
    """Minimal provider that silently discards dispatched events."""

    def dispatch(self, event):
        pass
