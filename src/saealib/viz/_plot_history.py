"""Plots for optimization history series."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from saealib._migration import _wrap_keyword_member_check
from saealib.result import Result
from saealib.viz._common import _resolve_axes
from saealib.viz._matplotlib import _require_matplotlib

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def plot_history(
    source: Result,
    value: str | Callable[[Mapping[str, Any]], float],
    *,
    x: str = "fe",
    table: str | None = None,
    ax: Axes | None = None,
    **value_kwargs: Any,
) -> Figure:
    """Plot a scalar series from an optimization history."""
    _require_matplotlib()
    if not isinstance(source, Result):
        raise TypeError(
            "plot_history accepts only a Result; pass runtime.result() or "
            "runtime.result(optimizer)."
        )
    series = source.history_series(value, x=x, table=table, **value_kwargs)
    fig, axes = _resolve_axes(ax)
    axes.plot(series.x, series.y)
    axes.set_xlabel(series.x_name)
    axes.set_ylabel(series.y_name)
    return fig


plot_history = _wrap_keyword_member_check(
    plot_history, scope="history", owner="plot_history"
)
