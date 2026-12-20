"""Private pymoo metadata problem shared by optional pymoo adapters."""

from typing import Any

from pymoo.core.problem import Problem


class _MetadataProblem(Problem):
    """Problem shim carrying dimensions and bounds for pymoo operators."""

    def _evaluate(self, x: Any, out: Any, *args: Any, **kwargs: Any) -> None:
        pass
