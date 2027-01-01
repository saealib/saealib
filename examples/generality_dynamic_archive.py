"""Warm-start optimizations of changing environments from stored archives.

Each environment is a separate run.  The archive of a finished run is kept by
name; a later run on a nearby environment starts from the stored solutions,
which an initializer returns as the candidates of step 0 so that the new
problem evaluates them again.
"""

import numpy as np

import saealib as sl
from saealib import (
    Optimizer,
    max_fe,
)

try:
    from examples._support import reference_problem
except ModuleNotFoundError:
    from _support import reference_problem


class StoredSolutions(sl.initializer.Initializer):
    """Start a run from stored decision vectors, evaluated on the new problem."""

    def __init__(self, x: np.ndarray) -> None:
        self.x = np.array(x, dtype=np.float64, copy=True)

    def initial_candidates(self, population, archive, *, limit):
        """Return the stored rows as the candidates of step 0."""
        rows = self.x if limit is None else self.x[:limit]
        candidates = population.empty_like(capacity=len(rows))
        candidates.extend({"x": rows})
        return candidates


def run_environment(shift: float, seed: int, budget: int, initializer):
    """Optimize one environment and return its final archive columns."""
    optimizer = Optimizer(
        reference_problem(shift=shift),
        initializer=initializer,
        strategy=sl.strategy.Direct(n_offspring=2, algorithm=sl.algorithm.PSO()),
        termination=max_fe(budget),
    )
    with optimizer.create_runtime(seed=seed) as runtime:
        runtime.run()
        archive = runtime.result().archive
        return {"x": archive.get_array("x").copy(), "f": archive.get_array("f").copy()}


def main():
    """Run three environments and warm-start the last from the nearest stored one."""
    archives = {
        "env_0": run_environment(0.0, 0, 4, sl.initializer.LHS(2, 2, 0)),
    }
    archives["env_10"] = run_environment(
        10.0, 10, 8, StoredSolutions(archives["env_0"]["x"])
    )

    target_environment = 9.0
    selected_name = min(
        archives,
        key=lambda name: abs(float(name.removeprefix("env_")) - target_environment),
    )
    selected = archives[selected_name]
    final = run_environment(target_environment, 9, 12, StoredSolutions(selected["x"]))
    return {
        "snapshots": (archives["env_0"], archives["env_10"]),
        "selected": selected,
        "selected_name": selected_name,
        "final": final,
    }


if __name__ == "__main__":
    main()
