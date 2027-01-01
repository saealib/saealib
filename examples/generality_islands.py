"""Run two optimizations as a ring of migrating islands."""

import saealib as sl
from saealib import (
    Islands,
    Optimizer,
    max_fe,
)

try:
    from examples._support import reference_problem
except ModuleNotFoundError:
    from _support import reference_problem


def main():
    """Run two optimizers and return their final rows and migration edges."""
    problem = reference_problem()
    optimizers = tuple(
        Optimizer(
            problem.derive(),
            strategy=sl.strategy.Direct(n_offspring=2, algorithm=sl.algorithm.PSO()),
            initializer=sl.initializer.LHS(2, 2, seed),
            termination=max_fe(4),
        )
        for seed in (7, 11)
    )
    islands = Islands(
        optimizers, topology="ring", migration_interval=1, problem=problem
    )
    with islands.create_runtime(seed=7) as runtime:
        runtime.run()
        rows = tuple(
            island.observation.population.get_array("x").copy()
            for island in runtime.optimizer.islands
        )
        events = tuple(runtime.optimizer.migration_events)
    return {"islands": rows, "events": events}


if __name__ == "__main__":
    main()
