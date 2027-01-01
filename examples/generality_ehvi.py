"""Deterministic two-objective optimization with EHVI."""

import saealib as sl
from saealib import (
    Optimizer,
    max_fe,
)

try:
    from examples._support import two_objective_problem
except ModuleNotFoundError:
    from _support import two_objective_problem


def main():
    """Run a small two-objective EHVI optimization."""
    seed = 5
    problem = two_objective_problem()
    optimizer = Optimizer(
        problem,
        initializer=sl.initializer.LHS(6, problem.dim, seed),
        algorithm=sl.algorithm.GA(
            crossover=sl.crossover.SBX(prob=0.9, eta=15),
            mutation=sl.mutation.Polynomial(eta=20),
            parent_selection=sl.parent_selection.Sequential(),
            survivor_selection=sl.survivor_selection.Truncation(),
        ),
        surrogate=sl.surrogate.SklearnGPR(alpha=1e-6, optimizer=None, random_state=seed),
        acquisition=sl.acquisition.EHVI(n_samples=32),
        strategy=sl.strategy.IndividualBased(0.5),
        termination=max_fe(12),
    )
    with optimizer.create_runtime(seed=seed) as runtime:
        return runtime.run()


if __name__ == "__main__":
    main()
