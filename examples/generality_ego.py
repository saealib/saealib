import saealib as sl
from saealib import (
    Optimizer,
    max_fe,
)

try:
    from examples._support import reference_problem
except ModuleNotFoundError:
    from _support import reference_problem


def main():
    """Run ParEGO global optimization."""
    problem = reference_problem()
    optimizer = Optimizer(
        problem,
        initializer=sl.initializer.LHS(2, 2, 23),
        algorithm=sl.algorithm.PSO(),
        surrogate=sl.surrogate.SklearnGPR(alpha=1e-6, optimizer=None, random_state=23),
        acquisition=sl.acquisition.ParEGO(),
        strategy=sl.strategy.IndividualBased(0.5),
        termination=max_fe(6),
    )
    with optimizer.create_runtime(seed=23) as runtime:
        return runtime.run()


if __name__ == "__main__":
    main()
