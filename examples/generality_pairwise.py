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
    """Run pairwise ranking surrogate optimization."""
    problem = reference_problem()
    manager = sl.surrogate.manager.Pairwise(
        sl.surrogate.SklearnRFCClassification(n_estimators=8, random_state=37),
        training_set=sl.surrogate.training_set.PairwiseComparison(),
    )
    optimizer = Optimizer(
        problem,
        initializer=sl.initializer.LHS(6, 4, 37),
        algorithm=sl.algorithm.PSO(),
        surrogate=manager,
        acquisition=sl.acquisition.WinRate(),
        strategy=sl.strategy.IndividualBased(0.5),
        termination=max_fe(20),
    )
    with optimizer.create_runtime(seed=37) as runtime:
        return runtime.run()


if __name__ == "__main__":
    main()
