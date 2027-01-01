"""Run asynchronous steady-state evaluation."""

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
    """Run bounded asynchronous evaluation and return its final observation."""
    problem = reference_problem()
    evaluator = sl.evaluator.Async(sl.evaluator.Serial(), max_workers=2, max_pending=2)
    optimizer = Optimizer(
        problem,
        strategy=sl.strategy.SteadyState(
            algorithm=sl.algorithm.GA(
                crossover=sl.crossover.BLXAlpha(prob=0.7, alpha=0.4),
                mutation=sl.mutation.Uniform(prob_var=0.3),
                parent_selection=sl.parent_selection.Sequential(),
                survivor_selection=sl.survivor_selection.Truncation(),
            )
        ),
        initializer=sl.initializer.LHS(2, 2, seed=31),
        termination=max_fe(6),
    )
    with optimizer.create_runtime(seed=31, evaluator=evaluator) as runtime:
        return runtime.run()


if __name__ == "__main__":
    main()
