"""Run asynchronous steady-state evaluation."""

from saealib import (
    GA,
    AsyncEvaluator,
    CrossoverBLXAlpha,
    LHSInitializer,
    MutationUniform,
    Optimizer,
    SequentialSelection,
    SerialEvaluator,
    SteadyStateStrategy,
    TruncationSelection,
    max_fe,
)

try:
    from examples._support import reference_problem
except ModuleNotFoundError:
    from _support import reference_problem


def main():
    """Run bounded asynchronous evaluation and return its final observation."""
    problem = reference_problem()
    evaluator = AsyncEvaluator(SerialEvaluator(), max_workers=2, max_pending=2)
    optimizer = Optimizer(
        problem,
        strategy=SteadyStateStrategy(
            algorithm=GA(
                crossover=CrossoverBLXAlpha(prob=0.7, alpha=0.4),
                mutation=MutationUniform(prob_var=0.3),
                parent_selection=SequentialSelection(),
                survivor_selection=TruncationSelection(),
            )
        ),
        initializer=LHSInitializer(2, 2, seed=31),
        termination=max_fe(6),
    )
    with optimizer.create_runtime(seed=31, evaluator=evaluator) as runtime:
        return runtime.run()


if __name__ == "__main__":
    main()
