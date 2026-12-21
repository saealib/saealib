from saealib import (
    PSO,
    IndividualBasedStrategy,
    LHSInitializer,
    Optimizer,
    ParEGOAcquisition,
    SklearnGPRSurrogate,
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
        initializer=LHSInitializer(2, 2, 23),
        algorithm=PSO(),
        surrogate=SklearnGPRSurrogate(alpha=1e-6, optimizer=None, random_state=23),
        acquisition=ParEGOAcquisition(),
        strategy=IndividualBasedStrategy(0.5),
        termination=max_fe(6),
    )
    with optimizer.create_runtime(seed=23) as runtime:
        return runtime.run()


if __name__ == "__main__":
    main()
