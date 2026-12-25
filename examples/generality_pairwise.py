from saealib import (
    PSO,
    IndividualBasedStrategy,
    LHSInitializer,
    Optimizer,
    PairwiseComparisonSet,
    PairwiseSurrogateManager,
    SklearnRFCClassificationSurrogate,
    WinRateAcquisition,
    max_fe,
)

try:
    from examples._support import reference_problem
except ModuleNotFoundError:
    from _support import reference_problem


def main():
    """Run pairwise ranking surrogate optimization."""
    problem = reference_problem()
    manager = PairwiseSurrogateManager(
        SklearnRFCClassificationSurrogate(n_estimators=8, random_state=37),
        training_set=PairwiseComparisonSet(),
    )
    optimizer = Optimizer(
        problem,
        initializer=LHSInitializer(6, 4, 37),
        algorithm=PSO(),
        surrogate=manager,
        acquisition=WinRateAcquisition(),
        strategy=IndividualBasedStrategy(0.5),
        termination=max_fe(20),
    )
    with optimizer.create_runtime(seed=37) as runtime:
        return runtime.run()


if __name__ == "__main__":
    main()
