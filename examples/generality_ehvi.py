"""Deterministic two-objective optimization with EHVI."""

from saealib import (
    GA,
    CrossoverSBX,
    IndividualBasedStrategy,
    LHSInitializer,
    MutationPolynomial,
    Optimizer,
    SequentialSelection,
    SklearnGPRSurrogate,
    TruncationSelection,
    max_fe,
)
from saealib.acquisition import EHVIAcquisition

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
        initializer=LHSInitializer(6, problem.dim, seed),
        algorithm=GA(
            crossover=CrossoverSBX(prob=0.9, eta=15),
            mutation=MutationPolynomial(eta=20),
            parent_selection=SequentialSelection(),
            survivor_selection=TruncationSelection(),
        ),
        surrogate=SklearnGPRSurrogate(alpha=1e-6, optimizer=None, random_state=seed),
        acquisition=EHVIAcquisition(n_samples=32),
        strategy=IndividualBasedStrategy(0.5),
        termination=max_fe(12),
    )
    with optimizer.create_runtime(seed=seed) as runtime:
        return runtime.run()


if __name__ == "__main__":
    main()
