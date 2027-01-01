import numpy as np

import saealib as sl
from saealib import (
    Optimizer,
    max_fe,
)
from saealib.surrogate import (
    PredictedQuantity,
    SurrogatePrediction,
)

try:
    from examples._support import reference_problem
except ModuleNotFoundError:
    from _support import reference_problem


class CorrelatedQuadraticSurrogate(sl.surrogate.Surrogate):
    """Small deterministic joint-posterior surrogate for this example."""

    provides_uncertainty = True

    def __init__(self, correlation: float = 0.7):
        if not 0.0 <= correlation < 1.0:
            raise ValueError("correlation must be in [0, 1)")
        self.correlation = float(correlation)

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        """Keep the example posterior independent of training data."""

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        """Return correlated objective uncertainty for the query batch."""
        x = np.atleast_2d(np.array(test_x, dtype=np.float64, copy=True))
        n = len(x)
        mean = np.sum(x * x, axis=1, keepdims=True)
        std = np.full((n, 1), 0.25, dtype=np.float64)
        covariance = np.full((n, n), self.correlation * 0.25**2)
        np.fill_diagonal(covariance, 0.25**2)
        return SurrogatePrediction(
            quantities={
                "objective": PredictedQuantity(
                    value=mean, std=std, covariance=covariance
                )
            },
            x=x,
        )


def main():
    """Run joint batch expected improvement."""
    problem = reference_problem()
    optimizer = Optimizer(
        problem,
        initializer=sl.initializer.LHS(2, 2, 29),
        algorithm=sl.algorithm.PSO(),
        surrogate=sl.surrogate.manager.Global(
            CorrelatedQuadraticSurrogate(correlation=0.75),
            sl.surrogate.training_set.ArchiveObjective(),
        ),
        acquisition=sl.acquisition.BatchExpectedImprovement(n_draws=512),
        strategy=sl.strategy.PreSelection(4, 2),
        termination=max_fe(6),
    )
    with optimizer.create_runtime(seed=29) as runtime:
        return runtime.run()


if __name__ == "__main__":
    main()
