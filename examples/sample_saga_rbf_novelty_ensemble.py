"""SAGA-RBF + novelty acquisition ensemble example.

Demonstrates exploration-exploitation balance by combining a regression
surrogate (RBF, exploitation) with a novelty acquisition (exploration) via
CompositeSurrogateManager and CompositeAcquisition.

The objective channel supplies the predicted objective values.
"""

import logging

import numpy as np
from opfunu.cec_based import cec2015

from saealib import (
    GA,
    CompositeSurrogateManager,
    CrossoverBLXAlpha,
    GaussianKernel,
    IndividualBasedStrategy,
    LHSInitializer,
    MutationUniform,
    NoveltyAcquisition,
    Optimizer,
    Problem,
    RBFSurrogate,
    SequentialSelection,
    Termination,
    TruncationSelection,
    max_fe,
)
from saealib.acquisition import CompositeAcquisition, MeanPrediction
from saealib.surrogate.manager import GlobalSurrogateManager, rank_weighted_combine

logging.basicConfig(level=logging.INFO)
logging.getLogger("saealib.surrogate.rbf").setLevel(logging.CRITICAL)


def main():
    """Run SAGA-RBF + novelty ensemble optimization example."""
    # parameters
    dim = 10
    seed = 1
    rsm = 0.1
    novelty_k = 3
    novelty_weight = 0.3
    ub = [100] * dim
    lb = [-100] * dim

    # benchmark function
    f1 = cec2015.F12015(ndim=10)

    problem = Problem(
        func=f1.evaluate,
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=lb,
        ub=ub,
    )
    initializer = LHSInitializer(
        n_init_archive=5 * dim,
        n_init_population=4 * dim,
    )
    algorithm = GA(
        crossover=CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        mutation=MutationUniform(prob=0.3),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )
    termination = Termination(max_fe(200 * dim))
    strategy = IndividualBasedStrategy(evaluation_ratio=rsm)

    surrogate_manager = CompositeSurrogateManager(
        managers={
            "objective": GlobalSurrogateManager(RBFSurrogate(kernel=GaussianKernel())),
            "novelty": GlobalSurrogateManager(RBFSurrogate(kernel=GaussianKernel())),
        }
    )
    acquisition = CompositeAcquisition(
        acquisitions={
            "objective": MeanPrediction(weights=np.array([-1.0])),
            "novelty": NoveltyAcquisition(k=novelty_k),
        },
        combine_fn=rank_weighted_combine(
            np.array([1.0 - novelty_weight, novelty_weight])
        ),
    )

    optimizer = Optimizer(
        problem,
        initializer=initializer,
        algorithm=algorithm,
        termination=termination,
        surrogate=surrogate_manager,
        acquisition=acquisition,
        strategy=strategy,
    )
    with optimizer.create_runtime(seed=seed) as runtime:
        runtime.run()


if __name__ == "__main__":
    main()
