"""SAGA-RBF + novelty acquisition ensemble example.

Demonstrates exploration-exploitation balance by combining a regression
surrogate (RBF, exploitation) with a novelty acquisition (exploration) via
Composite and Composite.

The objective prediction quantity supplies the predicted objective values.
"""

import logging

import numpy as np
from opfunu.cec_based import cec2015

import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    max_fe,
)
from saealib.surrogate.manager import rank_weighted_combine

logging.basicConfig(level=logging.INFO)
logging.getLogger("saealib.surrogate._rbf").setLevel(logging.CRITICAL)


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
    initializer = sl.initializer.LHS(
        n_init_archive=5 * dim,
        n_init_population=4 * dim,
    )
    algorithm = sl.algorithm.GA(
        crossover=sl.crossover.BLXAlpha(prob=0.7, alpha=0.4),
        mutation=sl.mutation.Uniform(prob_var=0.3),
        parent_selection=sl.parent_selection.Sequential(),
        survivor_selection=sl.survivor_selection.Truncation(),
    )
    termination = sl.termination.Termination(max_fe(200 * dim))
    strategy = sl.strategy.IndividualBased(evaluation_ratio=rsm)

    surrogate_manager = sl.surrogate.manager.Composite(
        managers={
            "objective": sl.surrogate.manager.Global(
                sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
            ),
            "novelty": sl.surrogate.manager.Global(
                sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
            ),
        }
    )
    acquisition = sl.acquisition.Composite(
        acquisitions={
            "objective": sl.acquisition.MeanPrediction(),
            "novelty": sl.acquisition.Novelty(k=novelty_k),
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
