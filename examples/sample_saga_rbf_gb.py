import logging

import numpy as np
from opfunu.cec_based import cec2015

import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    max_fe,
)

logging.basicConfig(level=logging.INFO)
logging.getLogger("saealib.surrogate._rbf").setLevel(logging.CRITICAL)


def main():
    """Run SAGA-RBF with GenerationBased."""
    dim = 10
    seed = 1
    knn = 50
    gen_ctrl = 5
    ub = [100] * dim
    lb = [-100] * dim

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
    surrogate = sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
    # gen_ctrl=5: 5 surrogate generations followed by 1 real-evaluation generation
    strategy = sl.strategy.GenerationBased(gen_ctrl=gen_ctrl)

    optimizer = Optimizer(
        problem,
        initializer=initializer,
        algorithm=algorithm,
        termination=termination,
        surrogate=sl.surrogate.manager.Local(
            surrogate,
            training_set=sl.surrogate.training_set.KNNObjective(n_neighbors=knn),
        ),
        strategy=strategy,
    )
    with optimizer.create_runtime(seed=seed) as runtime:
        runtime.run()


if __name__ == "__main__":
    main()
