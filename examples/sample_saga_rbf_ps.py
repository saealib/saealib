import logging

import numpy as np
from opfunu.cec_based import cec2015

from saealib import (
    GA,
    CrossoverBLXAlpha,
    GaussianKernel,
    KNNObjectiveSet,
    LHSInitializer,
    LocalSurrogateManager,
    MutationUniform,
    Optimizer,
    PreSelectionStrategy,
    Problem,
    RBFSurrogate,
    SequentialSelection,
    Termination,
    TruncationSelection,
    max_fe,
)

logging.basicConfig(level=logging.INFO)
logging.getLogger("saealib.surrogate.rbf").setLevel(logging.CRITICAL)


def main():
    """Run SAGA-RBF with PreSelectionStrategy."""
    dim = 10
    seed = 1
    knn = 50
    n_candidates = 4 * dim
    n_select = dim // 2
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
    initializer = LHSInitializer(
        n_init_archive=5 * dim,
        n_init_population=4 * dim,
    )
    algorithm = GA(
        crossover=CrossoverBLXAlpha(prob=0.7, alpha=0.4),
        mutation=MutationUniform(prob_var=0.3),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )
    termination = Termination(max_fe(200 * dim))
    surrogate = RBFSurrogate(kernel=GaussianKernel())
    # n_candidates=40: screen 40 candidates with surrogate each generation
    # n_select=5: evaluate only the top 5 with the true objective
    strategy = PreSelectionStrategy(n_candidates=n_candidates, n_select=n_select)

    optimizer = Optimizer(
        problem,
        initializer=initializer,
        algorithm=algorithm,
        termination=termination,
        surrogate=LocalSurrogateManager(
            surrogate, training_set=KNNObjectiveSet(n_neighbors=knn)
        ),
        strategy=strategy,
    )
    with optimizer.create_runtime(seed=seed) as runtime:
        runtime.run()


if __name__ == "__main__":
    main()
