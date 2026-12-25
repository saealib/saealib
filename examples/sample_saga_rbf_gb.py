import logging

import numpy as np
from opfunu.cec_based import cec2015

from saealib import (
    GA,
    CrossoverBLXAlpha,
    GaussianKernel,
    GenerationBasedStrategy,
    KNNObjectiveSet,
    LHSInitializer,
    LocalSurrogateManager,
    MutationUniform,
    Optimizer,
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
    """Run SAGA-RBF with GenerationBasedStrategy."""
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
    # gen_ctrl=5: 5 surrogate generations followed by 1 real-evaluation generation
    strategy = GenerationBasedStrategy(gen_ctrl=gen_ctrl)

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
