"""InitialEvaluationEvent callbacks example.

Demonstrates how to hook into the initial archive evaluation phase via
``InitialEvaluationStartEvent`` and ``InitialEvaluationEndEvent``.

Two callbacks are registered on the runtime:
- Start: logs the number and range of sampled candidates.
- End:   logs initial archive statistics and counts the outliers whose
         objective value exceeds mean + 2 * std. The archive an event
         carries is read-only, so the callback observes it.

A ``JoblibEvaluator`` is used so the initial batch evaluation runs in
parallel across all available cores.
"""

import logging

import numpy as np
from opfunu.cec_based import cec2015
from saealib.execution.evaluator import JoblibEvaluator

from saealib import (
    GA,
    CrossoverBLXAlpha,
    GaussianKernel,
    IndividualBasedStrategy,
    JoblibEvaluator,
    KNNObjectiveSet,
    LHSInitializer,
    LocalSurrogateManager,
    MutationUniform,
    Optimizer,
    Problem,
    RBFSurrogate,
    SequentialSelection,
    TruncationSelection,
    max_fe,
)
from saealib.callback import InitialEvaluationEndEvent, InitialEvaluationStartEvent

logging.basicConfig(level=logging.INFO)
logging.getLogger("saealib.surrogate.rbf").setLevel(logging.CRITICAL)

logger = logging.getLogger(__name__)


def on_initial_evaluation_start(event: InitialEvaluationStartEvent) -> None:
    """Log the number and range of sampled candidates."""
    x = event.candidates_x
    logger.info(
        "Initial evaluation: %d candidates, x in [%.3f, %.3f]",
        len(x),
        x.min(),
        x.max(),
    )


def on_initial_evaluation_end(event: InitialEvaluationEndEvent) -> None:
    """Log archive statistics and count outliers beyond mean + 2*std.

    The archive an event carries is read-only; read a column with
    ``get_array()``.
    """
    f_vals = event.archive.get_array("f")[:, 0]

    logger.info(
        "Initial archive: best=%.4f  worst=%.4f  mean=%.4f",
        f_vals.min(),
        f_vals.max(),
        f_vals.mean(),
    )

    threshold = f_vals.mean() + 2.0 * f_vals.std()
    logger.info(
        "Outliers beyond mean + 2*std: %d of %d",
        int(np.sum(f_vals > threshold)),
        len(f_vals),
    )


def main():
    """Run SAGA-RBF optimization with initial evaluation callbacks."""
    dim = 10
    seed = 1
    knn = 50
    rsm = 0.1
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

    optimizer = Optimizer(
        problem,
        initializer=LHSInitializer(n_init_archive=5 * dim, n_init_population=4 * dim),
        algorithm=GA(
            crossover=CrossoverBLXAlpha(prob=0.7, alpha=0.4),
            mutation=MutationUniform(prob=0.3),
            parent_selection=SequentialSelection(),
            survivor_selection=TruncationSelection(),
        ),
        termination=max_fe(200 * dim),
        surrogate=LocalSurrogateManager(
            RBFSurrogate(kernel=GaussianKernel()),
            training_set=KNNObjectiveSet(n_neighbors=knn),
        ),
        strategy=IndividualBasedStrategy(evaluation_ratio=rsm),
    )

    with optimizer.create_runtime(seed=seed, evaluator=JoblibEvaluator()) as runtime:
        runtime.callbacks.register(
            InitialEvaluationStartEvent, on_initial_evaluation_start
        )
        runtime.callbacks.register(InitialEvaluationEndEvent, on_initial_evaluation_end)
        runtime.run()


if __name__ == "__main__":
    main()
