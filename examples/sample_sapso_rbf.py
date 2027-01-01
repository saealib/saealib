"""
Single-objective optimization example using SA-PSO-RBF on a Sphere function.

This example demonstrates:
- Single-objective Problem setup with PSO
- IndividualBased with RBF surrogate (surrogate-assisted PSO)
- Post-processing: retrieve the best solution from the archive
"""

import logging

import numpy as np

import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    max_fe,
)

logging.basicConfig(level=logging.INFO)
logging.getLogger("saealib.surrogate._rbf").setLevel(logging.CRITICAL)


def sphere(x: np.ndarray) -> np.ndarray:
    """Sphere benchmark function. Minimum: f(0,...,0) = 0."""
    return np.array([np.sum(x**2)])


def main():
    """Run SA-PSO-RBF optimization on Sphere."""
    # parameters
    dim = 10
    seed = 1
    knn = 50
    rsm = 0.1
    lb = [-5.0] * dim
    ub = [5.0] * dim

    problem = Problem(
        func=sphere,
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
    algorithm = sl.algorithm.PSO(w=0.7, c1=1.5, c2=1.5)
    termination = sl.termination.Termination(max_fe(200 * dim))
    surrogate = sl.surrogate.RBF(kernel=sl.surrogate.rbf_kernel.Gaussian())
    strategy = sl.strategy.IndividualBased(evaluation_ratio=rsm)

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
        result = runtime.result()

    archive_f = result.archive.get_array("f")  # (n_archive, 1)
    archive_x = result.archive.get_array("x")  # (n_archive, dim)
    best_idx = int(np.argmin(archive_f[:, 0]))

    print(f"\n=== Results (FE={result.fe}) ===")
    print(f"Archive size : {len(archive_f)}")
    print(f"Best f       : {archive_f[best_idx, 0]:.6f}")
    print(f"Best x       : {archive_x[best_idx]}")


if __name__ == "__main__":
    main()
