"""Multi-objective MOEA/D example on ZDT1.

Runs the original MOEA/D recipe with genetic variation and prints the FE
count, front size, and objective range.
"""

import numpy as np

import saealib as sl


def build_optimizer() -> sl.Optimizer:
    """Build a short original MOEA/D run on ZDT1."""
    problem = sl.benchmarks.zdt1(n_var=4)
    n_weights = 10
    weights = np.column_stack(
        [np.linspace(0.0, 1.0, n_weights), np.linspace(1.0, 0.0, n_weights)]
    )
    variation = sl.algorithm.moead.GeneticVariation(
        sl.crossover.SBX(prob=0.9, eta=15.0),
        sl.mutation.Polynomial(eta=20.0, prob_var=0.3),
    )
    algorithm = sl.algorithm.MOEAD(
        weights,
        variation,
        decomposition=sl.decomposition.Tchebycheff(),
        n_neighbors=min(20, n_weights),
        neighbor_mating_prob=1.0,
        max_replaced=None,
    )
    return sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(
            n_init_archive=n_weights, n_init_population=n_weights
        ),
        termination=sl.max_fe(200),
    )


def main() -> None:
    """Run the example and print its result."""
    optimizer = build_optimizer()
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    _, front_f = result.front()
    if front_f is None or len(front_f) == 0:
        raise RuntimeError("the run produced no front values")
    print(f"FE: {result.fe}")
    print(f"Front size: {len(front_f)}")
    print(
        "First objective range: "
        f"{float(front_f[:, 0].min()):.6f} .. {float(front_f[:, 0].max()):.6f}"
    )


if __name__ == "__main__":
    main()
