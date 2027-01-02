"""Single-objective differential evolution example on the sphere function.

Runs standard DE/rand/1/bin with a short evaluation budget and prints the
evaluation count, best objective value, and best design vector.
"""

import saealib as sl


def build_optimizer() -> sl.Optimizer:
    """Build a short standard differential-evolution run."""
    problem = sl.benchmarks.sphere(n_var=4)
    algorithm = sl.algorithm.DE(
        sl.algorithm.de.RandomBase(),
        n_differences=1,
        crossover=sl.crossover.Binomial(rate=0.9),
        F=0.5,
    )
    return sl.Optimizer(
        problem,
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(8, 8),
        termination=sl.max_fe(48),
    )


def main() -> None:
    """Run the example and print its result."""
    optimizer = build_optimizer()
    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    f = result.f
    x = result.x
    if f is None or x is None:
        raise RuntimeError("the run produced no evaluated values")
    print(f"FE: {result.fe}")
    print(f"Best f: {float(f[0]):.6f}")
    print(f"Best x: {x}")


if __name__ == "__main__":
    main()
