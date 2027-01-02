"""Run all seven evolution-strategy configurations on a small quadratic problem."""

import numpy as np

import saealib as sl


def main():
    """Run the ES and CMA-ES variants with a small evaluation budget."""
    problem = sl.Problem(
        lambda x: float(np.sum((np.asarray(x) - 0.4) ** 2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0] * 3,
        ub=[2.0] * 3,
    )

    def run_variant(label, algorithm, max_fe=120):
        optimizer = sl.Optimizer(
            problem,
            strategy=sl.strategy.Direct(algorithm=algorithm),
            initializer=sl.initializer.LHS(10, 6),
            termination=sl.max_fe(max_fe),
        )
        with optimizer.create_runtime(seed=11) as runtime:
            runtime.run()
            result = runtime.result()
            placed = runtime.optimizer.strategy.algorithm
        extra = ""
        if isinstance(placed, sl.algorithm.CMAES):
            extra = (
                f" lam={placed.lam} mu={placed.mu}"
                f" covariance={type(placed.covariance).__name__}"
            )
        print(
            f"{label:20s} fe={result.fe:3d} f={float(np.ravel(result.f)[0]):.6f}{extra}"
        )

    run_variant(
        "(1+1) one-fifth",
        sl.algorithm.ES(
            1,
            1,
            survivor_selection=sl.survivor_selection.Truncation(),
            step_size=sl.algorithm.es.OneFifthStepSize(),
        ),
        80,
    )
    run_variant(
        "(3,9) comma",
        sl.algorithm.ES(
            3,
            9,
            survivor_selection=sl.survivor_selection.OffspringTruncation(),
            recombination=sl.algorithm.es.IntermediateRecombination(),
            step_size=sl.algorithm.es.SelfAdaptationStepSize(),
        ),
    )
    run_variant(
        "(3+9) plus",
        sl.algorithm.ES(
            3,
            9,
            survivor_selection=sl.survivor_selection.Truncation(),
            recombination=sl.algorithm.es.DominantRecombination(),
            step_size=sl.algorithm.es.SelfAdaptationStepSize(),
        ),
    )
    run_variant(
        "(4/2,10)",
        sl.algorithm.ES(
            4,
            10,
            rho=2,
            recombination=sl.algorithm.es.IntermediateRecombination(),
        ),
    )
    run_variant(
        "(4/4,10) CSA",
        sl.algorithm.ES(
            4,
            10,
            rho=4,
            recombination=sl.algorithm.es.WeightedRecombination(),
            step_size=sl.algorithm.es.CSAStepSize(),
        ),
    )
    run_variant(
        "sep-CMA-ES",
        sl.algorithm.CMAES(
            lam=10,
            covariance=sl.algorithm.es.DiagonalCovariance(),
        ),
    )
    run_variant(
        "CMA-ES",
        sl.algorithm.CMAES(
            covariance=sl.algorithm.es.FullCovariance(),
        ),
    )


if __name__ == "__main__":
    main()
