"""Run the five surrogate and selection components through Optimizer and Runtime."""

import numpy as np

import saealib as sl


def _sphere_problem():
    return sl.Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _two_objective_problem():
    def evaluate(x):
        values = np.asarray(x, dtype=float)
        return np.array([float(np.sum(values**2)), float(np.sum((values - 1.0) ** 2))])

    return sl.Problem(
        evaluate,
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


def _surrogate_optimizer(surrogate):
    manager = sl.surrogate.manager.Single(
        surrogate,
        targets=["f"],
        rows=sl.surrogate.rows.AllRows(),
        fit_scope="shared",
    )
    return sl.Optimizer(
        _sphere_problem(),
        strategy=sl.strategy.IndividualBased(0.5, surrogate_manager=manager),
        initializer=sl.initializer.LHS(8, 8),
        termination=sl.max_fe(16),
    )


def build_kriging_optimizer():
    """Build a Kriging surrogate-assisted optimizer."""
    return _surrogate_optimizer(sl.surrogate.Kriging(length_scale=1.0, nugget=1e-10))


def build_quadratic_optimizer():
    """Build a quadratic response-surface-assisted optimizer."""
    return _surrogate_optimizer(sl.surrogate.Quadratic())


def build_rvea_optimizer():
    """Build a bi-objective GA optimizer with RVEA survivor selection."""
    reference_points = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    algorithm = sl.algorithm.GA(
        crossover=sl.crossover.SBX(prob=0.9, eta=10.0),
        mutation=sl.mutation.Polynomial(prob_var=0.5, eta=10.0),
        parent_selection=sl.parent_selection.Random(),
        survivor_selection=sl.survivor_selection.RVEA(
            reference_points=reference_points
        ),
        population_size=4,
    )
    return sl.Optimizer(
        _two_objective_problem(),
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(4, 4),
        termination=sl.max_fe(16),
    )


def _selection_optimizer(parent_selection):
    algorithm = sl.algorithm.GA(
        crossover=sl.crossover.SBX(prob=0.9, eta=10.0),
        mutation=sl.mutation.Polynomial(prob_var=0.5, eta=10.0),
        parent_selection=parent_selection,
        survivor_selection=sl.survivor_selection.Truncation(),
    )
    return sl.Optimizer(
        _sphere_problem(),
        strategy=sl.strategy.Direct(algorithm=algorithm),
        initializer=sl.initializer.LHS(6, 6),
        termination=sl.max_fe(12),
    )


def build_roulette_optimizer():
    """Build a GA optimizer with roulette parent selection."""
    return _selection_optimizer(sl.parent_selection.Roulette())


def build_random_optimizer():
    """Build a GA optimizer with uniform random parent selection."""
    return _selection_optimizer(sl.parent_selection.Random())


def main():
    """Run every surrogate and selection example and return their results."""
    cases = (
        ("kriging", build_kriging_optimizer, 1),
        ("quadratic", build_quadratic_optimizer, 2),
        ("rvea", build_rvea_optimizer, 3),
        ("roulette", build_roulette_optimizer, 4),
        ("random", build_random_optimizer, 5),
    )
    results = {}
    for name, builder, seed in cases:
        optimizer = builder()
        with optimizer.create_runtime(seed=seed) as runtime:
            runtime.run()
            results[name] = runtime.result()
    return results


if __name__ == "__main__":
    main()
