"""Small deterministic problems and optimizers for runtime checks."""

from __future__ import annotations

import numpy as np

from saealib import (
    Optimizer,
    Problem,
    max_fe,
    max_gen,
)
from saealib.algorithm import GA
from saealib.crossover import BLXAlpha
from saealib.evaluation_planner import EvaluateAll
from saealib.feedback import TrueOnly
from saealib.initializer import LHS
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation
from saealib.termination import Termination


def sphere_problem(func=None, *, hard_max_fe=None):
    return Problem(
        func=func or (lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2))),
        dim=2,
        hard_max_fe=hard_max_fe,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-4.0, -4.0],
        ub=[4.0, 4.0],
    )


def direct_optimizer(problem, *, crossover=None, mutation=None):
    selected_crossover = (
        BLXAlpha(prob=0.9, alpha=0.4) if crossover is None else crossover
    )
    selected_mutation = Uniform(prob_var=0.1) if mutation is None else mutation
    algorithm = GA(
        crossover=selected_crossover,
        mutation=selected_mutation,
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )
    strategy = Direct(
        algorithm=algorithm,
        evaluation_planner=EvaluateAll(),
        feedback=TrueOnly(),
    )
    return Optimizer(
        problem=problem,
        strategy=strategy,
        initializer=LHS(10, 5),
        termination=max_gen(3),
    )


def sphere_optimizer():
    problem = Problem(
        func=lambda x: float(np.sum(x**2)),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0] * 3,
        ub=[2.0] * 3,
    )
    return Optimizer(problem, termination=Termination(max_fe(60)))
