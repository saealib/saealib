from saealib.problem._problem import Problem
from saealib.problem.constraint import (
    EqualityConstraint,
    InequalityConstraint,
    ViolationAggregator,
    exponential_epsilon_schedule,
    linear_epsilon_schedule,
)
from saealib.problem.pymoo_problem import PymooProblem

__all__ = [
    "EqualityConstraint",
    "InequalityConstraint",
    "Problem",
    "PymooProblem",
    "ViolationAggregator",
    "exponential_epsilon_schedule",
    "linear_epsilon_schedule",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
