from saealib.problem._problem import Problem
from saealib.problem._pymoo_problem import PymooProblem
from saealib.problem.constraint import (
    EqualityConstraint,
    InequalityConstraint,
    ViolationAggregator,
    exponential_epsilon_schedule,
    linear_epsilon_schedule,
)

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
