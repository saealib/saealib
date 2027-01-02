from saealib.mutation._deap_mutation import Deap
from saealib.mutation._mutation import (
    Categorical,
    Gaussian,
    IntegerUniform,
    Mutation,
    Polynomial,
    Post,
    Uniform,
)
from saealib.mutation._pymoo_mutation import Pymoo
from saealib.mutation._representation import Sequence, Swap

__all__ = [
    "Categorical",
    "Deap",
    "Gaussian",
    "IntegerUniform",
    "Mutation",
    "Polynomial",
    "Post",
    "Pymoo",
    "Sequence",
    "Swap",
    "Uniform",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
