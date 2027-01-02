from saealib.crossover._crossover import (
    SBX,
    BLXAlpha,
    Categorical,
    Crossover,
    IntegerSBX,
    OnePoint,
    Post,
    TwoPoint,
    Uniform,
)
from saealib.crossover._de_crossover import Binomial, Exponential, NoCrossover
from saealib.crossover._deap_crossover import Deap
from saealib.crossover._order import Order
from saealib.crossover._pymoo_crossover import Pymoo

__all__ = [
    "SBX",
    "BLXAlpha",
    "Binomial",
    "Categorical",
    "Crossover",
    "Deap",
    "Exponential",
    "IntegerSBX",
    "NoCrossover",
    "OnePoint",
    "Order",
    "Post",
    "Pymoo",
    "TwoPoint",
    "Uniform",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
