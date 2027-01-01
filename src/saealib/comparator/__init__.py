"""Comparators and supporting ranking pieces."""

import saealib.comparator.constraint_rule as constraint_rule
import saealib.comparator.dominator as dominator
from saealib.comparator._comparator import (
    NSGA2,
    NSGA3,
    RNSGA2,
    SPEA2,
    Comparator,
    Decomposition,
    EpsilonDominance,
    Hypervolume,
    Pareto,
    SingleObjective,
    WeightedSum,
    default_comparator,
)
from saealib.comparator._nds import (
    NonDominatedSorter,
    crowding_distance,
    crowding_distance_all_fronts,
    dda_non_dominated_sort,
    non_dominated_sort,
    spea2_fitness,
)

__all__ = [
    "NSGA2",
    "NSGA3",
    "RNSGA2",
    "SPEA2",
    "Comparator",
    "Decomposition",
    "EpsilonDominance",
    "Hypervolume",
    "NonDominatedSorter",
    "Pareto",
    "SingleObjective",
    "WeightedSum",
    "crowding_distance",
    "crowding_distance_all_fronts",
    "dda_non_dominated_sort",
    "default_comparator",
    "non_dominated_sort",
    "spea2_fitness",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
