# ruff: noqa: I001
from saealib.population.genome import (
    DenseVectorBatch,
    GenomeBatch,
    ObjectBatch,
    PermutationBatch,
    VariableLengthBatch,
)
from saealib.population._population import (
    ColumnStore,
    PopulationAttribute,
    Individual,
    Population,
    bind_property,
    bind_property_array,
)
from saealib.population._archive import (
    Archive,
    ParetoArchive,
)

__all__ = [
    "Archive",
    "DenseVectorBatch",
    "GenomeBatch",
    "Individual",
    "ObjectBatch",
    "ParetoArchive",
    "PermutationBatch",
    "Population",
    "PopulationAttribute",
    "VariableLengthBatch",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
