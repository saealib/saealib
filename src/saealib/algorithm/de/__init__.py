"""Differential-evolution base vectors, replacement, repair, and control."""

from saealib.algorithm.de._base import (
    Base,
    BestBase,
    CurrentToBestBase,
    CurrentToPBestBase,
    RandomBase,
)
from saealib.algorithm.de._control import Control
from saealib.algorithm.de._mutant_repair import (
    MidpointToParentMutantRepair,
    MutantRepair,
)
from saealib.algorithm.de._replacement import (
    DominanceReplacement,
    OneToOneReplacement,
    Replacement,
)

__all__ = [
    "Base",
    "BestBase",
    "Control",
    "CurrentToBestBase",
    "CurrentToPBestBase",
    "DominanceReplacement",
    "MidpointToParentMutantRepair",
    "MutantRepair",
    "OneToOneReplacement",
    "RandomBase",
    "Replacement",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
