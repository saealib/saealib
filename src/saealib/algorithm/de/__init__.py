"""Differential-evolution base vectors, replacement, repair, control, and allocation."""

from saealib.algorithm.de._allocation import (
    Allocation,
    CoDEAllocation,
    SaDEAllocation,
)
from saealib.algorithm.de._base import (
    Base,
    BestBase,
    CurrentToBestBase,
    CurrentToPBestBase,
    RandomBase,
)
from saealib.algorithm.de._control import (
    Control,
    JADEControl,
    JDEControl,
    SHADEControl,
)
from saealib.algorithm.de._mutant_repair import (
    MidpointToParentMutantRepair,
    MutantRepair,
)
from saealib.algorithm.de._replacement import (
    DominanceReplacement,
    OneToOneReplacement,
    Replacement,
)
from saealib.algorithm.de._variant import Variant

__all__ = [
    "Allocation",
    "Base",
    "BestBase",
    "CoDEAllocation",
    "Control",
    "CurrentToBestBase",
    "CurrentToPBestBase",
    "DominanceReplacement",
    "JADEControl",
    "JDEControl",
    "MidpointToParentMutantRepair",
    "MutantRepair",
    "OneToOneReplacement",
    "RandomBase",
    "Replacement",
    "SHADEControl",
    "SaDEAllocation",
    "Variant",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
