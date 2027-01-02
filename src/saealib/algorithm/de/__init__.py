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
    CurrentToRandomBase,
    RandomBase,
    RandomToBestBase,
)
from saealib.algorithm.de._control import (
    CoDEControl,
    Control,
    JADEControl,
    JDEControl,
    SaDEControl,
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
    "CoDEControl",
    "Control",
    "CurrentToBestBase",
    "CurrentToPBestBase",
    "CurrentToRandomBase",
    "DominanceReplacement",
    "JADEControl",
    "JDEControl",
    "MidpointToParentMutantRepair",
    "MutantRepair",
    "OneToOneReplacement",
    "RandomBase",
    "RandomToBestBase",
    "Replacement",
    "SHADEControl",
    "SaDEAllocation",
    "SaDEControl",
    "Variant",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
