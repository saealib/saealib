from saealib.execution.commit import (
    ReplaceComponent,
    ReplaceInPopulation,
    SetParameter,
)
from saealib.execution.history import History
from saealib.execution.islands import Islands
from saealib.execution.runtime import Runtime

__all__ = [
    "History",
    "Islands",
    "ReplaceComponent",
    "ReplaceInPopulation",
    "Runtime",
    "SetParameter",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
