"""Type stubs for the public execution facade."""

from saealib.execution.commit import ReplaceComponent as ReplaceComponent
from saealib.execution.commit import ReplaceInPopulation as ReplaceInPopulation
from saealib.execution.commit import SetParameter as SetParameter
from saealib.execution.history import History as History
from saealib.execution.islands import Islands as Islands
from saealib.execution.runtime import Runtime as Runtime

__all__: list[str] = [
    "History",
    "Islands",
    "ReplaceComponent",
    "ReplaceInPopulation",
    "Runtime",
    "SetParameter",
]
