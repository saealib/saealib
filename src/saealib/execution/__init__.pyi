"""Type stubs for the public execution facade."""

from saealib.execution.commit import ReplaceComponent as ReplaceComponent
from saealib.execution.commit import ReplaceInPopulation as ReplaceInPopulation
from saealib.execution.commit import SetParameter as SetParameter
from saealib.execution.commit import position_problems as position_problems
from saealib.execution.commit import refuses_injected_rows as refuses_injected_rows
from saealib.execution.commit import same_evaluated_problem as same_evaluated_problem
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
    "position_problems",
    "refuses_injected_rows",
    "same_evaluated_problem",
]
