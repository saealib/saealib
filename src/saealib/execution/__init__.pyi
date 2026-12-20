"""Type stubs for the public execution facade."""

from saealib.exceptions import EvaluationError as EvaluationError
from saealib.execution.commit import ReplaceComponent as ReplaceComponent
from saealib.execution.commit import ReplaceInPopulation as ReplaceInPopulation
from saealib.execution.commit import SetParameter as SetParameter
from saealib.execution.commit import position_problems as position_problems
from saealib.execution.commit import refuses_injected_rows as refuses_injected_rows
from saealib.execution.commit import same_evaluated_problem as same_evaluated_problem
from saealib.execution.evaluator import AsyncEvaluator as AsyncEvaluator
from saealib.execution.evaluator import EvaluationAdapter as EvaluationAdapter
from saealib.execution.evaluator import EvaluationErrorInfo as EvaluationErrorInfo
from saealib.execution.evaluator import EvaluationHandle as EvaluationHandle
from saealib.execution.evaluator import EvaluationLimits as EvaluationLimits
from saealib.execution.evaluator import EvaluationQuery as EvaluationQuery
from saealib.execution.evaluator import EvaluationRequest as EvaluationRequest
from saealib.execution.evaluator import EvaluationResult as EvaluationResult
from saealib.execution.evaluator import EvaluationStatus as EvaluationStatus
from saealib.execution.evaluator import EvaluationUpdate as EvaluationUpdate
from saealib.execution.evaluator import Evaluator as Evaluator
from saealib.execution.evaluator import JoblibEvaluator as JoblibEvaluator
from saealib.execution.evaluator import PendingEvaluation as PendingEvaluation
from saealib.execution.evaluator import SerialEvaluator as SerialEvaluator
from saealib.execution.evaluator import ThreadPoolEvaluator as ThreadPoolEvaluator
from saealib.execution.history import History as History
from saealib.execution.initializer import GenomeInitializer as GenomeInitializer
from saealib.execution.initializer import Initializer as Initializer
from saealib.execution.initializer import LHSInitializer as LHSInitializer
from saealib.execution.initializer import RandomInitializer as RandomInitializer
from saealib.execution.initializer import SobolInitializer as SobolInitializer
from saealib.execution.islands import Islands as Islands
from saealib.execution.runtime_public import Runtime as Runtime
from saealib.execution.scheduler import (
    AsyncEvaluationScheduler as AsyncEvaluationScheduler,
)

__all__: list[str] = [
    "AsyncEvaluationScheduler",
    "AsyncEvaluator",
    "EvaluationAdapter",
    "EvaluationError",
    "EvaluationErrorInfo",
    "EvaluationHandle",
    "EvaluationLimits",
    "EvaluationQuery",
    "EvaluationRequest",
    "EvaluationResult",
    "EvaluationStatus",
    "EvaluationUpdate",
    "Evaluator",
    "GenomeInitializer",
    "History",
    "Initializer",
    "Islands",
    "JoblibEvaluator",
    "LHSInitializer",
    "PendingEvaluation",
    "RandomInitializer",
    "ReplaceComponent",
    "ReplaceInPopulation",
    "Runtime",
    "SerialEvaluator",
    "SetParameter",
    "SobolInitializer",
    "ThreadPoolEvaluator",
    "position_problems",
    "refuses_injected_rows",
    "same_evaluated_problem",
]
