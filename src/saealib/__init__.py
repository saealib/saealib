"""saealib: Surrogate-Assisted Evolutionary Algorithms (SAEAs) Library."""

import logging
from importlib.metadata import version

from saealib._migration import _install_import_finder as _install_import_finder

__version__ = version("saealib")

# Root exports are curated independently from each subpackage's namespace.
# Components and their base classes live in their kind modules, not here;
# subpackage ``__all__`` entries remain valid public APIs at their own path.

from saealib.acquisition import AcquisitionResult
from saealib.api import maximize, minimize
from saealib.callback import (
    CallbackManager,
    ConfigurationChange,
    ConfigurationCommittedEvent,
    Event,
    GenerationEndEvent,
    GenerationStartEvent,
    InitialEvaluationEndEvent,
    InitialEvaluationStartEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
    RunEndEvent,
    RunStartEvent,
)
from saealib.checkpoint import CheckpointCallback
from saealib.component import runtime_parameters, standalone
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import (
    CheckpointError,
    ConfigurationError,
    EvaluationError,
    EvaluationFatalError,
    EvaluationProtocolError,
    EvaluationSubmissionError,
    RejectedChange,
    ReplacementRejectedError,
    SaealibError,
    ValidationError,
)
from saealib.execution.islands import Islands
from saealib.execution.optimizer import Optimizer
from saealib.execution.runtime import Runtime
from saealib.feedback import FeedbackResult
from saealib.indicators import hypervolume, hypervolume_contributions
from saealib.population import (
    Archive,
    Individual,
    ParetoArchive,
    Population,
    PopulationAttribute,
)
from saealib.problem import (
    EqualityConstraint,
    InequalityConstraint,
    Problem,
)
from saealib.registry import register
from saealib.result import Result
from saealib.termination import (
    Termination,
    TerminationCondition,
    f_target,
    max_fe,
    max_gen,
    max_steps,
    stalled,
)
from saealib.variables import (
    CategoricalVariable,
    ContinuousVariable,
    IntegerVariable,
    Variable,
)

_logger = logging.getLogger(__name__)
_logger.addHandler(logging.NullHandler())
_install_import_finder()
del _install_import_finder

__all__ = [
    "AcquisitionEndEvent",
    "AcquisitionResult",
    "AcquisitionStartEvent",
    "Archive",
    "CallbackManager",
    "CategoricalVariable",
    "CheckpointCallback",
    "CheckpointError",
    "ConfigurationChange",
    "ConfigurationCommittedEvent",
    "ConfigurationError",
    "ContinuousVariable",
    "Diagnostic",
    "EqualityConstraint",
    "EvaluationError",
    "EvaluationFatalError",
    "EvaluationProtocolError",
    "EvaluationSubmissionError",
    "Event",
    "FeedbackResult",
    "GenerationEndEvent",
    "GenerationStartEvent",
    "Individual",
    "InequalityConstraint",
    "InitialEvaluationEndEvent",
    "InitialEvaluationStartEvent",
    "IntegerVariable",
    "Islands",
    "NonDominatedSorter",
    "Optimizer",
    "ParetoArchive",
    "Population",
    "PopulationAttribute",
    "PostAskEvent",
    "PostCrossoverEvent",
    "PostEvaluationEvent",
    "PostEvaluationRequestEvent",
    "PostMutationEvent",
    "PostSurrogateFitEvent",
    "PredictedQuantity",
    "Problem",
    "PymooProblem",
    "RejectedChange",
    "ReplaceComponent",
    "ReplaceInPopulation",
    "ReplacementRejectedError",
    "Result",
    "RunEndEvent",
    "RunStartEvent",
    "Runtime",
    "SaealibError",
    "SetParameter",
    "Severity",
    "SurrogateAccuracy",
    "SurrogateEndEvent",
    "SurrogatePrediction",
    "SurrogateStartEvent",
    "Termination",
    "TerminationCondition",
    "TrainingData",
    "ValidationError",
    "Variable",
    "acquisition",
    "algorithm",
    "benchmarks",
    "callback",
    "comparator",
    "component",
    "controller",
    "core",
    "crossover",
    "crowding_distance",
    "crowding_distance_all_fronts",
    "dda_non_dominated_sort",
    "decomposition",
    "evaluation_planner",
    "evaluator",
    "execution",
    "experiment",
    "exponential_epsilon_schedule",
    "f_target",
    "feedback",
    "gd",
    "gd_plus",
    "gp_ucb_beta_schedule",
    "hypervolume",
    "hypervolume_contributions",
    "igd",
    "igd_plus",
    "indicators",
    "initializer",
    "linear_epsilon_schedule",
    "load_preset",
    "logging_generation",
    "logging_generation_hv",
    "max_fe",
    "max_gen",
    "max_steps",
    "maximize",
    "minimize",
    "mutation",
    "non_dominated_sort",
    "parent_selection",
    "population",
    "problem",
    "product_combine",
    "rank_weighted_combine",
    "register",
    "registry",
    "repair",
    "repair_clipping",
    "runtime_parameters",
    "save_preset",
    "space",
    "spacing",
    "spea2_fitness",
    "spread",
    "stalled",
    "standalone",
    "strategy",
    "surrogate",
    "survivor_selection",
    "transform",
    "transition",
    "uniform_weight_vectors",
    "variables",
    "viz",
]

# ---------------------------------------------------------------------------
# Lazy root surface — imported on first access and shown in dir()
# ---------------------------------------------------------------------------

_LAZY_EXPORTS: dict[str, str] = {
    "AcquisitionEndEvent": "saealib.callback",
    "AcquisitionStartEvent": "saealib.callback",
    "NonDominatedSorter": "saealib.comparator",
    "PostAskEvent": "saealib.callback",
    "PostCrossoverEvent": "saealib.callback",
    "PostMutationEvent": "saealib.callback",
    "PostSurrogateFitEvent": "saealib.callback",
    "PredictedQuantity": "saealib.surrogate",
    "PymooProblem": "saealib.problem",
    "ReplaceComponent": "saealib.execution.commit",
    "ReplaceInPopulation": "saealib.execution.commit",
    "SetParameter": "saealib.execution.commit",
    "SurrogateAccuracy": "saealib.surrogate.accuracy_evaluator",
    "SurrogateEndEvent": "saealib.callback",
    "SurrogatePrediction": "saealib.surrogate",
    "SurrogateStartEvent": "saealib.callback",
    "TrainingData": "saealib.surrogate.training_set",
    "crowding_distance": "saealib.comparator",
    "crowding_distance_all_fronts": "saealib.comparator",
    "dda_non_dominated_sort": "saealib.comparator",
    "exponential_epsilon_schedule": "saealib.problem",
    "gd": "saealib.indicators",
    "gd_plus": "saealib.indicators",
    "gp_ucb_beta_schedule": "saealib.acquisition",
    "igd": "saealib.indicators",
    "igd_plus": "saealib.indicators",
    "linear_epsilon_schedule": "saealib.problem",
    "load_preset": "saealib._defaults._presets",
    "logging_generation": "saealib.callback",
    "logging_generation_hv": "saealib.callback",
    "non_dominated_sort": "saealib.comparator",
    "product_combine": "saealib.surrogate.manager",
    "rank_weighted_combine": "saealib.surrogate.manager",
    "repair_clipping": "saealib.repair",
    "save_preset": "saealib._defaults._presets",
    "spacing": "saealib.indicators",
    "spea2_fitness": "saealib.comparator",
    "spread": "saealib.indicators",
    "uniform_weight_vectors": "saealib.indicators",
}

_SUBPACKAGES = frozenset(
    {
        "acquisition",
        "algorithm",
        "benchmarks",
        "callback",
        "comparator",
        "component",
        "core",
        "controller",
        "crossover",
        "decomposition",
        "evaluation_planner",
        "evaluator",
        "execution",
        "experiment",
        "feedback",
        "indicators",
        "initializer",
        "mutation",
        "parent_selection",
        "population",
        "problem",
        "registry",
        "repair",
        "space",
        "strategy",
        "surrogate",
        "survivor_selection",
        "transform",
        "transition",
        "variables",
        "viz",
    }
)


def __getattr__(name: str) -> object:
    if name in _SUBPACKAGES:
        import importlib

        module = importlib.import_module(f"saealib.{name}")
        globals()[name] = module
        return module
    if name in _LAZY_EXPORTS:
        import importlib

        mod = importlib.import_module(_LAZY_EXPORTS[name])
        obj = getattr(mod, name)
        globals()[name] = obj  # cache to avoid repeated lookup
        return obj
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)


def __dir__() -> list[str]:
    return sorted(__all__)
