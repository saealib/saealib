"""saealib: Surrogate-Assisted Evolutionary Algorithms (SAEAs) Library."""

import logging
from importlib.metadata import version

__version__ = version("saealib")

# Root exports are curated independently from each subpackage's namespace.
# Names in ``_LAZY_EXPORTS`` are root conveniences, not an automatic mirror;
# subpackage ``__all__`` entries remain valid public APIs at their own path.

from saealib.acquisition import (
    AcquisitionFunction,
    AcquisitionResult,
    BatchExpectedImprovement,
    ExpectedImprovement,
    PointwiseAcquisition,
)
from saealib.algorithm import (
    GA,
    PSO,
    Algorithm,
    DuplicateElimination,
    GenomeGA,
)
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
from saealib.comparator import Comparator
from saealib.comparator.constraint_rule import (
    ConstraintRule,
    FeasibilityFirst,
    Penalty,
    StochasticRanking,
)
from saealib.component import runtime_parameters, standalone
from saealib.component.boundary import RoleCallEvent
from saealib.crossover import Crossover
from saealib.diagnostics import Diagnostic, Severity
from saealib.evaluation_planner import (
    EvaluateAll,
    EvaluationPlan,
    EvaluationPlanner,
    FidelityPromotion,
    ReplicateSummary,
    aggregate_replicates,
)
from saealib.evaluator import Evaluator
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
from saealib.execution.driving import Optimizer
from saealib.execution.islands import Islands
from saealib.execution.runtime import Runtime
from saealib.feedback import (
    ComparatorWorstFallback,
    FeedbackBuilder,
    FeedbackResult,
    NoFeedback,
)
from saealib.indicators import hypervolume, hypervolume_contributions
from saealib.initializer import Initializer
from saealib.mutation import Mutation
from saealib.parent_selection import ParentSelection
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
    ProblemView,
    ViolationAggregator,
)
from saealib.registry import register
from saealib.repair import (
    BoundReflect,
    BoundReinit,
    Repair,
)
from saealib.result import Result
from saealib.strategy import OptimizationStrategy
from saealib.surrogate import (
    PostFitSurrogate,
    Surrogate,
)
from saealib.surrogate.manager import SurrogateManager
from saealib.survivor_selection import SurvivorSelection
from saealib.termination import (
    Termination,
    TerminationCondition,
    f_target,
    max_fe,
    max_gen,
    max_steps,
    stalled,
)
from saealib.transform import (
    BoundsScaling,
    RangeScaling,
    StandardScaling,
)
from saealib.variables import (
    CategoricalVariable,
    ContinuousVariable,
    IntegerVariable,
    Variable,
)

_logger = logging.getLogger(__name__)
_logger.addHandler(logging.NullHandler())

__all__ = [
    "GA",
    "PSO",
    "RMSE",
    "AccuracyBasedSurrogateSwitcher",
    "AccuracyEvaluator",
    "AcquisitionEndEvent",
    "AcquisitionFunction",
    "AcquisitionResult",
    "AcquisitionStartEvent",
    "Algorithm",
    "Archive",
    "ArchiveMixin",
    "BatchExpectedImprovement",
    "BoundReflect",
    "BoundReinit",
    "BoundsScaling",
    "CORSDistance",
    "CallbackManager",
    "CategoricalVariable",
    "CheckpointCallback",
    "CheckpointError",
    "Comparator",
    "ComparatorWorstFallback",
    "ComparisonSurrogate",
    "ConfigurationChange",
    "ConfigurationCommittedEvent",
    "ConfigurationError",
    "ConstraintRule",
    "ContinuousVariable",
    "Controller",
    "Crossover",
    "Decomposition",
    "DecompositionComparator",
    "Diagnostic",
    "Dominator",
    "DuplicateElimination",
    "EpsilonSchedule",
    "EqualityConstraint",
    "EvaluateAll",
    "EvaluationError",
    "EvaluationFatalError",
    "EvaluationPlan",
    "EvaluationPlanner",
    "EvaluationProtocolError",
    "EvaluationSubmissionError",
    "Evaluator",
    "Event",
    "ExpectedImprovement",
    "FeasibilityFirst",
    "FeedbackBuilder",
    "FeedbackResult",
    "FidelityPromotion",
    "FixedSchedule",
    "GenerationEndEvent",
    "GenerationStartEvent",
    "GenomeGA",
    "Individual",
    "InequalityConstraint",
    "InitialEvaluationEndEvent",
    "InitialEvaluationStartEvent",
    "Initializer",
    "IntegerVariable",
    "Islands",
    "LowerConfidenceBound",
    "MaxUncertainty",
    "MeanPrediction",
    "Mutation",
    "NoFeedback",
    "NonDominatedSorter",
    "OptimizationState",
    "OptimizationStrategy",
    "Optimizer",
    "ParameterSchedule",
    "ParentSelection",
    "ParetoArchive",
    "ParetoComparator",
    "ParetoMixin",
    "Penalty",
    "PerCandidate",
    "PointwiseAcquisition",
    "Population",
    "PopulationAttribute",
    "PostAskEvent",
    "PostCrossoverEvent",
    "PostEvaluationEvent",
    "PostEvaluationRequestEvent",
    "PostFitSurrogate",
    "PostMutationEvent",
    "PostSurrogateFitEvent",
    "PredictionChannel",
    "ProbabilityOfFeasibility",
    "Problem",
    "ProblemView",
    "ProductOfFeasibility",
    "PymooProblem",
    "R2Score",
    "RBFKernel",
    "RangeScaling",
    "RegressionSurrogate",
    "RejectedChange",
    "Repair",
    "ReplaceComponent",
    "ReplaceInPopulation",
    "ReplacementRejectedError",
    "ReplicateSummary",
    "Result",
    "RoleCallEvent",
    "RunEndEvent",
    "RunStartEvent",
    "Runtime",
    "SaealibError",
    "SetParameter",
    "Severity",
    "SklearnClassificationSurrogate",
    "SklearnSurrogate",
    "SpearmanCorrelation",
    "StandardScaling",
    "StochasticRanking",
    "Surrogate",
    "SurrogateAccuracy",
    "SurrogateAccuracyMetric",
    "SurrogateEndEvent",
    "SurrogateManager",
    "SurrogatePrediction",
    "SurrogateStartEvent",
    "SurvivorSelection",
    "Termination",
    "TerminationCondition",
    "TrainingData",
    "TrainingSet",
    "ValidationError",
    "Variable",
    "ViolationAggregator",
    "acquisition",
    "aggregate_replicates",
    "algorithm",
    "benchmarks",
    "callback",
    "comparator",
    "component",
    "controller",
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
    "AccuracyBasedSurrogateSwitcher": "saealib.surrogate.switcher",
    "AccuracyEvaluator": "saealib.surrogate.accuracy_evaluator",
    "AcquisitionEndEvent": "saealib.callback",
    "AcquisitionStartEvent": "saealib.callback",
    "ArchiveMixin": "saealib.population",
    "CORSDistance": "saealib.acquisition",
    "ComparisonSurrogate": "saealib.surrogate",
    "ConstraintRule": "saealib.comparator.constraint_rule",
    "Controller": "saealib.controller",
    "Decomposition": "saealib.decomposition",
    "DecompositionComparator": "saealib.decomposition",
    "Dominator": "saealib.comparator.dominator",
    "EpsilonSchedule": "saealib.controller",
    "FeasibilityFirst": "saealib.comparator.constraint_rule",
    "FixedSchedule": "saealib.controller",
    "LowerConfidenceBound": "saealib.acquisition",
    "MaxUncertainty": "saealib.acquisition",
    "MeanPrediction": "saealib.acquisition",
    "NonDominatedSorter": "saealib.comparator",
    "OptimizationState": "saealib.execution.observation",
    "ParameterSchedule": "saealib.controller",
    "Penalty": "saealib.comparator.constraint_rule",
    "ParetoComparator": "saealib.comparator",
    "ParetoMixin": "saealib.population",
    "PerCandidate": "saealib.surrogate.fit_scope",
    "PostAskEvent": "saealib.callback",
    "PostCrossoverEvent": "saealib.callback",
    "PostMutationEvent": "saealib.callback",
    "PostSurrogateFitEvent": "saealib.callback",
    "PredictionChannel": "saealib.surrogate",
    "ProbabilityOfFeasibility": "saealib.acquisition",
    "ProductOfFeasibility": "saealib.acquisition",
    "PymooProblem": "saealib.problem",
    "R2Score": "saealib.surrogate.metric",
    "RBFKernel": "saealib.surrogate.rbf_kernel",
    "RMSE": "saealib.surrogate.metric",
    "RegressionSurrogate": "saealib.surrogate",
    "ReplaceComponent": "saealib.execution.commit",
    "ReplaceInPopulation": "saealib.execution.commit",
    "SetParameter": "saealib.execution.commit",
    "SklearnClassificationSurrogate": "saealib.surrogate",
    "SklearnSurrogate": "saealib.surrogate",
    "SpearmanCorrelation": "saealib.surrogate.metric",
    "StochasticRanking": "saealib.comparator.constraint_rule",
    "SurrogateAccuracy": "saealib.surrogate.accuracy_evaluator",
    "SurrogateAccuracyMetric": "saealib.surrogate.metric",
    "SurrogateEndEvent": "saealib.callback",
    "SurrogatePrediction": "saealib.surrogate",
    "SurrogateStartEvent": "saealib.callback",
    "TrainingData": "saealib.surrogate.training_set",
    "TrainingSet": "saealib.surrogate.training_set",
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
    "load_preset": "saealib._defaults.presets",
    "logging_generation": "saealib.callback",
    "logging_generation_hv": "saealib.callback",
    "non_dominated_sort": "saealib.comparator",
    "product_combine": "saealib.surrogate.manager",
    "rank_weighted_combine": "saealib.surrogate.manager",
    "repair_clipping": "saealib.repair",
    "save_preset": "saealib._defaults.presets",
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
