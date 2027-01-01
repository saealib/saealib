"""Type stubs for saealib's curated top-level package surface.

Covers both the eager root surface and the lazy-loaded root surface. A
subpackage's ``__all__`` is its own namespace contract and is not mirrored
here automatically.
"""

__all__ = [
    "BEHAVIOR",
    "CANCELLED",
    "CONSTRAINT",
    "COST",
    "CV",
    "FAILED",
    "FEATURE",
    "GA",
    "HUMAN",
    "IMPUTED",
    "OBJECTIVE",
    "OK",
    "PSO",
    "RMSE",
    "SIMULATOR",
    "SURROGATE",
    "TIMEOUT",
    "TRUE",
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
    "Chain",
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
    "EvaluateRequest",
    "EvaluationAdapter",
    "EvaluationError",
    "EvaluationErrorInfo",
    "EvaluationFatalError",
    "EvaluationHandle",
    "EvaluationLimits",
    "EvaluationOutcome",
    "EvaluationPlan",
    "EvaluationPlanner",
    "EvaluationProtocolError",
    "EvaluationQuery",
    "EvaluationRequest",
    "EvaluationResult",
    "EvaluationStatus",
    "EvaluationSubmissionError",
    "EvaluationUpdate",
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
    "PendingEvaluation",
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
    "StagedColumns",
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
    "Transition",
    "TransitionContext",
    "ValidationError",
    "Variable",
    "ViolationAggregator",
    "acquisition",
    "aggregate_replicates",
    "algorithm",
    "benchmarks",
    "callback",
    "chain",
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
    "uniform_weight_vectors",
    "variables",
    "viz",
]

__version__: str

from saealib import (
    acquisition as acquisition,
)
from saealib import (
    algorithm as algorithm,
)
from saealib import (
    benchmarks as benchmarks,
)
from saealib import (
    callback as callback,
)
from saealib import (
    comparator as comparator,
)
from saealib import (
    component as component,
)
from saealib import (
    controller as controller,
)
from saealib import (
    crossover as crossover,
)
from saealib import (
    decomposition as decomposition,
)
from saealib import (
    evaluation_planner as evaluation_planner,
)
from saealib import (
    evaluator as evaluator,
)
from saealib import (
    execution as execution,
)
from saealib import (
    experiment as experiment,
)
from saealib import (
    feedback as feedback,
)
from saealib import (
    indicators as indicators,
)
from saealib import (
    initializer as initializer,
)
from saealib import (
    mutation as mutation,
)
from saealib import (
    parent_selection as parent_selection,
)
from saealib import (
    population as population,
)
from saealib import (
    problem as problem,
)
from saealib import (
    registry as registry,
)
from saealib import (
    repair as repair,
)
from saealib import (
    space as space,
)
from saealib import (
    strategy as strategy,
)
from saealib import (
    surrogate as surrogate,
)
from saealib import (
    survivor_selection as survivor_selection,
)
from saealib import (
    transform as transform,
)
from saealib import (
    variables as variables,
)
from saealib import (
    viz as viz,
)
from saealib._defaults.presets import (
    load_preset as load_preset,
)
from saealib._defaults.presets import (
    save_preset as save_preset,
)
from saealib._observations import (
    BEHAVIOR as BEHAVIOR,
)
from saealib._observations import (
    CANCELLED as CANCELLED,
)
from saealib._observations import (
    CONSTRAINT as CONSTRAINT,
)
from saealib._observations import (
    COST as COST,
)
from saealib._observations import (
    CV as CV,
)
from saealib._observations import (
    FAILED as FAILED,
)
from saealib._observations import (
    FEATURE as FEATURE,
)
from saealib._observations import (
    HUMAN as HUMAN,
)
from saealib._observations import (
    IMPUTED as IMPUTED,
)
from saealib._observations import (
    OBJECTIVE as OBJECTIVE,
)
from saealib._observations import (
    OK as OK,
)
from saealib._observations import (
    SIMULATOR as SIMULATOR,
)
from saealib._observations import (
    SURROGATE as SURROGATE,
)
from saealib._observations import (
    TIMEOUT as TIMEOUT,
)
from saealib._observations import (
    TRUE as TRUE,
)
from saealib.acquisition import (
    AcquisitionFunction as AcquisitionFunction,
)
from saealib.acquisition import (
    AcquisitionResult as AcquisitionResult,
)
from saealib.acquisition import (
    BatchExpectedImprovement as BatchExpectedImprovement,
)
from saealib.acquisition import (
    CORSDistance as CORSDistance,
)
from saealib.acquisition import (
    ExpectedImprovement as ExpectedImprovement,
)
from saealib.acquisition import (
    LowerConfidenceBound as LowerConfidenceBound,
)
from saealib.acquisition import (
    MaxUncertainty as MaxUncertainty,
)
from saealib.acquisition import (
    MeanPrediction as MeanPrediction,
)
from saealib.acquisition import (
    PointwiseAcquisition as PointwiseAcquisition,
)
from saealib.acquisition import (
    ProbabilityOfFeasibility as ProbabilityOfFeasibility,
)
from saealib.acquisition import (
    ProductOfFeasibility as ProductOfFeasibility,
)
from saealib.acquisition import (
    gp_ucb_beta_schedule as gp_ucb_beta_schedule,
)
from saealib.algorithm import (
    GA as GA,
)
from saealib.algorithm import (
    PSO as PSO,
)
from saealib.algorithm import (
    Algorithm as Algorithm,
)
from saealib.algorithm import (
    DuplicateElimination as DuplicateElimination,
)
from saealib.algorithm import (
    GenomeGA as GenomeGA,
)
from saealib.api import (
    maximize as maximize,
)
from saealib.api import (
    minimize as minimize,
)
from saealib.callback import (
    AcquisitionEndEvent as AcquisitionEndEvent,
)
from saealib.callback import (
    AcquisitionStartEvent as AcquisitionStartEvent,
)
from saealib.callback import (
    CallbackManager as CallbackManager,
)
from saealib.callback import (
    ConfigurationChange as ConfigurationChange,
)
from saealib.callback import (
    ConfigurationCommittedEvent as ConfigurationCommittedEvent,
)
from saealib.callback import (
    Event as Event,
)
from saealib.callback import (
    GenerationEndEvent as GenerationEndEvent,
)
from saealib.callback import (
    GenerationStartEvent as GenerationStartEvent,
)
from saealib.callback import (
    InitialEvaluationEndEvent as InitialEvaluationEndEvent,
)
from saealib.callback import (
    InitialEvaluationStartEvent as InitialEvaluationStartEvent,
)
from saealib.callback import (
    PostAskEvent as PostAskEvent,
)
from saealib.callback import (
    PostCrossoverEvent as PostCrossoverEvent,
)
from saealib.callback import (
    PostEvaluationEvent as PostEvaluationEvent,
)
from saealib.callback import (
    PostEvaluationRequestEvent as PostEvaluationRequestEvent,
)
from saealib.callback import (
    PostMutationEvent as PostMutationEvent,
)
from saealib.callback import (
    PostSurrogateFitEvent as PostSurrogateFitEvent,
)
from saealib.callback import (
    RunEndEvent as RunEndEvent,
)
from saealib.callback import (
    RunStartEvent as RunStartEvent,
)
from saealib.callback import (
    SurrogateEndEvent as SurrogateEndEvent,
)
from saealib.callback import (
    SurrogateStartEvent as SurrogateStartEvent,
)
from saealib.callback import (
    logging_generation as logging_generation,
)
from saealib.callback import (
    logging_generation_hv as logging_generation_hv,
)
from saealib.checkpoint import (
    CheckpointCallback as CheckpointCallback,
)
from saealib.comparator import (
    Comparator as Comparator,
)
from saealib.comparator import (
    NonDominatedSorter as NonDominatedSorter,
)
from saealib.comparator import (
    ParetoComparator as ParetoComparator,
)
from saealib.comparator import (
    crowding_distance as crowding_distance,
)
from saealib.comparator import (
    crowding_distance_all_fronts as crowding_distance_all_fronts,
)
from saealib.comparator import (
    dda_non_dominated_sort as dda_non_dominated_sort,
)
from saealib.comparator import (
    non_dominated_sort as non_dominated_sort,
)
from saealib.comparator import (
    spea2_fitness as spea2_fitness,
)
from saealib.comparator.constraint_rule import (
    ConstraintRule as ConstraintRule,
)
from saealib.comparator.constraint_rule import (
    FeasibilityFirst as FeasibilityFirst,
)
from saealib.comparator.constraint_rule import (
    Penalty as Penalty,
)
from saealib.comparator.constraint_rule import (
    StochasticRanking as StochasticRanking,
)
from saealib.comparator.dominator import (
    Dominator as Dominator,
)
from saealib.component import (
    runtime_parameters as runtime_parameters,
)
from saealib.component import (
    standalone as standalone,
)
from saealib.component.boundary import (
    RoleCallEvent as RoleCallEvent,
)
from saealib.controller import (
    Controller as Controller,
)
from saealib.controller import (
    EpsilonSchedule as EpsilonSchedule,
)
from saealib.controller import (
    FixedSchedule as FixedSchedule,
)
from saealib.controller import (
    ParameterSchedule as ParameterSchedule,
)
from saealib.crossover import (
    Crossover as Crossover,
)
from saealib.decomposition import (
    Decomposition as Decomposition,
)
from saealib.decomposition import (
    DecompositionComparator as DecompositionComparator,
)
from saealib.diagnostics import (
    Diagnostic as Diagnostic,
)
from saealib.diagnostics import (
    Severity as Severity,
)
from saealib.evaluation_planner import (
    EvaluateAll as EvaluateAll,
)
from saealib.evaluation_planner import (
    EvaluationPlan as EvaluationPlan,
)
from saealib.evaluation_planner import (
    EvaluationPlanner as EvaluationPlanner,
)
from saealib.evaluation_planner import (
    FidelityPromotion as FidelityPromotion,
)
from saealib.evaluation_planner import (
    ReplicateSummary as ReplicateSummary,
)
from saealib.evaluation_planner import (
    aggregate_replicates as aggregate_replicates,
)
from saealib.evaluator import (
    EvaluationAdapter as EvaluationAdapter,
)
from saealib.evaluator import (
    EvaluationErrorInfo as EvaluationErrorInfo,
)
from saealib.evaluator import (
    EvaluationHandle as EvaluationHandle,
)
from saealib.evaluator import (
    EvaluationLimits as EvaluationLimits,
)
from saealib.evaluator import (
    EvaluationQuery as EvaluationQuery,
)
from saealib.evaluator import (
    EvaluationRequest as EvaluationRequest,
)
from saealib.evaluator import (
    EvaluationResult as EvaluationResult,
)
from saealib.evaluator import (
    EvaluationStatus as EvaluationStatus,
)
from saealib.evaluator import (
    EvaluationUpdate as EvaluationUpdate,
)
from saealib.evaluator import (
    Evaluator as Evaluator,
)
from saealib.evaluator import (
    PendingEvaluation as PendingEvaluation,
)
from saealib.exceptions import (
    CheckpointError as CheckpointError,
)
from saealib.exceptions import (
    ConfigurationError as ConfigurationError,
)
from saealib.exceptions import (
    EvaluationError as EvaluationError,
)
from saealib.exceptions import (
    EvaluationFatalError as EvaluationFatalError,
)
from saealib.exceptions import (
    EvaluationProtocolError as EvaluationProtocolError,
)
from saealib.exceptions import (
    EvaluationSubmissionError as EvaluationSubmissionError,
)
from saealib.exceptions import (
    RejectedChange as RejectedChange,
)
from saealib.exceptions import (
    ReplacementRejectedError as ReplacementRejectedError,
)
from saealib.exceptions import (
    SaealibError as SaealibError,
)
from saealib.exceptions import (
    ValidationError as ValidationError,
)
from saealib.execution.commit import (
    ReplaceComponent as ReplaceComponent,
)
from saealib.execution.commit import (
    ReplaceInPopulation as ReplaceInPopulation,
)
from saealib.execution.commit import (
    SetParameter as SetParameter,
)
from saealib.execution.driving import (
    Optimizer as Optimizer,
)
from saealib.execution.islands import (
    Islands as Islands,
)
from saealib.execution.observation import (
    OptimizationState as OptimizationState,
)
from saealib.execution.runtime import (
    Runtime as Runtime,
)
from saealib.execution.transition import (
    Chain as Chain,
)
from saealib.execution.transition import (
    EvaluateRequest as EvaluateRequest,
)
from saealib.execution.transition import (
    EvaluationOutcome as EvaluationOutcome,
)
from saealib.execution.transition import (
    StagedColumns as StagedColumns,
)
from saealib.execution.transition import (
    Transition as Transition,
)
from saealib.execution.transition import (
    TransitionContext as TransitionContext,
)
from saealib.execution.transition import (
    chain as chain,
)
from saealib.feedback import (
    ComparatorWorstFallback as ComparatorWorstFallback,
)
from saealib.feedback import (
    FeedbackBuilder as FeedbackBuilder,
)
from saealib.feedback import (
    FeedbackResult as FeedbackResult,
)
from saealib.feedback import (
    NoFeedback as NoFeedback,
)
from saealib.indicators import (
    gd as gd,
)
from saealib.indicators import (
    gd_plus as gd_plus,
)
from saealib.indicators import (
    hypervolume as hypervolume,
)
from saealib.indicators import (
    hypervolume_contributions as hypervolume_contributions,
)
from saealib.indicators import (
    igd as igd,
)
from saealib.indicators import (
    igd_plus as igd_plus,
)
from saealib.indicators import (
    spacing as spacing,
)
from saealib.indicators import (
    spread as spread,
)
from saealib.indicators import (
    uniform_weight_vectors as uniform_weight_vectors,
)
from saealib.initializer import (
    Initializer as Initializer,
)
from saealib.mutation import (
    Mutation as Mutation,
)
from saealib.parent_selection import (
    ParentSelection as ParentSelection,
)
from saealib.population import (
    Archive as Archive,
)
from saealib.population import (
    ArchiveMixin as ArchiveMixin,
)
from saealib.population import (
    Individual as Individual,
)
from saealib.population import (
    ParetoArchive as ParetoArchive,
)
from saealib.population import (
    ParetoMixin as ParetoMixin,
)
from saealib.population import (
    Population as Population,
)
from saealib.population import (
    PopulationAttribute as PopulationAttribute,
)
from saealib.problem import (
    EqualityConstraint as EqualityConstraint,
)
from saealib.problem import (
    InequalityConstraint as InequalityConstraint,
)
from saealib.problem import (
    Problem as Problem,
)
from saealib.problem import (
    ProblemView as ProblemView,
)
from saealib.problem import (
    PymooProblem as PymooProblem,
)
from saealib.problem import (
    ViolationAggregator as ViolationAggregator,
)
from saealib.problem import (
    exponential_epsilon_schedule as exponential_epsilon_schedule,
)
from saealib.problem import (
    linear_epsilon_schedule as linear_epsilon_schedule,
)
from saealib.registry import (
    register as register,
)
from saealib.repair import (
    BoundReflect as BoundReflect,
)
from saealib.repair import (
    BoundReinit as BoundReinit,
)
from saealib.repair import (
    Repair as Repair,
)
from saealib.repair import (
    repair_clipping as repair_clipping,
)
from saealib.result import (
    Result as Result,
)
from saealib.strategy import (
    OptimizationStrategy as OptimizationStrategy,
)
from saealib.surrogate import (
    ComparisonSurrogate as ComparisonSurrogate,
)
from saealib.surrogate import (
    PostFitSurrogate as PostFitSurrogate,
)
from saealib.surrogate import (
    PredictionChannel as PredictionChannel,
)
from saealib.surrogate import (
    RegressionSurrogate as RegressionSurrogate,
)
from saealib.surrogate import (
    SklearnClassificationSurrogate as SklearnClassificationSurrogate,
)
from saealib.surrogate import (
    SklearnSurrogate as SklearnSurrogate,
)
from saealib.surrogate import (
    Surrogate as Surrogate,
)
from saealib.surrogate import (
    SurrogatePrediction as SurrogatePrediction,
)
from saealib.surrogate.accuracy_evaluator import (
    AccuracyEvaluator as AccuracyEvaluator,
)
from saealib.surrogate.accuracy_evaluator import (
    SurrogateAccuracy as SurrogateAccuracy,
)
from saealib.surrogate.fit_scope import (
    PerCandidate as PerCandidate,
)
from saealib.surrogate.manager import (
    SurrogateManager as SurrogateManager,
)
from saealib.surrogate.manager import (
    product_combine as product_combine,
)
from saealib.surrogate.manager import (
    rank_weighted_combine as rank_weighted_combine,
)
from saealib.surrogate.metric import (
    RMSE as RMSE,
)
from saealib.surrogate.metric import (
    R2Score as R2Score,
)
from saealib.surrogate.metric import (
    SpearmanCorrelation as SpearmanCorrelation,
)
from saealib.surrogate.metric import (
    SurrogateAccuracyMetric as SurrogateAccuracyMetric,
)
from saealib.surrogate.rbf_kernel import (
    RBFKernel as RBFKernel,
)
from saealib.surrogate.switcher import (
    AccuracyBasedSurrogateSwitcher as AccuracyBasedSurrogateSwitcher,
)
from saealib.surrogate.training_set import (
    TrainingData as TrainingData,
)
from saealib.surrogate.training_set import (
    TrainingSet as TrainingSet,
)
from saealib.survivor_selection import (
    SurvivorSelection as SurvivorSelection,
)
from saealib.termination import (
    Termination as Termination,
)
from saealib.termination import (
    TerminationCondition as TerminationCondition,
)
from saealib.termination import (
    f_target as f_target,
)
from saealib.termination import (
    max_fe as max_fe,
)
from saealib.termination import (
    max_gen as max_gen,
)
from saealib.termination import (
    max_steps as max_steps,
)
from saealib.termination import (
    stalled as stalled,
)
from saealib.transform import (
    BoundsScaling as BoundsScaling,
)
from saealib.transform import (
    RangeScaling as RangeScaling,
)
from saealib.transform import (
    StandardScaling as StandardScaling,
)
from saealib.variables import (
    CategoricalVariable as CategoricalVariable,
)
from saealib.variables import (
    ContinuousVariable as ContinuousVariable,
)
from saealib.variables import (
    IntegerVariable as IntegerVariable,
)
from saealib.variables import (
    Variable as Variable,
)

_LAZY_EXPORTS: dict[str, str]

_SUBPACKAGES: frozenset[str]
