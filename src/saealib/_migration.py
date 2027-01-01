"""Names from earlier releases and saved preset document conversion.

Importing a retired path, importing a retired name with ``from``, and reading a
retired attribute each raise an error naming the current location. Looking up a
retired path with ``importlib.util.find_spec`` raises the same informative
``ImportError``; lookups for other modules are left to the normal import
system.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Mapping
from typing import Any

from saealib.exceptions import ValidationError

PRESET_SCHEMA_VERSION = 4

_PRESET_TOP_LEVEL_KEYS = (
    "strategy",
    "initializer",
    "termination",
    "comparator",
    "repair",
    "violation_aggregator",
    "shared",
)
_PASSTHROUGH_TOP_LEVEL_KEYS = tuple(
    key
    for key in _PRESET_TOP_LEVEL_KEYS
    if key not in ("strategy", "initializer", "termination")
)
_FLAT_CHILD_KEYS = (
    "algorithm",
    "surrogate_manager",
    "acquisition",
    "evaluation_planner",
    "feedback",
)
_FLAT_PRESET_KEYS = frozenset(
    {
        "schema_version",
        "strategy",
        "termination",
        *_PASSTHROUGH_TOP_LEVEL_KEYS,
        *_FLAT_CHILD_KEYS,
    }
)
_NESTED_PRESET_KEYS = frozenset(
    {"schema_version", "optimizer", *_PRESET_TOP_LEVEL_KEYS}
)
_OLD_TO_NEW: dict[str, str] = {
    "feedback_builder": "feedback",
    "saealib.AccuracyBasedSurrogateSwitcher": (
        "saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher"
    ),
    "saealib.AccuracyEvaluator": (
        "saealib.surrogate.accuracy_evaluator.AccuracyEvaluator"
    ),
    "saealib.AcquisitionFunction": "saealib.acquisition.AcquisitionFunction",
    "saealib.Algorithm": "saealib.algorithm.Algorithm",
    "saealib.AllRows": "saealib.surrogate.rows.AllRows",
    "saealib.ArchiveMixin": "saealib.core.ArchiveMixin",
    "saealib.ArchiveObjectiveSet": "saealib.surrogate.training_set.ArchiveObjective",
    "saealib.AsyncEvaluator": "saealib.evaluator.Async",
    "saealib.Attribute": "saealib.core.Attribute",
    "saealib.BEHAVIOR": "literal:behavior",
    "saealib.BatchExpectedImprovement": "saealib.acquisition.BatchExpectedImprovement",
    "saealib.BoundReflect": "saealib.repair.BoundReflect",
    "saealib.BoundReinit": "saealib.repair.BoundReinit",
    "saealib.BoundsScaling": "saealib.transform.BoundsScaling",
    "saealib.BoundsService": "saealib.core.BoundsService",
    "saealib.CANCELLED": "literal:cancelled",
    "saealib.CONSTRAINT": "literal:constraint",
    "saealib.CORSDistance": "saealib.acquisition.CORSDistance",
    "saealib.CORSReference": "saealib.acquisition.CORSReference",
    "saealib.COST": "literal:cost",
    "saealib.CV": "literal:cv",
    "saealib.CandidateIds": "saealib.core.CandidateIds",
    "saealib.Chain": "saealib.transition.Chain",
    "saealib.CloneService": "saealib.core.CloneService",
    "saealib.Comparator": "saealib.comparator.Comparator",
    "saealib.ComparatorWorstFallback": "saealib.feedback.ComparatorWorstFallback",
    "saealib.ComparisonService": "saealib.core.ComparisonService",
    "saealib.ComparisonSurrogate": "saealib.surrogate.ComparisonSurrogate",
    "saealib.Component": "saealib.component.Component",
    "saealib.ComponentReference": "saealib.core.ComponentReference",
    "saealib.ComponentTree": "saealib.core.ComponentTree",
    "saealib.CompositeAcquisition": "saealib.acquisition.Composite",
    "saealib.CompositeSurrogateManager": "saealib.surrogate.manager.Composite",
    "saealib.Configuration": "saealib.core.Configuration",
    "saealib.ConfigurationEntry": "saealib.core.ConfigurationEntry",
    "saealib.ConstraintObjectiveSet": (
        "saealib.surrogate.training_set.ConstraintObjective"
    ),
    "saealib.ConstraintRule": "saealib.comparator.constraint_rule.ConstraintRule",
    "saealib.Controller": "saealib.controller.Controller",
    "saealib.Crossover": "saealib.crossover.Crossover",
    "saealib.CrossoverBLXAlpha": "saealib.crossover.BLXAlpha",
    "saealib.CrossoverCategorical": "saealib.crossover.Categorical",
    "saealib.CrossoverIntegerSBX": "saealib.crossover.IntegerSBX",
    "saealib.CrossoverOnePoint": "saealib.crossover.OnePoint",
    "saealib.CrossoverSBX": "saealib.crossover.SBX",
    "saealib.CrossoverTwoPoint": "saealib.crossover.TwoPoint",
    "saealib.CrossoverUniform": "saealib.crossover.Uniform",
    "saealib.CubicKernel": "saealib.surrogate.rbf_kernel.Cubic",
    "saealib.Data": "saealib.surrogate.training_set.Data",
    "saealib.DeapCrossover": "saealib.crossover.Deap",
    "saealib.DeapGenerateUpdateAlgorithm": "saealib.algorithm.DeapGenerateUpdate",
    "saealib.DeapMutation": "saealib.mutation.Deap",
    "saealib.Decomposition": "saealib.decomposition.Decomposition",
    "saealib.DecompositionComparator": "saealib.comparator.Decomposition",
    "saealib.DenseNumericView": "saealib.core.DenseNumericView",
    "saealib.DenseVectorBatch": "saealib.population.DenseVectorBatch",
    "saealib.DerivedSamplingService": "saealib.core.DerivedSamplingService",
    "saealib.DerivedValidationService": "saealib.core.DerivedValidationService",
    "saealib.DirectStrategy": "saealib.strategy.Direct",
    "saealib.DistanceService": "saealib.core.DistanceService",
    "saealib.Dominator": "saealib.comparator.dominator.Dominator",
    "saealib.DuplicateElimination": "saealib.algorithm.DuplicateElimination",
    "saealib.EHVIAcquisition": "saealib.acquisition.EHVI",
    "saealib.EpsilonDominanceComparator": "saealib.comparator.EpsilonDominance",
    "saealib.EpsilonDominator": "saealib.comparator.dominator.Epsilon",
    "saealib.EpsilonSchedule": "saealib.controller.EpsilonSchedule",
    "saealib.EquivalenceService": "saealib.core.EquivalenceService",
    "saealib.EvaluateAll": "saealib.evaluation_planner.EvaluateAll",
    "saealib.EvaluateRequest": "saealib.transition.EvaluateRows",
    "saealib.EvaluationAdapter": "saealib.evaluator.EvaluationAdapter",
    "saealib.EvaluationErrorInfo": "saealib.evaluator.EvaluationErrorInfo",
    "saealib.EvaluationHandle": "saealib.evaluator.EvaluationHandle",
    "saealib.EvaluationLimits": "saealib.evaluator.EvaluationLimits",
    "saealib.EvaluationOutcome": "saealib.transition.EvaluatedRows",
    "saealib.EvaluationPlan": "saealib.evaluation_planner.EvaluationPlan",
    "saealib.EvaluationPlanner": "saealib.evaluation_planner.EvaluationPlanner",
    "saealib.EvaluationQuery": "saealib.evaluator.EvaluationQuery",
    "saealib.EvaluationRequest": "saealib.evaluator.EvaluationRequest",
    "saealib.EvaluationResult": "saealib.evaluator.EvaluationResult",
    "saealib.EvaluationStatus": "saealib.evaluator.EvaluationStatus",
    "saealib.EvaluationUpdate": "saealib.evaluator.EvaluationUpdate",
    "saealib.Evaluator": "saealib.evaluator.Evaluator",
    "saealib.ExpectedImprovement": "saealib.acquisition.ExpectedImprovement",
    "saealib.F": "saealib.surrogate.training_set.F",
    "saealib.FAILED": "literal:failed",
    "saealib.FEATURE": "literal:feature",
    "saealib.FallbackPolicy": "saealib.feedback.FallbackPolicy",
    "saealib.FeasibilityClassificationSet": (
        "saealib.surrogate.training_set.FeasibilityClassification"
    ),
    "saealib.FeasibilityFirst": "saealib.comparator.constraint_rule.FeasibilityFirst",
    "saealib.FeatureEncoder": "saealib.space.FeatureEncoder",
    "saealib.FeedbackBuilder": "saealib.feedback.FeedbackBuilder",
    "saealib.FidelityEvaluation": "saealib.evaluation_planner.Fidelity",
    "saealib.FidelityPromotion": "saealib.evaluation_planner.FidelityPromotion",
    "saealib.FingerprintService": "saealib.core.FingerprintService",
    "saealib.FitScope": "saealib.surrogate.fit_scope.FitScope",
    "saealib.FixedSchedule": "saealib.controller.FixedSchedule",
    "saealib.G": "saealib.surrogate.training_set.G",
    "saealib.GA": "saealib.algorithm.GA",
    "saealib.GaussianKernel": "saealib.surrogate.rbf_kernel.Gaussian",
    "saealib.GenCtrlSwitcher": "saealib.surrogate.switcher.GenCtrl",
    "saealib.GenerationBasedStrategy": "saealib.strategy.GenerationBased",
    "saealib.GenomeBatch": "saealib.population.GenomeBatch",
    "saealib.GenomeCodec": "saealib.core.GenomeCodec",
    "saealib.GenomeGA": "saealib.algorithm.GenomeGA",
    "saealib.GenomeInitializer": "saealib.initializer.Genome",
    "saealib.GlobalSurrogateManager": "saealib.surrogate.manager.Global",
    "saealib.GradientRepair": "saealib.repair.Gradient",
    "saealib.HUMAN": "literal:human",
    "saealib.HeldOutAccuracyEvaluator": "saealib.surrogate.accuracy_evaluator.HeldOut",
    "saealib.History": "saealib.execution.History",
    "saealib.HypervolumeComparator": "saealib.comparator.Hypervolume",
    "saealib.IDAllocator": "saealib.core.IDAllocator",
    "saealib.IMPUTED": "literal:imputed",
    "saealib.Index": "saealib.core.Index",
    "saealib.IndividualBasedStrategy": "saealib.strategy.IndividualBased",
    "saealib.Initializer": "saealib.initializer.Initializer",
    "saealib.InverseDensityAcquisition": "saealib.acquisition.InverseDensity",
    "saealib.Islands": "saealib.execution.Islands",
    "saealib.JoblibEvaluator": "saealib.evaluator.Joblib",
    "saealib.KFoldAccuracyEvaluator": "saealib.surrogate.accuracy_evaluator.KFold",
    "saealib.KNNConstraintObjectiveSet": (
        "saealib.surrogate.training_set.KNNConstraintObjective"
    ),
    "saealib.KNNObjectiveSet": "saealib.surrogate.training_set.KNNObjective",
    "saealib.Key": "saealib.core.Key",
    "saealib.LHSInitializer": "saealib.initializer.LHS",
    "saealib.LOOAccuracyEvaluator": "saealib.surrogate.accuracy_evaluator.LOO",
    "saealib.LevelBasedSet": "saealib.surrogate.training_set.LevelBased",
    "saealib.LinearKernel": "saealib.surrogate.rbf_kernel.Linear",
    "saealib.LinearRankSelection": "saealib.parent_selection.LinearRank",
    "saealib.LocalSurrogateManager": "saealib.surrogate.manager.Local",
    "saealib.LogTransform": "saealib.transform.Log",
    "saealib.LowerConfidenceBound": "saealib.acquisition.LowerConfidenceBound",
    "saealib.ManagerSwitcher": "saealib.surrogate.switcher.Manager",
    "saealib.MaternKernel": "saealib.surrogate.rbf_kernel.Matern",
    "saealib.MaxUncertainty": "saealib.acquisition.MaxUncertainty",
    "saealib.MaximinDistanceAcquisition": "saealib.acquisition.MaximinDistance",
    "saealib.MeanPrediction": "saealib.acquisition.MeanPrediction",
    "saealib.MixedFeedback": "saealib.feedback.Mixed",
    "saealib.MultiquadricKernel": "saealib.surrogate.rbf_kernel.Multiquadric",
    "saealib.Mutation": "saealib.mutation.Mutation",
    "saealib.MutationCategorical": "saealib.mutation.Categorical",
    "saealib.MutationGaussian": "saealib.mutation.Gaussian",
    "saealib.MutationIntegerUniform": "saealib.mutation.IntegerUniform",
    "saealib.MutationPolynomial": "saealib.mutation.Polynomial",
    "saealib.MutationUniform": "saealib.mutation.Uniform",
    "saealib.NO_DEFAULT": "saealib.component.NO_DEFAULT",
    "saealib.NSGA2Comparator": "saealib.comparator.NSGA2",
    "saealib.NSGA3Comparator": "saealib.comparator.NSGA3",
    "saealib.NearestRows": "saealib.surrogate.rows.Nearest",
    "saealib.NoFeedback": "saealib.feedback.NoFeedback",
    "saealib.NoveltyAcquisition": "saealib.acquisition.Novelty",
    "saealib.OBJECTIVE": "literal:objective",
    "saealib.OK": "literal:ok",
    "saealib.ObjectBatch": "saealib.population.ObjectBatch",
    "saealib.ObjectSpace": "saealib.space.ObjectSpace",
    "saealib.OptimizationState": "saealib.core.OptimizationState",
    "saealib.OptimizationStrategy": "saealib.strategy.OptimizationStrategy",
    "saealib.Optimizer": "saealib.execution.optimizer.Optimizer",
    "saealib.OrderCrossover": "saealib.crossover.Order",
    "saealib.PBIDecomposition": "saealib.decomposition.PBI",
    "saealib.PSO": "saealib.algorithm.PSO",
    "saealib.PairwiseComparisonSet": (
        "saealib.surrogate.training_set.PairwiseComparison"
    ),
    "saealib.PairwiseSurrogateManager": "saealib.surrogate.manager.Pairwise",
    "saealib.ParEGOAcquisition": "saealib.acquisition.ParEGO",
    "saealib.ParameterKind": "saealib.component.ParameterKind",
    "saealib.ParameterSchedule": "saealib.controller.ParameterSchedule",
    "saealib.ParameterSpec": "saealib.component.ParameterSpec",
    "saealib.ParentSelection": "saealib.parent_selection.ParentSelection",
    "saealib.ParetoComparator": "saealib.comparator.Pareto",
    "saealib.ParetoDominator": "saealib.comparator.dominator.Pareto",
    "saealib.ParetoMixin": "saealib.core.ParetoMixin",
    "saealib.Penalty": "saealib.comparator.constraint_rule.Penalty",
    "saealib.PendingEvaluation": "saealib.evaluator.PendingEvaluation",
    "saealib.PerCandidate": "saealib.surrogate.fit_scope.PerCandidate",
    "saealib.PerObjectiveSurrogate": "saealib.surrogate.PerObjective",
    "saealib.PermutationBatch": "saealib.population.PermutationBatch",
    "saealib.PermutationSpace": "saealib.space.PermutationSpace",
    "saealib.PointwiseAcquisition": "saealib.acquisition.PointwiseAcquisition",
    "saealib.PopulationRows": "saealib.surrogate.rows.PopulationRows",
    "saealib.Position": "saealib.core.Position",
    "saealib.PositionSegment": "saealib.core.PositionSegment",
    "saealib.PostCrossover": "saealib.crossover.Post",
    "saealib.PostFitComparisonSurrogate": "saealib.surrogate.PostFitComparison",
    "saealib.PostFitSurrogate": "saealib.surrogate.PostFitSurrogate",
    "saealib.PostMutation": "saealib.mutation.Post",
    "saealib.PreSelectionStrategy": "saealib.strategy.PreSelection",
    "saealib.PredictedFeedback": "saealib.feedback.Predicted",
    "saealib.PredictionChannel": "saealib.PredictedQuantity",
    "saealib.PredictionTarget": "saealib.surrogate.training_set.PredictionTarget",
    "saealib.ProbabilityOfFeasibility": "saealib.acquisition.ProbabilityOfFeasibility",
    "saealib.ProblemView": "saealib.core.ProblemView",
    "saealib.ProductOfFeasibility": "saealib.acquisition.ProductOfFeasibility",
    "saealib.Progress": "saealib.strategy.Progress",
    "saealib.Proposal": "saealib.strategy.Proposal",
    "saealib.ProposalResults": "saealib.strategy.ProposalResults",
    "saealib.PymooAlgorithm": "saealib.algorithm.Pymoo",
    "saealib.PymooCrossover": "saealib.crossover.Pymoo",
    "saealib.PymooMutation": "saealib.mutation.Pymoo",
    "saealib.R2Score": "saealib.surrogate.metric.R2Score",
    "saealib.RBFKernel": "saealib.surrogate.rbf_kernel.RBFKernel",
    "saealib.RBFSurrogate": "saealib.surrogate.RBF",
    "saealib.RMSE": "saealib.surrogate.metric.RMSE",
    "saealib.RNSGA2Comparator": "saealib.comparator.RNSGA2",
    "saealib.RandomInitializer": "saealib.initializer.Random",
    "saealib.RangeScaling": "saealib.transform.RangeScaling",
    "saealib.RatioEvaluation": "saealib.evaluation_planner.Ratio",
    "saealib.ReferencePointComparisonSet": (
        "saealib.surrogate.training_set.ReferencePointComparison"
    ),
    "saealib.RegressionSurrogate": "saealib.surrogate.RegressionSurrogate",
    "saealib.Repair": "saealib.repair.Repair",
    "saealib.RepeatedEvaluation": "saealib.evaluation_planner.Repeated",
    "saealib.ReplicateSummary": "saealib.evaluation_planner.ReplicateSummary",
    "saealib.Role": "saealib.component.Role",
    "saealib.RoleCallEvent": "saealib.core.RoleCallEvent",
    "saealib.RoleMethod": "saealib.component.RoleMethod",
    "saealib.RowSelector": "saealib.surrogate.rows.RowSelector",
    "saealib.SIMULATOR": "literal:simulator",
    "saealib.SMSEGOAcquisition": "saealib.acquisition.SMSEGO",
    "saealib.SPEA2Comparator": "saealib.comparator.SPEA2",
    "saealib.SURROGATE": "literal:surrogate",
    "saealib.SamplingService": "saealib.core.SamplingService",
    "saealib.Scaling": "saealib.transform.Scaling",
    "saealib.SearchSpace": "saealib.space.SearchSpace",
    "saealib.SelectionPolicy": "saealib.feedback.SelectionPolicy",
    "saealib.SequenceMutation": "saealib.mutation.Sequence",
    "saealib.SequenceSpace": "saealib.space.SequenceSpace",
    "saealib.SequentialSelection": "saealib.parent_selection.Sequential",
    "saealib.SerialEvaluator": "saealib.evaluator.Serial",
    "saealib.ServiceRegistry": "saealib.core.ServiceRegistry",
    "saealib.Shared": "saealib.surrogate.fit_scope.Shared",
    "saealib.SingleObjectiveComparator": "saealib.comparator.SingleObjective",
    "saealib.SingleSurrogateManager": "saealib.surrogate.manager.Single",
    "saealib.SklearnClassificationSurrogate": (
        "saealib.surrogate.SklearnClassificationSurrogate"
    ),
    "saealib.SklearnGPRSurrogate": "saealib.surrogate.SklearnGPR",
    "saealib.SklearnLGBMSurrogate": "saealib.surrogate.SklearnLGBM",
    "saealib.SklearnNNSurrogate": "saealib.surrogate.SklearnNN",
    "saealib.SklearnRFCClassificationSurrogate": (
        "saealib.surrogate.SklearnRFCClassification"
    ),
    "saealib.SklearnRFRSurrogate": "saealib.surrogate.SklearnRFR",
    "saealib.SklearnSVCClassificationSurrogate": (
        "saealib.surrogate.SklearnSVCClassification"
    ),
    "saealib.SklearnSVMSurrogate": "saealib.surrogate.SklearnSVM",
    "saealib.SklearnSurrogate": "saealib.surrogate.SklearnSurrogate",
    "saealib.SklearnXGBSurrogate": "saealib.surrogate.SklearnXGB",
    "saealib.SmoothedController": "saealib.controller.Smoothed",
    "saealib.SobolInitializer": "saealib.initializer.Sobol",
    "saealib.SpearmanCorrelation": "saealib.surrogate.metric.SpearmanCorrelation",
    "saealib.StagedColumns": "saealib.transition.StagedColumns",
    "saealib.StagnationController": "saealib.controller.Stagnation",
    "saealib.StandardScaling": "saealib.transform.StandardScaling",
    "saealib.SteadyStateStrategy": "saealib.strategy.SteadyState",
    "saealib.StepStatus": "saealib.execution.step_status.StepStatus",
    "saealib.StochasticRanking": "saealib.comparator.constraint_rule.StochasticRanking",
    "saealib.StrategySwitcher": "saealib.surrogate.switcher.Strategy",
    "saealib.Surrogate": "saealib.surrogate.Surrogate",
    "saealib.SurrogateAccuracyMetric": (
        "saealib.surrogate.metric.SurrogateAccuracyMetric"
    ),
    "saealib.SurrogateManager": "saealib.surrogate.manager.SurrogateManager",
    "saealib.SurvivorSelection": "saealib.survivor_selection.SurvivorSelection",
    "saealib.SwapMutation": "saealib.mutation.Swap",
    "saealib.TIMEOUT": "literal:timeout",
    "saealib.TRUE": "literal:true",
    "saealib.TchebycheffDecomposition": "saealib.decomposition.Tchebycheff",
    "saealib.Termination": "saealib.termination.Termination",
    "saealib.ThinPlateSplineKernel": "saealib.surrogate.rbf_kernel.ThinPlateSpline",
    "saealib.ThresholdController": "saealib.controller.Threshold",
    "saealib.TopKBipartitionSet": "saealib.surrogate.training_set.TopKBipartition",
    "saealib.TopKEvaluation": "saealib.evaluation_planner.TopK",
    "saealib.TorchSurrogate": "saealib.surrogate.Torch",
    "saealib.TournamentSelection": "saealib.parent_selection.Tournament",
    "saealib.TrainingSet": "saealib.surrogate.training_set.TrainingSet",
    "saealib.Transform": "saealib.transform.Transform",
    "saealib.Transition": "saealib.transition.Transition",
    "saealib.TransitionContext": "saealib.transition.TransitionContext",
    "saealib.TrueOnlyFeedback": "saealib.feedback.TrueOnly",
    "saealib.TruncationSelection": "saealib.survivor_selection.Truncation",
    "saealib.UnrecordedValue": "saealib.core.UnrecordedValue",
    "saealib.UnverifiedValue": "saealib.core.UnverifiedValue",
    "saealib.ValidationResult": "saealib.core.ValidationResult",
    "saealib.ValidationService": "saealib.core.ValidationService",
    "saealib.VariableLengthBatch": "saealib.population.VariableLengthBatch",
    "saealib.VectorSpace": "saealib.space.VectorSpace",
    "saealib.ViolationAggregator": "saealib.problem.ViolationAggregator",
    "saealib.WeightedSumComparator": "saealib.comparator.WeightedSum",
    "saealib.WeightedSumDecomposition": "saealib.decomposition.WeightedSum",
    "saealib.WinRateAcquisition": "saealib.acquisition.WinRate",
    "saealib.acquisition.CompositeAcquisition": "saealib.acquisition.Composite",
    "saealib.acquisition.EHVIAcquisition": "saealib.acquisition.EHVI",
    "saealib.acquisition.InverseDensityAcquisition": (
        "saealib.acquisition.InverseDensity"
    ),
    "saealib.acquisition.MaximinDistanceAcquisition": (
        "saealib.acquisition.MaximinDistance"
    ),
    "saealib.acquisition.NoveltyAcquisition": "saealib.acquisition.Novelty",
    "saealib.acquisition.ParEGOAcquisition": "saealib.acquisition.ParEGO",
    "saealib.acquisition.SMSEGOAcquisition": "saealib.acquisition.SMSEGO",
    "saealib.acquisition.WinRateAcquisition": "saealib.acquisition.WinRate",
    "saealib.aggregate_replicates": "saealib.evaluation_planner.aggregate_replicates",
    "saealib.algorithms": "saealib.algorithm",
    "saealib.algorithms.Algorithm": "saealib.algorithm.Algorithm",
    "saealib.algorithms.DeapGenerateUpdateAlgorithm": (
        "saealib.algorithm.DeapGenerateUpdate"
    ),
    "saealib.algorithms.GA": "saealib.algorithm.GA",
    "saealib.algorithms.GenomeGA": "saealib.algorithm.GenomeGA",
    "saealib.algorithms.PSO": "saealib.algorithm.PSO",
    "saealib.algorithms.PymooAlgorithm": "saealib.algorithm.Pymoo",
    "saealib.algorithms.base": "saealib.algorithm.base",
    "saealib.algorithms.deap_algorithm": "saealib.algorithm.deap_algorithm",
    "saealib.algorithms.ga": "saealib.algorithm.ga",
    "saealib.algorithms.genome_ga": "saealib.algorithm.genome_ga",
    "saealib.algorithms.pso": "saealib.algorithm.pso",
    "saealib.algorithms.pymoo_algorithm": "saealib.algorithm.pymoo_algorithm",
    "saealib.build_from_spec": "saealib.core.build_from_spec",
    "saealib.build_tree": "saealib.core.build_tree",
    "saealib.capture_configuration": "saealib.core.capture_configuration",
    "saealib.chain": "saealib.transition.chain",
    "saealib.comparators": "saealib.comparator",
    "saealib.comparators.Comparator": "saealib.comparator.Comparator",
    "saealib.comparators.ConstraintRule": (
        "saealib.comparator.constraint_rule.ConstraintRule"
    ),
    "saealib.comparators.Dominator": "saealib.comparator.dominator.Dominator",
    "saealib.comparators.EpsilonDominanceComparator": (
        "saealib.comparator.EpsilonDominance"
    ),
    "saealib.comparators.EpsilonDominator": "saealib.comparator.dominator.Epsilon",
    "saealib.comparators.FeasibilityFirst": (
        "saealib.comparator.constraint_rule.FeasibilityFirst"
    ),
    "saealib.comparators.HypervolumeComparator": "saealib.comparator.Hypervolume",
    "saealib.comparators.NSGA2Comparator": "saealib.comparator.NSGA2",
    "saealib.comparators.NSGA3Comparator": "saealib.comparator.NSGA3",
    "saealib.comparators.NonDominatedSorter": "saealib.NonDominatedSorter",
    "saealib.comparators.ParetoComparator": "saealib.comparator.Pareto",
    "saealib.comparators.ParetoDominator": "saealib.comparator.dominator.Pareto",
    "saealib.comparators.Penalty": "saealib.comparator.constraint_rule.Penalty",
    "saealib.comparators.RNSGA2Comparator": "saealib.comparator.RNSGA2",
    "saealib.comparators.SPEA2Comparator": "saealib.comparator.SPEA2",
    "saealib.comparators.SingleObjectiveComparator": (
        "saealib.comparator.SingleObjective"
    ),
    "saealib.comparators.StochasticRanking": (
        "saealib.comparator.constraint_rule.StochasticRanking"
    ),
    "saealib.comparators.WeightedSumComparator": "saealib.comparator.WeightedSum",
    "saealib.comparators.comparators": "saealib.comparator",
    "saealib.comparators.crowding_distance": "saealib.crowding_distance",
    "saealib.comparators.crowding_distance_all_fronts": (
        "saealib.crowding_distance_all_fronts"
    ),
    "saealib.comparators.dda_non_dominated_sort": "saealib.dda_non_dominated_sort",
    "saealib.comparators.default_comparator": "saealib.comparator.default_comparator",
    "saealib.comparators.dominance": "saealib.comparator.dominator",
    "saealib.comparators.nds": "saealib.comparator",
    "saealib.comparators.non_dominated_sort": "saealib.non_dominated_sort",
    "saealib.comparators.rules": "saealib.comparator.constraint_rule",
    "saealib.comparators.spea2_fitness": "saealib.spea2_fitness",
    "saealib.component.Attribute": "saealib.core.Attribute",
    "saealib.component.ComponentReference": "saealib.core.ComponentReference",
    "saealib.component.ComponentTree": "saealib.core.ComponentTree",
    "saealib.component.Configuration": "saealib.core.Configuration",
    "saealib.component.ConfigurationEntry": "saealib.core.ConfigurationEntry",
    "saealib.component.Index": "saealib.core.Index",
    "saealib.component.Key": "saealib.core.Key",
    "saealib.component.Position": "saealib.core.Position",
    "saealib.component.PositionSegment": "saealib.core.PositionSegment",
    "saealib.component.UnrecordedValue": "saealib.core.UnrecordedValue",
    "saealib.component.UnverifiedValue": "saealib.core.UnverifiedValue",
    "saealib.component.build_from_spec": "saealib.core.build_from_spec",
    "saealib.component.build_tree": "saealib.core.build_tree",
    "saealib.component.capture_configuration": "saealib.core.capture_configuration",
    "saealib.component.diagnostic_for": "saealib.core.diagnostic_for",
    "saealib.component.settable_parameters": "saealib.core.settable_parameters",
    "saealib.controllers": "saealib.controller",
    "saealib.controllers.Controller": "saealib.controller.Controller",
    "saealib.controllers.EpsilonSchedule": "saealib.controller.EpsilonSchedule",
    "saealib.controllers.FixedSchedule": "saealib.controller.FixedSchedule",
    "saealib.controllers.ParameterSchedule": "saealib.controller.ParameterSchedule",
    "saealib.controllers.SmoothedController": "saealib.controller.Smoothed",
    "saealib.controllers.StagnationController": "saealib.controller.Stagnation",
    "saealib.controllers.ThresholdController": "saealib.controller.Threshold",
    "saealib.crossover.CrossoverBLXAlpha": "saealib.crossover.BLXAlpha",
    "saealib.crossover.CrossoverCategorical": "saealib.crossover.Categorical",
    "saealib.crossover.CrossoverIntegerSBX": "saealib.crossover.IntegerSBX",
    "saealib.crossover.CrossoverOnePoint": "saealib.crossover.OnePoint",
    "saealib.crossover.CrossoverSBX": "saealib.crossover.SBX",
    "saealib.crossover.CrossoverTwoPoint": "saealib.crossover.TwoPoint",
    "saealib.crossover.CrossoverUniform": "saealib.crossover.Uniform",
    "saealib.crossover.DeapCrossover": "saealib.crossover.Deap",
    "saealib.crossover.OrderCrossover": "saealib.crossover.Order",
    "saealib.crossover.PostCrossover": "saealib.crossover.Post",
    "saealib.crossover.PymooCrossover": "saealib.crossover.Pymoo",
    "saealib.decomposition.DecompositionComparator": "saealib.comparator.Decomposition",
    "saealib.decomposition.PBIDecomposition": "saealib.decomposition.PBI",
    "saealib.decomposition.TchebycheffDecomposition": (
        "saealib.decomposition.Tchebycheff"
    ),
    "saealib.decomposition.WeightedSumDecomposition": (
        "saealib.decomposition.WeightedSum"
    ),
    "saealib.default_comparator": "saealib.comparator.default_comparator",
    "saealib.diagnostic_for": "saealib.core.diagnostic_for",
    "saealib.evaluators": "saealib.evaluator",
    "saealib.evaluators.AsyncEvaluator": "saealib.evaluator.Async",
    "saealib.evaluators.EvaluationAdapter": "saealib.evaluator.EvaluationAdapter",
    "saealib.evaluators.EvaluationErrorInfo": "saealib.evaluator.EvaluationErrorInfo",
    "saealib.evaluators.EvaluationHandle": "saealib.evaluator.EvaluationHandle",
    "saealib.evaluators.EvaluationLimits": "saealib.evaluator.EvaluationLimits",
    "saealib.evaluators.EvaluationQuery": "saealib.evaluator.EvaluationQuery",
    "saealib.evaluators.EvaluationRequest": "saealib.evaluator.EvaluationRequest",
    "saealib.evaluators.EvaluationResult": "saealib.evaluator.EvaluationResult",
    "saealib.evaluators.EvaluationStatus": "saealib.evaluator.EvaluationStatus",
    "saealib.evaluators.EvaluationUpdate": "saealib.evaluator.EvaluationUpdate",
    "saealib.evaluators.Evaluator": "saealib.evaluator.Evaluator",
    "saealib.evaluators.JoblibEvaluator": "saealib.evaluator.Joblib",
    "saealib.evaluators.PendingEvaluation": "saealib.evaluator.PendingEvaluation",
    "saealib.evaluators.SerialEvaluator": "saealib.evaluator.Serial",
    "saealib.execution.driving": "saealib.execution.optimizer",
    "saealib.execution.driving.Optimizer": "saealib.execution.optimizer.Optimizer",
    "saealib.execution.driving.Progress": "saealib.strategy.Progress",
    "saealib.execution.driving.Proposal": "saealib.strategy.Proposal",
    "saealib.execution.driving.ProposalResults": "saealib.strategy.ProposalResults",
    "saealib.execution.driving.StepStatus": "saealib.execution.step_status.StepStatus",
    "saealib.execution.position_problems": "saealib.core.position_problems",
    "saealib.execution.refuses_injected_rows": "saealib.core.refuses_injected_rows",
    "saealib.execution.same_evaluated_problem": "saealib.core.same_evaluated_problem",
    "saealib.execution.transition": "saealib.transition",
    "saealib.f_target": "saealib.termination.f_target",
    "saealib.feedback.MixedFeedback": "saealib.feedback.Mixed",
    "saealib.feedback.PredictedFeedback": "saealib.feedback.Predicted",
    "saealib.feedback.TrueOnlyFeedback": "saealib.feedback.TrueOnly",
    "saealib.identity": "saealib.core",
    "saealib.identity.CandidateIds": "saealib.core.CandidateIds",
    "saealib.identity.IDAllocator": "saealib.core.IDAllocator",
    "saealib.initializers": "saealib.initializer",
    "saealib.initializers.GenomeInitializer": "saealib.initializer.Genome",
    "saealib.initializers.Initializer": "saealib.initializer.Initializer",
    "saealib.initializers.LHSInitializer": "saealib.initializer.LHS",
    "saealib.initializers.RandomInitializer": "saealib.initializer.Random",
    "saealib.initializers.SobolInitializer": "saealib.initializer.Sobol",
    "saealib.initializers.base": "saealib.initializer.base",
    "saealib.initializers.initializer": "saealib.initializer.initializer",
    "saealib.max_fe": "saealib.termination.max_fe",
    "saealib.max_gen": "saealib.termination.max_gen",
    "saealib.max_steps": "saealib.termination.max_steps",
    "saealib.mutation.DeapMutation": "saealib.mutation.Deap",
    "saealib.mutation.MutationCategorical": "saealib.mutation.Categorical",
    "saealib.mutation.MutationGaussian": "saealib.mutation.Gaussian",
    "saealib.mutation.MutationIntegerUniform": "saealib.mutation.IntegerUniform",
    "saealib.mutation.MutationPolynomial": "saealib.mutation.Polynomial",
    "saealib.mutation.MutationUniform": "saealib.mutation.Uniform",
    "saealib.mutation.PostMutation": "saealib.mutation.Post",
    "saealib.mutation.PymooMutation": "saealib.mutation.Pymoo",
    "saealib.mutation.SequenceMutation": "saealib.mutation.Sequence",
    "saealib.mutation.SwapMutation": "saealib.mutation.Swap",
    "saealib.planning": "saealib.evaluation_planner",
    "saealib.planning.EvaluateAll": "saealib.evaluation_planner.EvaluateAll",
    "saealib.planning.EvaluationPlan": "saealib.evaluation_planner.EvaluationPlan",
    "saealib.planning.EvaluationPlanner": (
        "saealib.evaluation_planner.EvaluationPlanner"
    ),
    "saealib.planning.FidelityEvaluation": "saealib.evaluation_planner.Fidelity",
    "saealib.planning.FidelityPromotion": (
        "saealib.evaluation_planner.FidelityPromotion"
    ),
    "saealib.planning.RatioEvaluation": "saealib.evaluation_planner.Ratio",
    "saealib.planning.RepeatedEvaluation": "saealib.evaluation_planner.Repeated",
    "saealib.planning.ReplicateSummary": "saealib.evaluation_planner.ReplicateSummary",
    "saealib.planning.TopKEvaluation": "saealib.evaluation_planner.TopK",
    "saealib.planning.aggregate_replicates": (
        "saealib.evaluation_planner.aggregate_replicates"
    ),
    "saealib.planning.select_ratio": "saealib.evaluation_planner.select_ratio",
    "saealib.planning.select_top_k": "saealib.evaluation_planner.select_top_k",
    "saealib.population.ArchiveMixin": "saealib.core.ArchiveMixin",
    "saealib.population.ParetoMixin": "saealib.core.ParetoMixin",
    "saealib.position_problems": "saealib.core.position_problems",
    "saealib.problem.ProblemView": "saealib.core.ProblemView",
    "saealib.refuses_injected_rows": "saealib.core.refuses_injected_rows",
    "saealib.register_role": "saealib.component.register_role",
    "saealib.repair.GradientRepair": "saealib.repair.Gradient",
    "saealib.repair_candidates": "saealib.repair.repair_candidates",
    "saealib.role_method": "saealib.component.role_method",
    "saealib.roles_of": "saealib.component.roles_of",
    "saealib.same_evaluated_problem": "saealib.core.same_evaluated_problem",
    "saealib.select_ratio": "saealib.evaluation_planner.select_ratio",
    "saealib.select_top_k": "saealib.evaluation_planner.select_top_k",
    "saealib.selection": "saealib.parent_selection",
    "saealib.selection.DuplicateElimination": "saealib.algorithm.DuplicateElimination",
    "saealib.selection.LinearRankSelection": "saealib.parent_selection.LinearRank",
    "saealib.selection.ParentSelection": "saealib.parent_selection.ParentSelection",
    "saealib.selection.SequentialSelection": "saealib.parent_selection.Sequential",
    "saealib.selection.SurvivorSelection": (
        "saealib.survivor_selection.SurvivorSelection"
    ),
    "saealib.selection.TournamentSelection": "saealib.parent_selection.Tournament",
    "saealib.selection.TruncationSelection": "saealib.survivor_selection.Truncation",
    "saealib.selection.dedup": "saealib.algorithm.duplicate_elimination",
    "saealib.selection.selection": "saealib.parent_selection",
    "saealib.settable_parameters": "saealib.core.settable_parameters",
    "saealib.space.BoundsService": "saealib.core.BoundsService",
    "saealib.space.CloneService": "saealib.core.CloneService",
    "saealib.space.ComparisonService": "saealib.core.ComparisonService",
    "saealib.space.DenseNumericView": "saealib.core.DenseNumericView",
    "saealib.space.DerivedSamplingService": "saealib.core.DerivedSamplingService",
    "saealib.space.DerivedValidationService": "saealib.core.DerivedValidationService",
    "saealib.space.DistanceService": "saealib.core.DistanceService",
    "saealib.space.EquivalenceService": "saealib.core.EquivalenceService",
    "saealib.space.FingerprintService": "saealib.core.FingerprintService",
    "saealib.space.GenomeCodec": "saealib.core.GenomeCodec",
    "saealib.space.SamplingService": "saealib.core.SamplingService",
    "saealib.space.ServiceRegistry": "saealib.core.ServiceRegistry",
    "saealib.space.ValidationResult": "saealib.core.ValidationResult",
    "saealib.space.ValidationService": "saealib.core.ValidationService",
    "saealib.stalled": "saealib.termination.stalled",
    "saealib.strategies": "saealib.strategy",
    "saealib.strategies.DirectStrategy": "saealib.strategy.Direct",
    "saealib.strategies.GenerationBasedStrategy": "saealib.strategy.GenerationBased",
    "saealib.strategies.IndividualBasedStrategy": "saealib.strategy.IndividualBased",
    "saealib.strategies.OptimizationStrategy": "saealib.strategy.OptimizationStrategy",
    "saealib.strategies.PreSelectionStrategy": "saealib.strategy.PreSelection",
    "saealib.strategies.SteadyStateStrategy": "saealib.strategy.SteadyState",
    "saealib.strategies.base": "saealib.strategy.base",
    "saealib.strategies.direct": "saealib.strategy.direct",
    "saealib.strategies.gb": "saealib.strategy.gb",
    "saealib.strategies.ib": "saealib.strategy.ib",
    "saealib.strategies.ps": "saealib.strategy.ps",
    "saealib.surrogate.AccuracyBasedSurrogateSwitcher": (
        "saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher"
    ),
    "saealib.surrogate.AccuracyEvaluator": (
        "saealib.surrogate.accuracy_evaluator.AccuracyEvaluator"
    ),
    "saealib.surrogate.AllRows": "saealib.surrogate.rows.AllRows",
    "saealib.surrogate.ArchiveObjectiveSet": (
        "saealib.surrogate.training_set.ArchiveObjective"
    ),
    "saealib.surrogate.CompositeSurrogateManager": (
        "saealib.surrogate.manager.Composite"
    ),
    "saealib.surrogate.ConstraintObjectiveSet": (
        "saealib.surrogate.training_set.ConstraintObjective"
    ),
    "saealib.surrogate.CubicKernel": "saealib.surrogate.rbf_kernel.Cubic",
    "saealib.surrogate.Data": "saealib.surrogate.training_set.Data",
    "saealib.surrogate.FeasibilityClassificationSet": (
        "saealib.surrogate.training_set.FeasibilityClassification"
    ),
    "saealib.surrogate.FitScope": "saealib.surrogate.fit_scope.FitScope",
    "saealib.surrogate.GaussianKernel": "saealib.surrogate.rbf_kernel.Gaussian",
    "saealib.surrogate.GenCtrlSwitcher": "saealib.surrogate.switcher.GenCtrl",
    "saealib.surrogate.GlobalSurrogateManager": "saealib.surrogate.manager.Global",
    "saealib.surrogate.HeldOutAccuracyEvaluator": (
        "saealib.surrogate.accuracy_evaluator.HeldOut"
    ),
    "saealib.surrogate.KFoldAccuracyEvaluator": (
        "saealib.surrogate.accuracy_evaluator.KFold"
    ),
    "saealib.surrogate.KNNConstraintObjectiveSet": (
        "saealib.surrogate.training_set.KNNConstraintObjective"
    ),
    "saealib.surrogate.KNNObjectiveSet": "saealib.surrogate.training_set.KNNObjective",
    "saealib.surrogate.LOOAccuracyEvaluator": (
        "saealib.surrogate.accuracy_evaluator.LOO"
    ),
    "saealib.surrogate.LevelBasedSet": "saealib.surrogate.training_set.LevelBased",
    "saealib.surrogate.LinearKernel": "saealib.surrogate.rbf_kernel.Linear",
    "saealib.surrogate.LocalSurrogateManager": "saealib.surrogate.manager.Local",
    "saealib.surrogate.ManagerSwitcher": "saealib.surrogate.switcher.Manager",
    "saealib.surrogate.MaternKernel": "saealib.surrogate.rbf_kernel.Matern",
    "saealib.surrogate.MultiquadricKernel": "saealib.surrogate.rbf_kernel.Multiquadric",
    "saealib.surrogate.NearestRows": "saealib.surrogate.rows.Nearest",
    "saealib.surrogate.PairwiseComparisonSet": (
        "saealib.surrogate.training_set.PairwiseComparison"
    ),
    "saealib.surrogate.PairwiseSurrogateManager": "saealib.surrogate.manager.Pairwise",
    "saealib.surrogate.PerCandidate": "saealib.surrogate.fit_scope.PerCandidate",
    "saealib.surrogate.PerObjectiveSurrogate": "saealib.surrogate.PerObjective",
    "saealib.surrogate.PopulationRows": "saealib.surrogate.rows.PopulationRows",
    "saealib.surrogate.PostFitComparisonSurrogate": (
        "saealib.surrogate.PostFitComparison"
    ),
    "saealib.surrogate.PredictionChannel": "saealib.PredictedQuantity",
    "saealib.surrogate.PredictionTarget": (
        "saealib.surrogate.training_set.PredictionTarget"
    ),
    "saealib.surrogate.R2Score": "saealib.surrogate.metric.R2Score",
    "saealib.surrogate.RBFKernel": "saealib.surrogate.rbf_kernel.RBFKernel",
    "saealib.surrogate.RBFSurrogate": "saealib.surrogate.RBF",
    "saealib.surrogate.RMSE": "saealib.surrogate.metric.RMSE",
    "saealib.surrogate.ReferencePointComparisonSet": (
        "saealib.surrogate.training_set.ReferencePointComparison"
    ),
    "saealib.surrogate.RowSelector": "saealib.surrogate.rows.RowSelector",
    "saealib.surrogate.Shared": "saealib.surrogate.fit_scope.Shared",
    "saealib.surrogate.SingleSurrogateManager": "saealib.surrogate.manager.Single",
    "saealib.surrogate.SklearnGPRSurrogate": "saealib.surrogate.SklearnGPR",
    "saealib.surrogate.SklearnLGBMSurrogate": "saealib.surrogate.SklearnLGBM",
    "saealib.surrogate.SklearnNNSurrogate": "saealib.surrogate.SklearnNN",
    "saealib.surrogate.SklearnRFCClassificationSurrogate": (
        "saealib.surrogate.SklearnRFCClassification"
    ),
    "saealib.surrogate.SklearnRFRSurrogate": "saealib.surrogate.SklearnRFR",
    "saealib.surrogate.SklearnSVCClassificationSurrogate": (
        "saealib.surrogate.SklearnSVCClassification"
    ),
    "saealib.surrogate.SklearnSVMSurrogate": "saealib.surrogate.SklearnSVM",
    "saealib.surrogate.SklearnXGBSurrogate": "saealib.surrogate.SklearnXGB",
    "saealib.surrogate.SpearmanCorrelation": (
        "saealib.surrogate.metric.SpearmanCorrelation"
    ),
    "saealib.surrogate.StrategySwitcher": "saealib.surrogate.switcher.Strategy",
    "saealib.surrogate.SurrogateAccuracy": "saealib.SurrogateAccuracy",
    "saealib.surrogate.SurrogateAccuracyMetric": (
        "saealib.surrogate.metric.SurrogateAccuracyMetric"
    ),
    "saealib.surrogate.SurrogateManager": "saealib.surrogate.manager.SurrogateManager",
    "saealib.surrogate.ThinPlateSplineKernel": (
        "saealib.surrogate.rbf_kernel.ThinPlateSpline"
    ),
    "saealib.surrogate.TopKBipartitionSet": (
        "saealib.surrogate.training_set.TopKBipartition"
    ),
    "saealib.surrogate.TorchSurrogate": "saealib.surrogate.Torch",
    "saealib.surrogate.TrainingData": "saealib.TrainingData",
    "saealib.surrogate.TrainingSet": "saealib.surrogate.training_set.TrainingSet",
    "saealib.surrogate.accuracy": "saealib.surrogate.accuracy_evaluator",
    "saealib.surrogate.learning": "saealib.surrogate",
    "saealib.surrogate.product_combine": "saealib.product_combine",
    "saealib.surrogate.rank_weighted_combine": "saealib.rank_weighted_combine",
    "saealib.surrogate.rbf_kernels": "saealib.surrogate.rbf_kernel",
    "saealib.surrogate.single": "saealib.surrogate.manager",
    "saealib.surrogate.switching": "saealib.surrogate.switcher",
    "saealib.transforms": "saealib.transform",
    "saealib.transforms.BoundsScaling": "saealib.transform.BoundsScaling",
    "saealib.transforms.LogTransform": "saealib.transform.Log",
    "saealib.transforms.RangeScaling": "saealib.transform.RangeScaling",
    "saealib.transforms.Scaling": "saealib.transform.Scaling",
    "saealib.transforms.StandardScaling": "saealib.transform.StandardScaling",
    "saealib.transforms.Transform": "saealib.transform.Transform",
    "saealib.updates": "saealib.component.updates",
}


_LITERAL_PREFIX = "literal:"
_IMPORT_FINDER_MARK = "_saealib_name_migration_finder"


def _replacement_for(name: str) -> str | None:
    if not name:
        return None
    key = name if name.startswith("saealib.") else f"saealib.{name}"
    mapped = _OLD_TO_NEW.get(key)
    if mapped is not None:
        return mapped
    if name.startswith("saealib."):
        parts = name.split(".")
        for split in range(len(parts) - 1, 1, -1):
            prefix = ".".join(parts[:split])
            mapped_prefix = _OLD_TO_NEW.get(prefix)
            if mapped_prefix is None or mapped_prefix.startswith(_LITERAL_PREFIX):
                continue
            suffix = ".".join(parts[split:])
            return f"{mapped_prefix}.{suffix}" if suffix else mapped_prefix
    return None


def _migrated_path(name: str) -> str | None:
    """Return the current public path for an earlier name, or ``None``."""
    mapped = _replacement_for(name)
    if mapped is None or mapped.startswith(_LITERAL_PREFIX):
        return None
    return mapped


def _migration_message(old: str, replacement: str) -> str:
    if replacement.startswith(_LITERAL_PREFIX):
        value = replacement.removeprefix(_LITERAL_PREFIX)
        return f"{old!r} was removed; use the string literal {value!r} instead."
    targets = [replacement]
    prefix = f"{old}."
    for key, value in _OLD_TO_NEW.items():
        if not key.startswith(prefix) or "." in key[len(prefix) :]:
            continue
        if value.startswith(_LITERAL_PREFIX) or value in targets:
            continue
        targets.append(value)
    if len(targets) == 1:
        return f"{old!r} is no longer available; use {replacement!r} instead."
    choices = ", ".join(repr(target) for target in targets)
    return f"{old!r} is no longer available; use one of {choices} instead."


def _missing_attribute(module_name: str, name: str) -> AttributeError:
    old = f"{module_name}.{name}"
    replacement = _replacement_for(old)
    if replacement is not None:
        return AttributeError(_migration_message(old, replacement))
    return AttributeError(f"module {module_name!r} has no attribute {name!r}")


class _NameMigrationFinder:
    """Report the current location when a retired module path is looked up."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        if not fullname.startswith("saealib."):
            return None
        replacement = _replacement_for(fullname)
        if replacement is None:
            return None
        raise ImportError(_migration_message(fullname, replacement))


def _install_import_finder() -> None:
    if any(getattr(finder, _IMPORT_FINDER_MARK, False) for finder in sys.meta_path):
        return
    finder = _NameMigrationFinder()
    setattr(finder, _IMPORT_FINDER_MARK, True)
    sys.meta_path.append(finder)


def _current_registry_name(name: str) -> str:
    """Return the current registry or dotted name for an earlier name."""
    mapped = _migrated_path(name)
    if mapped is None:
        return name
    from saealib.registry import _BUILTIN_REGISTRY

    relative = mapped.removeprefix("saealib.")
    if relative in _BUILTIN_REGISTRY:
        return relative
    return mapped


def _current_callable_path(name: str) -> str:
    mapped = _migrated_path(name)
    return name if mapped is None else mapped


def _current_class_name(name: str) -> str:
    mapped = _migrated_path(name)
    return name if mapped is None else mapped.rpartition(".")[2]


def _is_unknown(node: Any) -> bool:
    return (
        isinstance(node, Mapping)
        and set(node) == {"unknown"}
        and isinstance(node["unknown"], str)
    )


def _is_component_spec(node: Any) -> bool:
    return (
        isinstance(node, Mapping)
        and isinstance(node.get("type"), str)
        and set(node) <= {"type", "params", "_registry_stage_metadata"}
    )


def _is_literal_wrapper(node: Any) -> bool:
    return (
        isinstance(node, Mapping)
        and set(node) == {"type", "value"}
        and node["type"] == "$literal"
        and isinstance(node["value"], Mapping)
    )


def _convert_unknown(node: Mapping[str, Any]) -> Mapping[str, Any]:
    name = node["unknown"]
    new_name = _current_class_name(name)
    if new_name == name:
        return node
    return {"unknown": new_name}


def _convert_mapping_values(node: Mapping[Any, Any]) -> dict[Any, Any]:
    return {key: _convert_value(value) for key, value in node.items()}


def _moved_key(key: Any) -> Any:
    if not isinstance(key, str):
        return key
    mapped = _OLD_TO_NEW.get(key)
    if mapped is not None and not mapped.startswith("saealib."):
        return mapped
    return key


def _convert_params(params: Any) -> Any:
    if isinstance(params, Mapping):
        renamed = {}
        for key, value in params.items():
            moved = _moved_key(key)
            if moved != key and moved not in params:
                renamed[moved] = _convert_value(value)
            elif key == moved:
                renamed[key] = _convert_value(value)
        return renamed
    if isinstance(params, list):
        return [_convert_value(value) for value in params]
    if isinstance(params, tuple):
        return tuple(_convert_value(value) for value in params)
    return params


def _convert_component_spec(node: Mapping[str, Any]) -> dict[str, Any]:
    if _is_literal_wrapper(node):
        return {
            "type": "$literal",
            "value": _convert_mapping_values(node["value"]),
        }
    if "callable" in node and "type" not in node:
        callable_name = node["callable"]
        if not isinstance(callable_name, str):
            return _convert_mapping_values(node)
        converted = dict(node)
        converted["callable"] = _current_callable_path(callable_name)
        return converted
    if isinstance(node.get("type"), str):
        converted = {}
        for key, value in node.items():
            if key == "type":
                converted[key] = _current_registry_name(value)
            elif key == "params":
                converted[key] = _convert_params(value)
            else:
                converted[key] = value
        return converted
    return _convert_mapping_values(node)


def _convert_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        if _is_unknown(value):
            return _convert_unknown(value)
        if _is_literal_wrapper(value):
            return _convert_component_spec(value)
        if "type" in value and isinstance(value["type"], str):
            return _convert_component_spec(value)
        if "callable" in value and "type" not in value:
            return _convert_component_spec(value)
        return _convert_mapping_values(value)
    if isinstance(value, list):
        return [_convert_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_convert_value(item) for item in value)
    return value


def _convert_component_value(value: Any) -> Any:
    if isinstance(value, str):
        return _current_registry_name(value)
    return _convert_value(value)


def _default_strategy_spec() -> dict[str, Any]:
    from saealib._defaults._builtin import ga_rbf_ib

    return copy.deepcopy(ga_rbf_ib()["strategy"])


def _nested_from_flat_keys(
    flat: Mapping[str, Any],
    nested: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Map flat component keys into one nested strategy mapping."""
    merged = dict(nested or {})
    children = {
        key: flat[key]
        for key in _FLAT_CHILD_KEYS
        if key in flat and flat[key] is not None
    }
    if "termination" in flat:
        merged["termination"] = flat["termination"]
    strategy = merged.get("strategy")
    if isinstance(strategy, str):
        strategy = {"type": strategy, "params": {}}
    existing_children: dict[str, Any] = {}
    if isinstance(strategy, Mapping) and not _is_unknown(strategy):
        params = strategy.get("params")
        if isinstance(params, Mapping):
            for key in _FLAT_CHILD_KEYS:
                if key in params:
                    existing_children[key] = params[key]
    if "strategy" in flat and flat["strategy"] is not None:
        replacement = flat["strategy"]
        if isinstance(replacement, str):
            replacement = {"type": replacement, "params": {}}
        if isinstance(replacement, Mapping) and not _is_unknown(replacement):
            if "params" in replacement and not isinstance(
                replacement["params"], Mapping
            ):
                if existing_children or children:
                    raise ValidationError(
                        "Cannot add flat component keys to a positional strategy "
                        "specification."
                    )
            else:
                params = dict(replacement.get("params", {}))
                for key, value in existing_children.items():
                    if params.get(key) is None:
                        params[key] = value
                replacement = {**replacement, "params": params}
        strategy = replacement
    elif strategy is None and (children or existing_children):
        strategy = _default_strategy_spec()
    if isinstance(strategy, Mapping) and not _is_unknown(strategy):
        if "params" in strategy and not isinstance(strategy["params"], Mapping):
            if children:
                raise ValidationError(
                    "Cannot add flat component keys to a positional strategy "
                    "specification."
                )
        else:
            params = dict(strategy.get("params", {}))
            params.update(children)
            strategy = {**strategy, "params": params}
    elif children:
        raise ValidationError(
            "Cannot place flat component keys under a strategy that is not a "
            "component specification."
        )
    if strategy is not None:
        merged["strategy"] = strategy
    for key in _PASSTHROUGH_TOP_LEVEL_KEYS:
        if key in flat and flat[key] is not None:
            merged[key] = flat[key]
    return merged


def _convert_document_body(data: Mapping[str, Any]) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for key, value in data.items():
        if key == "schema_version":
            continue
        if key == "optimizer":
            converted[key] = _convert_component_value(value)
        elif key in _PRESET_TOP_LEVEL_KEYS:
            if key == "shared":
                converted[key] = value
            else:
                converted[key] = _convert_component_value(value)
        else:
            converted[key] = value
    return converted


def _converted_preset_document(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return a saved preset in the current form with current names."""
    data = dict(document)
    version = data.get("schema_version", 1)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValidationError(f"Unsupported preset schema_version: {version!r}.")
    if version == 1:
        renamed: dict[str, Any] = {}
        for key, value in data.items():
            moved = _moved_key(key)
            if moved != key and moved not in data:
                renamed[moved] = value
            elif key == moved:
                renamed[key] = value
        data = renamed
        unknown = set(data) - _FLAT_PRESET_KEYS
        if unknown:
            raise ValidationError(
                f"Unknown preset key(s): {sorted(unknown)}. Allowed keys: "
                f"{sorted(_FLAT_PRESET_KEYS)}."
            )
        flat = {key: value for key, value in data.items() if key != "schema_version"}
        nested = _nested_from_flat_keys(flat)
        converted: dict[str, Any] = {}
        for key, value in nested.items():
            if key == "shared":
                converted[key] = value
            else:
                converted[key] = _convert_component_value(value)
        return {"schema_version": PRESET_SCHEMA_VERSION, **converted}
    if version in (2, 3, 4):
        return {
            "schema_version": PRESET_SCHEMA_VERSION,
            **_convert_document_body(data),
        }
    raise ValidationError(f"Unsupported preset schema_version: {version!r}.")
