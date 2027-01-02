"""Names from earlier releases and saved preset document conversion.

Importing a retired path, importing a retired name with ``from``, and reading a
retired attribute each raise an error naming the current location. Looking up a
retired path with ``importlib.util.find_spec`` raises the same informative
``ModuleNotFoundError``; lookups for other modules are left to the normal import
system.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import wraps
from typing import Any, NamedTuple, NoReturn, TypeVar, cast

from saealib.exceptions import ConfigurationError, ValidationError

PRESET_SCHEMA_VERSION = 4


class _Rename(NamedTuple):
    replacement: str
    uses: frozenset[str]


_MEMBER_RENAMES: dict[str, dict[str, _Rename]] = {
    "feedback_builder": {
        "strategy": _Rename(
            "feedback",
            frozenset({"read", "write", "declare", "keyword", "parameter"}),
        ),
        "optimizer": _Rename(
            "Optimizer(problem, strategy=...(... feedback=...)) or "
            "runtime.request(ReplaceComponent('strategy.feedback', ...))",
            frozenset({"read", "write"}),
        ),
        "saved_document": _Rename("feedback", frozenset({"key"})),
    },
    "history_channels": {
        "record_option": _Rename("record", frozenset({"read", "keyword"})),
        "optimizer": _Rename(
            "Optimizer.create_runtime(record=...) or minimize(..., record=...)",
            frozenset({"read", "write"}),
        ),
        "saved_document": _Rename("record", frozenset({"key"})),
    },
    "algorithm": {
        "optimizer": _Rename(
            "Optimizer(problem, algorithm=...) or "
            "runtime.request(ReplaceComponent('strategy.algorithm', ...))",
            frozenset({"read", "write"}),
        ),
    },
    "evaluation_planner": {
        "optimizer": _Rename(
            "Optimizer(problem, strategy=...(... evaluation_planner=...)) or "
            "runtime.request(ReplaceComponent('strategy.evaluation_planner', ...))",
            frozenset({"read", "write"}),
        ),
    },
    "acquisition": {
        "optimizer": _Rename(
            "Optimizer(problem, acquisition=...) or "
            "runtime.request(ReplaceComponent('strategy.acquisition', ...))",
            frozenset({"read", "write"}),
        ),
    },
    "surrogate_manager": {
        "optimizer": _Rename(
            "Optimizer(problem, surrogate=...) or "
            "runtime.request(ReplaceComponent('strategy.surrogate_manager', ...))",
            frozenset({"read", "write"}),
        ),
    },
    "surrogate": {
        "optimizer": _Rename(
            "Optimizer(problem, surrogate=...) or "
            "runtime.request(ReplaceComponent('strategy.surrogate_manager', ...))",
            frozenset({"read", "write"}),
        ),
    },
    "evaluator": {
        "optimizer": _Rename(
            "Optimizer.create_runtime(evaluator=...) or minimize(..., evaluator=...)",
            frozenset({"read", "write"}),
        ),
    },
    "async_evaluation_scheduler": {
        "optimizer": _Rename(
            "Optimizer.create_runtime(evaluator=evaluator.Async(...)) with "
            "strategy.SteadyState",
            frozenset({"read", "write"}),
        ),
    },
    "cbmanager": {
        "optimizer": _Rename(
            "runtime.callbacks (register handlers on Runtime.callbacks)",
            frozenset({"read", "write"}),
        ),
    },
    "instance_name": {
        "optimizer": _Rename(
            "remove instance_name; a run has no instance name",
            frozenset({"read", "write"}),
        ),
    },
    "channels": {
        "acquisition": _Rename(
            "quantities",
            frozenset({"read", "write", "declare", "keyword", "parameter"}),
        ),
        "surrogate_prediction": _Rename(
            "quantities", frozenset({"read", "write", "keyword"})
        ),
        "history": _Rename("tables", frozenset({"keyword"})),
    },
    "channel": {
        "acquisition": _Rename(
            "accepts and quantities",
            frozenset({"read", "write", "declare", "keyword", "parameter"}),
        ),
        "history": _Rename("table", frozenset({"read", "keyword"})),
    },
    "select_channel": {
        "surrogate_prediction": _Rename("select_quantity", frozenset({"read"})),
    },
    "reads_targets": {
        "acquisition": _Rename(
            "quantities",
            frozenset({"read", "write", "declare", "keyword", "parameter"}),
        ),
    },
    "reads_max_fe": {
        "component": _Rename(
            "reads = ('progress.max_fe',)",
            frozenset({"read", "write", "declare"}),
        ),
    },
    "reads_shared": {
        "component": _Rename(
            "reads = ('shared.<name>',)",
            frozenset({"read", "write", "declare"}),
        ),
    },
    "writes_shared": {
        "component": _Rename(
            "writes = ('shared.<name>',)",
            frozenset({"read", "write", "declare"}),
        ),
    },
    "comparator": {
        "problem": _Rename(
            "use Optimizer(problem, comparator=...)",
            frozenset({"read", "write", "keyword", "parameter"}),
        ),
    },
    "eps_cv": {
        "problem": _Rename(
            "use comparator.constraint_rule.FeasibilityFirst(eps_cv=...) in the "
            "comparator rule of Optimizer(problem, comparator=...), or register "
            "controller.EpsilonSchedule with Runtime.add_controller()",
            frozenset({"read", "write", "keyword", "parameter"}),
        ),
        "comparator": _Rename(
            "comparator.constraint_rule.FeasibilityFirst(eps_cv=...), or "
            "controller.EpsilonSchedule with Runtime.add_controller()",
            frozenset({"read", "write"}),
        ),
    },
    "eps_obj": {
        "problem": _Rename(
            "use Optimizer(problem, comparator=...) with eps_obj=... on the comparator",
            frozenset({"read", "write", "keyword", "parameter"}),
        ),
    },
    "handler": {
        "problem": _Rename(
            "use Optimizer(problem, repair=..., violation_aggregator=..., "
            "comparator=...) and register controller.EpsilonSchedule with "
            "Runtime.add_controller() for a moving relaxation",
            frozenset({"read", "write", "keyword", "parameter"}),
        ),
    },
    "cv_aggregator": {
        "problem": _Rename(
            "use Optimizer(problem, violation_aggregator=...) with "
            "fn(violations, x, g) or problem.ViolationAggregator",
            frozenset({"keyword", "parameter"}),
        ),
    },
    "fidelity": {
        "problem": _Rename(
            "fidelity is not accepted; pass one objective function and use "
            "evaluation_planner.EvaluationPlan for evaluation requests",
            frozenset({"keyword", "parameter"}),
        ),
    },
}


_RENAMED_MEMBER_NAMES = frozenset(_MEMBER_RENAMES)

# Names whose retired use is checked only on the class that declares it, not on
# inherited attributes supplied by unrelated base classes.
_OWN_BODY_DECLARATION_NAMES = frozenset({"channel", "reads_targets"})


def _member_renames_for(scope: str, use: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for old, scopes in _MEMBER_RENAMES.items():
        rename = scopes.get(scope)
        if rename is not None and use in rename.uses:
            found[old] = rename.replacement
    return found


def _old_member_name(scope: str, use: str) -> str:
    names = _member_renames_for(scope, use)
    if len(names) != 1:
        raise RuntimeError(f"expected one renamed member for {scope!r}/{use!r}")
    return next(iter(names))


_FEEDBACK_BUILDER_KEY = _old_member_name("strategy", "keyword")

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
_FLAT_SCHEMA_CHILD_KEYS = (*_FLAT_CHILD_KEYS, _FEEDBACK_BUILDER_KEY)
_FLAT_PRESET_KEYS = frozenset(
    {
        "schema_version",
        "strategy",
        "termination",
        *_PASSTHROUGH_TOP_LEVEL_KEYS,
        *_FLAT_CHILD_KEYS,
    }
)
_FLAT_SCHEMA_PRESET_KEYS = _FLAT_PRESET_KEYS | {_FEEDBACK_BUILDER_KEY}
_FEEDBACK_PARAMETER_COMPONENTS = frozenset(
    {
        "strategy.Direct",
        "strategy.GenerationBased",
        "strategy.IndividualBased",
        "strategy.PreSelection",
        "strategy.SteadyState",
    }
)
_NESTED_PRESET_KEYS = frozenset(
    {"schema_version", "optimizer", *_PRESET_TOP_LEVEL_KEYS}
)
_OLD_TO_NEW: dict[str, str] = {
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
    "saealib.algorithms.deap_algorithm": "saealib.algorithm.DeapGenerateUpdate",
    "saealib.algorithms.ga": "saealib.algorithm.GA",
    "saealib.algorithms.genome_ga": "saealib.algorithm.GenomeGA",
    "saealib.algorithms.pso": "saealib.algorithm.PSO",
    "saealib.algorithms.pymoo_algorithm": "saealib.algorithm.Pymoo",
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
    "saealib.initializers.initializer": "saealib.initializer",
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
    "saealib.selection.dedup": "saealib.algorithm.DuplicateElimination",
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
    "saealib.strategies.direct": "saealib.strategy",
    "saealib.strategies.gb": "saealib.strategy",
    "saealib.strategies.ib": "saealib.strategy",
    "saealib.strategies.ps": "saealib.strategy",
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
    "saealib.acquisition.archive_based": "saealib.acquisition",
    "saealib.acquisition.archive_based.InverseDensityAcquisition": (
        "saealib.acquisition.InverseDensity"
    ),
    "saealib.acquisition.archive_based.MaximinDistanceAcquisition": (
        "saealib.acquisition.MaximinDistance"
    ),
    "saealib.acquisition.archive_based.NoveltyAcquisition": (
        "saealib.acquisition.Novelty"
    ),
    "saealib.acquisition.base.CompositeAcquisition": ("saealib.acquisition.Composite"),
    "saealib.acquisition.batch": ("saealib.acquisition.BatchExpectedImprovement"),
    "saealib.acquisition.batch.BatchExpectedImprovement": (
        "saealib.acquisition.BatchExpectedImprovement"
    ),
    "saealib.acquisition.ehvi": "saealib.acquisition.EHVI",
    "saealib.acquisition.ehvi.EHVIAcquisition": "saealib.acquisition.EHVI",
    "saealib.acquisition.ei": "saealib.acquisition.ExpectedImprovement",
    "saealib.acquisition.ei.ExpectedImprovement": (
        "saealib.acquisition.ExpectedImprovement"
    ),
    "saealib.acquisition.lcb": "saealib.acquisition",
    "saealib.acquisition.lcb.LowerConfidenceBound": (
        "saealib.acquisition.LowerConfidenceBound"
    ),
    "saealib.acquisition.lcb.gp_ucb_beta_schedule": (
        "saealib.acquisition.gp_ucb_beta_schedule"
    ),
    "saealib.acquisition.mean": "saealib.acquisition",
    "saealib.acquisition.mean.CORSDistance": ("saealib.acquisition.CORSDistance"),
    "saealib.acquisition.mean.CORSReference": ("saealib.acquisition.CORSReference"),
    "saealib.acquisition.mean.MeanPrediction": ("saealib.acquisition.MeanPrediction"),
    "saealib.acquisition.parego": "saealib.acquisition.ParEGO",
    "saealib.acquisition.parego.ParEGOAcquisition": ("saealib.acquisition.ParEGO"),
    "saealib.acquisition.pof": "saealib.acquisition",
    "saealib.acquisition.pof.ProbabilityOfFeasibility": (
        "saealib.acquisition.ProbabilityOfFeasibility"
    ),
    "saealib.acquisition.pof.ProductOfFeasibility": (
        "saealib.acquisition.ProductOfFeasibility"
    ),
    "saealib.acquisition.smsego": "saealib.acquisition.SMSEGO",
    "saealib.acquisition.smsego.SMSEGOAcquisition": ("saealib.acquisition.SMSEGO"),
    "saealib.acquisition.uncertainty": "saealib.acquisition.MaxUncertainty",
    "saealib.acquisition.uncertainty.MaxUncertainty": (
        "saealib.acquisition.MaxUncertainty"
    ),
    "saealib.acquisition.winrate": "saealib.acquisition.WinRate",
    "saealib.acquisition.winrate.WinRateAcquisition": ("saealib.acquisition.WinRate"),
    "saealib.algorithms.base.Algorithm": "saealib.algorithm.Algorithm",
    "saealib.algorithms.deap_algorithm.DeapGenerateUpdateAlgorithm": (
        "saealib.algorithm.DeapGenerateUpdate"
    ),
    "saealib.algorithms.ga.GA": "saealib.algorithm.GA",
    "saealib.algorithms.genome_ga.GenomeGA": "saealib.algorithm.GenomeGA",
    "saealib.algorithms.pso.PSO": "saealib.algorithm.PSO",
    "saealib.algorithms.pymoo_algorithm.PymooAlgorithm": ("saealib.algorithm.Pymoo"),
    "saealib.benchmarks.dtlz": "saealib.benchmarks",
    "saealib.benchmarks.dtlz.dtlz1": "saealib.benchmarks.dtlz1",
    "saealib.benchmarks.dtlz.dtlz2": "saealib.benchmarks.dtlz2",
    "saealib.benchmarks.dtlz.dtlz3": "saealib.benchmarks.dtlz3",
    "saealib.benchmarks.dtlz.dtlz4": "saealib.benchmarks.dtlz4",
    "saealib.benchmarks.dtlz.dtlz5": "saealib.benchmarks.dtlz5",
    "saealib.benchmarks.dtlz.dtlz6": "saealib.benchmarks.dtlz6",
    "saealib.benchmarks.dtlz.dtlz7": "saealib.benchmarks.dtlz7",
    "saealib.benchmarks.singleobj": "saealib.benchmarks",
    "saealib.benchmarks.singleobj.ackley": "saealib.benchmarks.ackley",
    "saealib.benchmarks.singleobj.rastrigin": "saealib.benchmarks.rastrigin",
    "saealib.benchmarks.singleobj.rosenbrock": "saealib.benchmarks.rosenbrock",
    "saealib.benchmarks.singleobj.sphere": "saealib.benchmarks.sphere",
    "saealib.benchmarks.zdt": "saealib.benchmarks",
    "saealib.benchmarks.zdt.zdt1": "saealib.benchmarks.zdt1",
    "saealib.benchmarks.zdt.zdt2": "saealib.benchmarks.zdt2",
    "saealib.benchmarks.zdt.zdt3": "saealib.benchmarks.zdt3",
    "saealib.benchmarks.zdt.zdt4": "saealib.benchmarks.zdt4",
    "saealib.benchmarks.zdt.zdt5": "saealib.benchmarks.zdt5",
    "saealib.benchmarks.zdt.zdt6": "saealib.benchmarks.zdt6",
    "saealib.callback.events": "saealib.callback",
    "saealib.callback.events.AcquisitionEndEvent": ("saealib.AcquisitionEndEvent"),
    "saealib.callback.events.AcquisitionStartEvent": ("saealib.AcquisitionStartEvent"),
    "saealib.callback.events.ConfigurationChange": ("saealib.ConfigurationChange"),
    "saealib.callback.events.ConfigurationCommittedEvent": (
        "saealib.ConfigurationCommittedEvent"
    ),
    "saealib.callback.events.Event": "saealib.Event",
    "saealib.callback.events.GenerationEndEvent": "saealib.GenerationEndEvent",
    "saealib.callback.events.GenerationStartEvent": ("saealib.GenerationStartEvent"),
    "saealib.callback.events.InitialEvaluationEndEvent": (
        "saealib.InitialEvaluationEndEvent"
    ),
    "saealib.callback.events.InitialEvaluationStartEvent": (
        "saealib.InitialEvaluationStartEvent"
    ),
    "saealib.callback.events.PostAskEvent": "saealib.PostAskEvent",
    "saealib.callback.events.PostCrossoverEvent": "saealib.PostCrossoverEvent",
    "saealib.callback.events.PostEvaluationEvent": ("saealib.PostEvaluationEvent"),
    "saealib.callback.events.PostEvaluationRequestEvent": (
        "saealib.PostEvaluationRequestEvent"
    ),
    "saealib.callback.events.PostMutationEvent": "saealib.PostMutationEvent",
    "saealib.callback.events.PostSurrogateFitEvent": ("saealib.PostSurrogateFitEvent"),
    "saealib.callback.events.RunEndEvent": "saealib.RunEndEvent",
    "saealib.callback.events.RunStartEvent": "saealib.RunStartEvent",
    "saealib.callback.events.SurrogateEndEvent": "saealib.SurrogateEndEvent",
    "saealib.callback.events.SurrogateStartEvent": ("saealib.SurrogateStartEvent"),
    "saealib.callback.handlers": "saealib.callback",
    "saealib.callback.handlers.logging_generation": (
        "saealib.callback.logging_generation"
    ),
    "saealib.callback.handlers.logging_generation_hv": (
        "saealib.callback.logging_generation_hv"
    ),
    "saealib.callback.manager": "saealib.callback.CallbackManager",
    "saealib.callback.manager.CallbackManager": "saealib.CallbackManager",
    "saealib.comparators.comparators.Comparator": ("saealib.comparator.Comparator"),
    "saealib.comparators.comparators.EpsilonDominanceComparator": (
        "saealib.comparator.EpsilonDominance"
    ),
    "saealib.comparators.comparators.HypervolumeComparator": (
        "saealib.comparator.Hypervolume"
    ),
    "saealib.comparators.comparators.NSGA2Comparator": ("saealib.comparator.NSGA2"),
    "saealib.comparators.comparators.NSGA3Comparator": ("saealib.comparator.NSGA3"),
    "saealib.comparators.comparators.ParetoComparator": ("saealib.comparator.Pareto"),
    "saealib.comparators.comparators.RNSGA2Comparator": ("saealib.comparator.RNSGA2"),
    "saealib.comparators.comparators.SPEA2Comparator": ("saealib.comparator.SPEA2"),
    "saealib.comparators.comparators.SingleObjectiveComparator": (
        "saealib.comparator.SingleObjective"
    ),
    "saealib.comparators.comparators.WeightedSumComparator": (
        "saealib.comparator.WeightedSum"
    ),
    "saealib.comparators.comparators.default_comparator": (
        "saealib.comparator.default_comparator"
    ),
    "saealib.comparators.dominance.Dominator": (
        "saealib.comparator.dominator.Dominator"
    ),
    "saealib.comparators.dominance.EpsilonDominator": (
        "saealib.comparator.dominator.Epsilon"
    ),
    "saealib.comparators.dominance.ParetoDominator": (
        "saealib.comparator.dominator.Pareto"
    ),
    "saealib.comparators.nds.NonDominatedSorter": "saealib.NonDominatedSorter",
    "saealib.comparators.nds.crowding_distance": "saealib.crowding_distance",
    "saealib.comparators.nds.crowding_distance_all_fronts": (
        "saealib.crowding_distance_all_fronts"
    ),
    "saealib.comparators.nds.dda_non_dominated_sort": (
        "saealib.dda_non_dominated_sort"
    ),
    "saealib.comparators.nds.non_dominated_sort": "saealib.non_dominated_sort",
    "saealib.comparators.nds.spea2_fitness": "saealib.spea2_fitness",
    "saealib.comparators.rules.ConstraintRule": (
        "saealib.comparator.constraint_rule.ConstraintRule"
    ),
    "saealib.comparators.rules.FeasibilityFirst": (
        "saealib.comparator.constraint_rule.FeasibilityFirst"
    ),
    "saealib.comparators.rules.Penalty": ("saealib.comparator.constraint_rule.Penalty"),
    "saealib.comparators.rules.StochasticRanking": (
        "saealib.comparator.constraint_rule.StochasticRanking"
    ),
    "saealib.crossover.crossover": "saealib.crossover",
    "saealib.crossover.crossover.Crossover": "saealib.crossover.Crossover",
    "saealib.crossover.crossover.CrossoverBLXAlpha": ("saealib.crossover.BLXAlpha"),
    "saealib.crossover.crossover.CrossoverCategorical": (
        "saealib.crossover.Categorical"
    ),
    "saealib.crossover.crossover.CrossoverIntegerSBX": ("saealib.crossover.IntegerSBX"),
    "saealib.crossover.crossover.CrossoverOnePoint": ("saealib.crossover.OnePoint"),
    "saealib.crossover.crossover.CrossoverSBX": "saealib.crossover.SBX",
    "saealib.crossover.crossover.CrossoverTwoPoint": ("saealib.crossover.TwoPoint"),
    "saealib.crossover.crossover.CrossoverUniform": ("saealib.crossover.Uniform"),
    "saealib.crossover.crossover.PostCrossover": "saealib.crossover.Post",
    "saealib.crossover.deap_crossover": "saealib.crossover.Deap",
    "saealib.crossover.deap_crossover.DeapCrossover": "saealib.crossover.Deap",
    "saealib.crossover.order": "saealib.crossover.Order",
    "saealib.crossover.order.OrderCrossover": "saealib.crossover.Order",
    "saealib.crossover.pymoo_crossover": "saealib.crossover.Pymoo",
    "saealib.crossover.pymoo_crossover.PymooCrossover": ("saealib.crossover.Pymoo"),
    "saealib.evaluators.request_origin_kind": ("saealib.evaluator.request_origin_kind"),
    "saealib.execution.transition.Chain": "saealib.transition.Chain",
    "saealib.execution.transition.EvaluateRequest": ("saealib.transition.EvaluateRows"),
    "saealib.execution.transition.EvaluationOutcome": (
        "saealib.transition.EvaluatedRows"
    ),
    "saealib.execution.transition.StagedColumns": ("saealib.transition.StagedColumns"),
    "saealib.execution.transition.Transition": "saealib.transition.Transition",
    "saealib.execution.transition.TransitionContext": (
        "saealib.transition.TransitionContext"
    ),
    "saealib.execution.transition.chain": "saealib.transition.chain",
    "saealib.indicators.weight_vectors": ("saealib.indicators.uniform_weight_vectors"),
    "saealib.indicators.weight_vectors.uniform_weight_vectors": (
        "saealib.indicators.uniform_weight_vectors"
    ),
    "saealib.initializers.base.Initializer": "saealib.initializer.Initializer",
    "saealib.initializers.initializer.GenomeInitializer": (
        "saealib.initializer.Genome"
    ),
    "saealib.initializers.initializer.LHSInitializer": ("saealib.initializer.LHS"),
    "saealib.initializers.initializer.RandomInitializer": (
        "saealib.initializer.Random"
    ),
    "saealib.initializers.initializer.SobolInitializer": ("saealib.initializer.Sobol"),
    "saealib.mutation.deap_mutation": "saealib.mutation.Deap",
    "saealib.mutation.deap_mutation.DeapMutation": "saealib.mutation.Deap",
    "saealib.mutation.mutation": "saealib.mutation",
    "saealib.mutation.mutation.Mutation": "saealib.mutation.Mutation",
    "saealib.mutation.mutation.MutationCategorical": ("saealib.mutation.Categorical"),
    "saealib.mutation.mutation.MutationGaussian": "saealib.mutation.Gaussian",
    "saealib.mutation.mutation.MutationIntegerUniform": (
        "saealib.mutation.IntegerUniform"
    ),
    "saealib.mutation.mutation.MutationPolynomial": ("saealib.mutation.Polynomial"),
    "saealib.mutation.mutation.MutationUniform": "saealib.mutation.Uniform",
    "saealib.mutation.mutation.PostMutation": "saealib.mutation.Post",
    "saealib.mutation.pymoo_mutation": "saealib.mutation.Pymoo",
    "saealib.mutation.pymoo_mutation.PymooMutation": "saealib.mutation.Pymoo",
    "saealib.mutation.representation": "saealib.mutation",
    "saealib.mutation.representation.SequenceMutation": ("saealib.mutation.Sequence"),
    "saealib.mutation.representation.SwapMutation": "saealib.mutation.Swap",
    "saealib.population.archive": "saealib.population",
    "saealib.population.archive.Archive": "saealib.Archive",
    "saealib.population.archive.ArchiveMixin": "saealib.core.ArchiveMixin",
    "saealib.population.archive.ParetoArchive": "saealib.ParetoArchive",
    "saealib.population.archive.ParetoMixin": "saealib.core.ParetoMixin",
    "saealib.population.population": "saealib.population",
    "saealib.population.population.Individual": "saealib.Individual",
    "saealib.population.population.Population": "saealib.Population",
    "saealib.population.population.PopulationAttribute": (
        "saealib.PopulationAttribute"
    ),
    "saealib.population.population.bind_property": ("saealib.population.bind_property"),
    "saealib.population.population.bind_property_array": (
        "saealib.population.bind_property_array"
    ),
    "saealib.problem.problem": "saealib.Problem",
    "saealib.problem.problem.Problem": "saealib.Problem",
    "saealib.problem.pymoo_problem": "saealib.PymooProblem",
    "saealib.problem.pymoo_problem.PymooProblem": "saealib.PymooProblem",
    "saealib.problem.view": "saealib.core.ProblemView",
    "saealib.problem.view.ProblemView": "saealib.core.ProblemView",
    "saealib.repair.repair": "saealib.repair",
    "saealib.repair.repair.BoundReflect": "saealib.repair.BoundReflect",
    "saealib.repair.repair.BoundReinit": "saealib.repair.BoundReinit",
    "saealib.repair.repair.GradientRepair": "saealib.repair.Gradient",
    "saealib.repair.repair.Repair": "saealib.repair.Repair",
    "saealib.repair.repair.repair_candidates": ("saealib.repair.repair_candidates"),
    "saealib.repair.repair.repair_clipping": "saealib.repair.repair_clipping",
    "saealib.selection.dedup.DuplicateElimination": (
        "saealib.algorithm.DuplicateElimination"
    ),
    "saealib.selection.selection.LinearRankSelection": (
        "saealib.parent_selection.LinearRank"
    ),
    "saealib.selection.selection.ParentSelection": (
        "saealib.parent_selection.ParentSelection"
    ),
    "saealib.selection.selection.SequentialSelection": (
        "saealib.parent_selection.Sequential"
    ),
    "saealib.selection.selection.SurvivorSelection": (
        "saealib.survivor_selection.SurvivorSelection"
    ),
    "saealib.selection.selection.TournamentSelection": (
        "saealib.parent_selection.Tournament"
    ),
    "saealib.selection.selection.TruncationSelection": (
        "saealib.survivor_selection.Truncation"
    ),
    "saealib.space.object_space": "saealib.space.ObjectSpace",
    "saealib.space.object_space.ObjectSpace": "saealib.space.ObjectSpace",
    "saealib.space.permutation": "saealib.space.PermutationSpace",
    "saealib.space.permutation.PermutationSpace": ("saealib.space.PermutationSpace"),
    "saealib.space.sequence": "saealib.space.SequenceSpace",
    "saealib.space.sequence.SequenceSpace": "saealib.space.SequenceSpace",
    "saealib.space.services": "saealib.core",
    "saealib.space.services.BoundsService": "saealib.core.BoundsService",
    "saealib.space.services.CloneService": "saealib.core.CloneService",
    "saealib.space.services.ComparisonService": ("saealib.core.ComparisonService"),
    "saealib.space.services.DenseNumericView": "saealib.core.DenseNumericView",
    "saealib.space.services.DistanceService": "saealib.core.DistanceService",
    "saealib.space.services.EquivalenceService": ("saealib.core.EquivalenceService"),
    "saealib.space.services.FeatureEncoder": "saealib.space.FeatureEncoder",
    "saealib.space.services.FingerprintService": ("saealib.core.FingerprintService"),
    "saealib.space.services.GenomeCodec": "saealib.core.GenomeCodec",
    "saealib.space.services.SamplingService": "saealib.core.SamplingService",
    "saealib.space.services.ValidationService": ("saealib.core.ValidationService"),
    "saealib.space.space": "saealib.space",
    "saealib.space.space.DerivedSamplingService": (
        "saealib.core.DerivedSamplingService"
    ),
    "saealib.space.space.DerivedValidationService": (
        "saealib.core.DerivedValidationService"
    ),
    "saealib.space.space.SearchSpace": "saealib.space.SearchSpace",
    "saealib.space.space.ServiceRegistry": "saealib.core.ServiceRegistry",
    "saealib.space.space.ValidationResult": "saealib.core.ValidationResult",
    "saealib.space.vector": "saealib.space.VectorSpace",
    "saealib.space.vector.VectorSpace": "saealib.space.VectorSpace",
    "saealib.strategies.base.OptimizationStrategy": (
        "saealib.strategy.OptimizationStrategy"
    ),
    "saealib.strategies.direct.DirectStrategy": "saealib.strategy.Direct",
    "saealib.strategies.direct.SteadyStateStrategy": ("saealib.strategy.SteadyState"),
    "saealib.strategies.gb.GenerationBasedStrategy": (
        "saealib.strategy.GenerationBased"
    ),
    "saealib.strategies.ib.IndividualBasedStrategy": (
        "saealib.strategy.IndividualBased"
    ),
    "saealib.strategies.ps.PreSelectionStrategy": ("saealib.strategy.PreSelection"),
    "saealib.surrogate.accuracy.AccuracyEvaluator": (
        "saealib.surrogate.accuracy_evaluator.AccuracyEvaluator"
    ),
    "saealib.surrogate.accuracy.HeldOutAccuracyEvaluator": (
        "saealib.surrogate.accuracy_evaluator.HeldOut"
    ),
    "saealib.surrogate.accuracy.KFoldAccuracyEvaluator": (
        "saealib.surrogate.accuracy_evaluator.KFold"
    ),
    "saealib.surrogate.accuracy.LOOAccuracyEvaluator": (
        "saealib.surrogate.accuracy_evaluator.LOO"
    ),
    "saealib.surrogate.accuracy.R2Score": "saealib.surrogate.metric.R2Score",
    "saealib.surrogate.accuracy.RMSE": "saealib.surrogate.metric.RMSE",
    "saealib.surrogate.accuracy.SpearmanCorrelation": (
        "saealib.surrogate.metric.SpearmanCorrelation"
    ),
    "saealib.surrogate.accuracy.SurrogateAccuracy": ("saealib.SurrogateAccuracy"),
    "saealib.surrogate.accuracy.SurrogateAccuracyMetric": (
        "saealib.surrogate.metric.SurrogateAccuracyMetric"
    ),
    "saealib.surrogate.base.PostFitComparisonSurrogate": (
        "saealib.surrogate.PostFitComparison"
    ),
    "saealib.surrogate.learning.AllRows": "saealib.surrogate.rows.AllRows",
    "saealib.surrogate.learning.Data": "saealib.surrogate.training_set.Data",
    "saealib.surrogate.learning.F": "saealib.surrogate.training_set.F",
    "saealib.surrogate.learning.FitScope": ("saealib.surrogate.fit_scope.FitScope"),
    "saealib.surrogate.learning.G": "saealib.surrogate.training_set.G",
    "saealib.surrogate.learning.NearestRows": "saealib.surrogate.rows.Nearest",
    "saealib.surrogate.learning.PerCandidate": (
        "saealib.surrogate.fit_scope.PerCandidate"
    ),
    "saealib.surrogate.learning.PopulationRows": (
        "saealib.surrogate.rows.PopulationRows"
    ),
    "saealib.surrogate.learning.PredictionTarget": (
        "saealib.surrogate.training_set.PredictionTarget"
    ),
    "saealib.surrogate.learning.RowSelector": ("saealib.surrogate.rows.RowSelector"),
    "saealib.surrogate.learning.Shared": "saealib.surrogate.fit_scope.Shared",
    "saealib.surrogate.manager.CompositeSurrogateManager": (
        "saealib.surrogate.manager.Composite"
    ),
    "saealib.surrogate.manager.GlobalSurrogateManager": (
        "saealib.surrogate.manager.Global"
    ),
    "saealib.surrogate.manager.LocalSurrogateManager": (
        "saealib.surrogate.manager.Local"
    ),
    "saealib.surrogate.manager.PairwiseSurrogateManager": (
        "saealib.surrogate.manager.Pairwise"
    ),
    "saealib.surrogate.per_objective": "saealib.surrogate.PerObjective",
    "saealib.surrogate.per_objective.PerObjectiveSurrogate": (
        "saealib.surrogate.PerObjective"
    ),
    "saealib.surrogate.prediction": "saealib.surrogate",
    "saealib.surrogate.prediction.PredictionChannel": ("saealib.PredictedQuantity"),
    "saealib.surrogate.prediction.SurrogatePrediction": ("saealib.SurrogatePrediction"),
    "saealib.surrogate.rbf": "saealib.surrogate.RBF",
    "saealib.surrogate.rbf.RBFSurrogate": "saealib.surrogate.RBF",
    "saealib.surrogate.rbf_kernels.CubicKernel": ("saealib.surrogate.rbf_kernel.Cubic"),
    "saealib.surrogate.rbf_kernels.GaussianKernel": (
        "saealib.surrogate.rbf_kernel.Gaussian"
    ),
    "saealib.surrogate.rbf_kernels.LinearKernel": (
        "saealib.surrogate.rbf_kernel.Linear"
    ),
    "saealib.surrogate.rbf_kernels.MaternKernel": (
        "saealib.surrogate.rbf_kernel.Matern"
    ),
    "saealib.surrogate.rbf_kernels.MultiquadricKernel": (
        "saealib.surrogate.rbf_kernel.Multiquadric"
    ),
    "saealib.surrogate.rbf_kernels.RBFKernel": (
        "saealib.surrogate.rbf_kernel.RBFKernel"
    ),
    "saealib.surrogate.rbf_kernels.ThinPlateSplineKernel": (
        "saealib.surrogate.rbf_kernel.ThinPlateSpline"
    ),
    "saealib.surrogate.single.SingleSurrogateManager": (
        "saealib.surrogate.manager.Single"
    ),
    "saealib.surrogate.sklearn_surrogate": "saealib.surrogate",
    "saealib.surrogate.sklearn_surrogate.SklearnClassificationSurrogate": (
        "saealib.surrogate.SklearnClassificationSurrogate"
    ),
    "saealib.surrogate.sklearn_surrogate.SklearnGPRSurrogate": (
        "saealib.surrogate.SklearnGPR"
    ),
    "saealib.surrogate.sklearn_surrogate.SklearnLGBMSurrogate": (
        "saealib.surrogate.SklearnLGBM"
    ),
    "saealib.surrogate.sklearn_surrogate.SklearnNNSurrogate": (
        "saealib.surrogate.SklearnNN"
    ),
    "saealib.surrogate.sklearn_surrogate.SklearnRFCClassificationSurrogate": (
        "saealib.surrogate.SklearnRFCClassification"
    ),
    "saealib.surrogate.sklearn_surrogate.SklearnRFRSurrogate": (
        "saealib.surrogate.SklearnRFR"
    ),
    "saealib.surrogate.sklearn_surrogate.SklearnSVCClassificationSurrogate": (
        "saealib.surrogate.SklearnSVCClassification"
    ),
    "saealib.surrogate.sklearn_surrogate.SklearnSVMSurrogate": (
        "saealib.surrogate.SklearnSVM"
    ),
    "saealib.surrogate.sklearn_surrogate.SklearnSurrogate": (
        "saealib.surrogate.SklearnSurrogate"
    ),
    "saealib.surrogate.sklearn_surrogate.SklearnXGBSurrogate": (
        "saealib.surrogate.SklearnXGB"
    ),
    "saealib.surrogate.switching.AccuracyBasedSurrogateSwitcher": (
        "saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher"
    ),
    "saealib.surrogate.switching.GenCtrlSwitcher": (
        "saealib.surrogate.switcher.GenCtrl"
    ),
    "saealib.surrogate.switching.ManagerSwitcher": (
        "saealib.surrogate.switcher.Manager"
    ),
    "saealib.surrogate.switching.StrategySwitcher": (
        "saealib.surrogate.switcher.Strategy"
    ),
    "saealib.surrogate.torch_surrogate": "saealib.surrogate",
    "saealib.surrogate.torch_surrogate.TorchSurrogate": ("saealib.surrogate.Torch"),
    "saealib.surrogate.training_set.ArchiveObjectiveSet": (
        "saealib.surrogate.training_set.ArchiveObjective"
    ),
    "saealib.surrogate.training_set.ConstraintObjectiveSet": (
        "saealib.surrogate.training_set.ConstraintObjective"
    ),
    "saealib.surrogate.training_set.FeasibilityClassificationSet": (
        "saealib.surrogate.training_set.FeasibilityClassification"
    ),
    "saealib.surrogate.training_set.KNNConstraintObjectiveSet": (
        "saealib.surrogate.training_set.KNNConstraintObjective"
    ),
    "saealib.surrogate.training_set.KNNObjectiveSet": (
        "saealib.surrogate.training_set.KNNObjective"
    ),
    "saealib.surrogate.training_set.LevelBasedSet": (
        "saealib.surrogate.training_set.LevelBased"
    ),
    "saealib.surrogate.training_set.PairwiseComparisonSet": (
        "saealib.surrogate.training_set.PairwiseComparison"
    ),
    "saealib.surrogate.training_set.ReferencePointComparisonSet": (
        "saealib.surrogate.training_set.ReferencePointComparison"
    ),
    "saealib.surrogate.training_set.TopKBipartitionSet": (
        "saealib.surrogate.training_set.TopKBipartition"
    ),
    "saealib.execution.evaluator": "saealib.evaluator",
    "saealib.execution.initializer": "saealib.initializer",
    "saealib.operators": "saealib.crossover",
    "saealib.policies": "saealib.evaluation_planner",
    "saealib.execution.evaluator.AsyncEvaluator": "saealib.evaluator.Async",
    "saealib.execution.evaluator.EvaluationAdapter": (
        "saealib.evaluator.EvaluationAdapter"
    ),
    "saealib.execution.evaluator.EvaluationErrorInfo": (
        "saealib.evaluator.EvaluationErrorInfo"
    ),
    "saealib.execution.evaluator.EvaluationHandle": (
        "saealib.evaluator.EvaluationHandle"
    ),
    "saealib.execution.evaluator.EvaluationQuery": (
        "saealib.evaluator.EvaluationQuery"
    ),
    "saealib.execution.evaluator.EvaluationRequest": (
        "saealib.evaluator.EvaluationRequest"
    ),
    "saealib.execution.evaluator.EvaluationResult": (
        "saealib.evaluator.EvaluationResult"
    ),
    "saealib.execution.evaluator.EvaluationStatus": (
        "saealib.evaluator.EvaluationStatus"
    ),
    "saealib.execution.evaluator.EvaluationUpdate": (
        "saealib.evaluator.EvaluationUpdate"
    ),
    "saealib.execution.evaluator.Evaluator": "saealib.evaluator.Evaluator",
    "saealib.execution.evaluator.JoblibEvaluator": "saealib.evaluator.Joblib",
    "saealib.execution.evaluator.PendingEvaluation": (
        "saealib.evaluator.PendingEvaluation"
    ),
    "saealib.execution.evaluator.SerialEvaluator": "saealib.evaluator.Serial",
    "saealib.execution.initializer.GenomeInitializer": "saealib.initializer.Genome",
    "saealib.execution.initializer.Initializer": "saealib.initializer.Initializer",
    "saealib.execution.initializer.LHSInitializer": "saealib.initializer.LHS",
    "saealib.execution.initializer.RandomInitializer": "saealib.initializer.Random",
    "saealib.execution.initializer.SobolInitializer": "saealib.initializer.Sobol",
    "saealib.operators.crossover.Crossover": "saealib.crossover.Crossover",
    "saealib.operators.crossover.CrossoverBLXAlpha": "saealib.crossover.BLXAlpha",
    "saealib.operators.crossover.CrossoverCategorical": (
        "saealib.crossover.Categorical"
    ),
    "saealib.operators.crossover.CrossoverIntegerSBX": ("saealib.crossover.IntegerSBX"),
    "saealib.operators.crossover.CrossoverOnePoint": "saealib.crossover.OnePoint",
    "saealib.operators.crossover.CrossoverSBX": "saealib.crossover.SBX",
    "saealib.operators.crossover.CrossoverTwoPoint": "saealib.crossover.TwoPoint",
    "saealib.operators.crossover.CrossoverUniform": "saealib.crossover.Uniform",
    "saealib.operators.deap_crossover.DeapCrossover": "saealib.crossover.Deap",
    "saealib.operators.deap_mutation.DeapMutation": "saealib.mutation.Deap",
    "saealib.operators.dedup.DuplicateElimination": (
        "saealib.algorithm.DuplicateElimination"
    ),
    "saealib.operators.mutation.Mutation": "saealib.mutation.Mutation",
    "saealib.operators.mutation.MutationCategorical": "saealib.mutation.Categorical",
    "saealib.operators.mutation.MutationGaussian": "saealib.mutation.Gaussian",
    "saealib.operators.mutation.MutationIntegerUniform": (
        "saealib.mutation.IntegerUniform"
    ),
    "saealib.operators.mutation.MutationPolynomial": "saealib.mutation.Polynomial",
    "saealib.operators.mutation.MutationUniform": "saealib.mutation.Uniform",
    "saealib.operators.pymoo_crossover.PymooCrossover": "saealib.crossover.Pymoo",
    "saealib.operators.pymoo_mutation.PymooMutation": "saealib.mutation.Pymoo",
    "saealib.operators.representation.OrderCrossover": "saealib.crossover.Order",
    "saealib.operators.representation.SequenceMutation": "saealib.mutation.Sequence",
    "saealib.operators.representation.SwapMutation": "saealib.mutation.Swap",
    "saealib.operators.selection.LinearRankSelection": (
        "saealib.parent_selection.LinearRank"
    ),
    "saealib.operators.selection.ParentSelection": (
        "saealib.parent_selection.ParentSelection"
    ),
    "saealib.operators.selection.SequentialSelection": (
        "saealib.parent_selection.Sequential"
    ),
    "saealib.operators.selection.SurvivorSelection": (
        "saealib.survivor_selection.SurvivorSelection"
    ),
    "saealib.operators.selection.TournamentSelection": (
        "saealib.parent_selection.Tournament"
    ),
    "saealib.operators.selection.TruncationSelection": (
        "saealib.survivor_selection.Truncation"
    ),
    "saealib.policies.evaluation.EvaluateAll": "saealib.evaluation_planner.EvaluateAll",
    "saealib.policies.evaluation.EvaluationPlan": (
        "saealib.evaluation_planner.EvaluationPlan"
    ),
    "saealib.policies.evaluation.EvaluationPlanner": (
        "saealib.evaluation_planner.EvaluationPlanner"
    ),
    "saealib.policies.evaluation.FidelityEvaluation": (
        "saealib.evaluation_planner.Fidelity"
    ),
    "saealib.policies.evaluation.FidelityPromotion": (
        "saealib.evaluation_planner.FidelityPromotion"
    ),
    "saealib.policies.evaluation.RatioEvaluation": ("saealib.evaluation_planner.Ratio"),
    "saealib.policies.evaluation.RepeatedEvaluation": (
        "saealib.evaluation_planner.Repeated"
    ),
    "saealib.policies.evaluation.ReplicateSummary": (
        "saealib.evaluation_planner.ReplicateSummary"
    ),
    "saealib.policies.evaluation.TopKEvaluation": "saealib.evaluation_planner.TopK",
    "saealib.policies.feedback.ComparatorWorstFallback": (
        "saealib.feedback.ComparatorWorstFallback"
    ),
    "saealib.policies.feedback.FeedbackBuilder": "saealib.feedback.FeedbackBuilder",
    "saealib.policies.feedback.MixedFeedback": "saealib.feedback.Mixed",
    "saealib.policies.feedback.NoFeedback": "saealib.feedback.NoFeedback",
    "saealib.policies.feedback.PredictedFeedback": "saealib.feedback.Predicted",
    "saealib.policies.feedback.TrueOnlyFeedback": "saealib.feedback.TrueOnly",
}

_OLD_REGISTERED_NAMES = frozenset(
    {
        "AllRows",
        "BatchExpectedImprovement",
        "BoundReflect",
        "BoundReinit",
        "BoundsScaling",
        "CORSDistance",
        "ComparatorWorstFallback",
        "CrossoverBLXAlpha",
        "CubicKernel",
        "DirectStrategy",
        "EvaluateAll",
        "F",
        "FidelityEvaluation",
        "FidelityPromotion",
        "G",
        "GA",
        "GaussianKernel",
        "GenerationBasedStrategy",
        "GradientRepair",
        "IndividualBasedStrategy",
        "Islands",
        "KNNObjectiveSet",
        "LinearKernel",
        "LocalSurrogateManager",
        "LogTransform",
        "MaternKernel",
        "MeanPrediction",
        "MixedFeedback",
        "MultiquadricKernel",
        "MutationUniform",
        "NearestRows",
        "NoFeedback",
        "Optimizer",
        "OrderCrossover",
        "PSO",
        "PerCandidate",
        "PopulationRows",
        "PreSelectionStrategy",
        "PredictedFeedback",
        "RBFSurrogate",
        "RangeScaling",
        "RatioEvaluation",
        "RepeatedEvaluation",
        "SequenceMutation",
        "SequentialSelection",
        "Shared",
        "SingleSurrogateManager",
        "StandardScaling",
        "SteadyStateStrategy",
        "SwapMutation",
        "Termination",
        "ThinPlateSplineKernel",
        "TopKEvaluation",
        "TrueOnlyFeedback",
        "TruncationSelection",
        "ViolationAggregator",
        "WinRateAcquisition",
        "f_target",
        "max_fe",
        "max_gen",
        "max_steps",
        "stalled",
    }
)

_NO_LONGER_PUBLIC = frozenset(
    {
        "saealib.comparator.spea2_truncation_order",
        "saealib.comparators.nds.spea2_truncation_order",
        "saealib.space.Contained",
        "saealib.space.Fixed",
        "saealib.space.ParameterSpec",
        "saealib.space.Product",
        "saealib.space.REPRESENTATION_KINDS",
        "saealib.space.RepresentationKind",
        "saealib.space.RepresentationSpec",
        "saealib.space.SCHEMA_CONFLICT_REASONS",
        "saealib.space.SCHEMA_VARIABLES",
        "saealib.space.SchemaBinding",
        "saealib.space.SchemaConstraint",
        "saealib.space.ServiceDescriptor",
        "saealib.space.Substitution",
        "saealib.space.UnificationResult",
        "saealib.space.Var",
        "saealib.space.encode_features",
        "saealib.space.is_set_like",
        "saealib.space.representation",
        "saealib.space.representation.Contained",
        "saealib.space.representation.Fixed",
        "saealib.space.representation.ParameterSpec",
        "saealib.space.representation.Product",
        "saealib.space.representation.REPRESENTATION_KINDS",
        "saealib.space.representation.RepresentationKind",
        "saealib.space.representation.RepresentationSpec",
        "saealib.space.representation.SCHEMA_CONFLICT_REASONS",
        "saealib.space.representation.SCHEMA_VARIABLES",
        "saealib.space.representation.SchemaBinding",
        "saealib.space.representation.SchemaConstraint",
        "saealib.space.representation.Substitution",
        "saealib.space.representation.UnificationResult",
        "saealib.space.representation.Var",
        "saealib.space.representation.is_set_like",
        "saealib.space.representation.unify_bindings",
        "saealib.space.representation.unify_representation_specs",
        "saealib.space.services.ServiceDescriptor",
        "saealib.space.space.encode_features",
        "saealib.space.unify_bindings",
        "saealib.space.unify_representation_specs",
    }
)

_LITERAL_PREFIX = "literal:"
_IMPORT_FINDER_MARK = "_saealib_name_migration_finder"


_COMPONENT_MEMBER_SCOPES = frozenset({"component", "strategy", "acquisition"})


def _component_member_scopes(cls: type) -> tuple[str, ...]:
    scopes = ["component"]
    for base in cls.__mro__:
        scope = base.__dict__.get("_saealib_member_scope")
        if isinstance(scope, str):
            if scope != "component":
                scopes.append(scope)
            break
    return tuple(scopes)


def _creation_member_scopes(
    bases: tuple[type, ...], namespace: Mapping[str, Any]
) -> tuple[str, ...]:
    declared = namespace.get("_saealib_member_scope")
    if isinstance(declared, str):
        if declared == "component":
            return ("component",)
        return ("component", declared)
    for base in bases:
        scopes = _component_member_scopes(base)
        if len(scopes) > 1:
            return scopes
    return ("component",)


def _member_replacement(scopes: Sequence[str], name: str, use: str) -> str | None:
    entries = _MEMBER_RENAMES.get(name)
    if entries is None:
        return None
    for scope in scopes:
        rename = entries.get(scope)
        if rename is not None and use in rename.uses:
            return rename.replacement
    return None


def _check_member(
    scope_or_target: str | tuple[str, ...] | type | object,
    name: str,
    use: str,
    *,
    owner: str | None = None,
) -> None:
    if name not in _MEMBER_RENAMES:
        return
    if isinstance(scope_or_target, str):
        scopes: tuple[str, ...] = (scope_or_target,)
    elif isinstance(scope_or_target, tuple):
        scopes = scope_or_target
    else:
        cls = (
            scope_or_target
            if isinstance(scope_or_target, type)
            else type(scope_or_target)
        )
        scopes = _component_member_scopes(cls)
    replacement = _member_replacement(scopes, name, use)
    if replacement is None:
        return
    if owner is None:
        if isinstance(scope_or_target, str):
            owner = scope_or_target
        elif isinstance(scope_or_target, tuple):
            owner = "object"
        else:
            from saealib._component_names import _component_name

            owner = _component_name(scope_or_target)
    if scopes == ("problem",):
        if use == "read":
            raise AttributeError(f"{owner} has no attribute {name!r}; {replacement}")
        raise ValidationError(
            f"Problem({name}=...) was removed in 0.2.0; {replacement}."
        )
    if use == "read":
        raise AttributeError(
            f"{owner} has no attribute {name!r}; use {replacement!r} instead"
        )
    if use == "keyword":
        raise TypeError(
            f"{owner}() got an unexpected keyword argument {name!r}; "
            f"use {replacement!r} instead"
        )
    if use == "parameter":
        raise ValidationError(
            f"{owner} does not take the parameter {name!r}; use {replacement!r} instead"
        )
    if use == "declare":
        raise ConfigurationError(
            f"{owner} declares the retired attribute {name!r}; "
            f"use {replacement!r} instead",
            code="unknown_declared_value",
        )
    if use == "write":
        raise ConfigurationError(
            f"{owner} cannot assign the retired attribute {name!r}; "
            f"use {replacement!r} instead",
            code="unknown_declared_value",
        )
    raise ConfigurationError(
        f"{owner} cannot use the retired member {name!r}; use {replacement!r} instead",
        code="unknown_declared_value",
    )


def _check_declared_members(
    scopes: Sequence[str], names: Iterable[str], *, owner: str
) -> None:
    for name in names:
        _check_member(scopes, name, "declare", owner=owner)


class _RetiredMember:
    """A non-working data descriptor for a retired member name."""

    __slots__ = ("_name", "_scope")

    def __init__(self, name: str, scope: str) -> None:
        self._name = name
        self._scope = scope

    def _raise(self, target: Any, cls: type, use: str) -> None:
        if self._scope in _COMPONENT_MEMBER_SCOPES:
            scopes = _component_member_scopes(cls)
        else:
            scopes = (self._scope,)
        replacement = _member_replacement(scopes, self._name, use)
        if replacement is None:
            if use == "read":
                raise AttributeError(
                    f"'{cls.__name__}' object has no attribute {self._name!r}"
                )
            raise AttributeError(
                f"{cls.__name__} attribute {self._name!r} cannot be changed"
            )
        if self._scope in _COMPONENT_MEMBER_SCOPES:
            _check_member(target, self._name, use)
        else:
            _check_member(self._scope, self._name, use, owner=cls.__name__)

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        cls = type(instance) if instance is not None else owner
        if cls is None:
            return self
        target = cls if instance is None else instance
        self._raise(target, cls, "read")
        raise AttributeError(f"'{cls.__name__}' object has no attribute {self._name!r}")

    def __set__(self, instance: Any, value: Any) -> None:
        del value
        self._raise(instance, type(instance), "write")

    def __delete__(self, instance: Any) -> None:
        self._raise(instance, type(instance), "write")


def _retired_member_descriptors(scope: str) -> dict[str, _RetiredMember]:
    descriptors: dict[str, _RetiredMember] = {}
    for name, scopes in _MEMBER_RENAMES.items():
        rename = scopes.get(scope)
        if rename is None or "read" not in rename.uses:
            continue
        descriptors[name] = _RetiredMember(name, scope)
    return descriptors


def _install_retired_member_descriptors(cls: type, scope: str) -> None:
    for name, descriptor in _retired_member_descriptors(scope).items():
        if name in cls.__dict__:
            continue
        type.__setattr__(cls, name, descriptor)


def _retired_member_names(cls: type) -> set[str]:
    hidden: set[str] = set()
    seen: set[str] = set()
    for base in cls.__mro__:
        for name, value in base.__dict__.items():
            if name in seen:
                continue
            seen.add(name)
            if isinstance(value, _RetiredMember):
                hidden.add(name)
    return hidden


def _visible_instance_dir(instance: Any) -> list[str]:
    hidden = _retired_member_names(type(instance))
    return sorted(name for name in object.__dir__(instance) if name not in hidden)


def _visible_class_dir(cls: type) -> list[str]:
    hidden = _retired_member_names(cls)
    return sorted(name for name in type.__dir__(cls) if name not in hidden)


def _check_inherited_declarations(cls: type) -> None:
    from saealib._component_names import _component_name

    owner = _component_name(cls)
    for old in _MEMBER_RENAMES:
        bases = (cls,) if old in _OWN_BODY_DECLARATION_NAMES else cls.__mro__
        for base in bases:
            if old not in base.__dict__:
                continue
            if isinstance(base.__dict__[old], _RetiredMember):
                continue
            _check_member(cls, old, "declare", owner=owner)
            break


_Function = TypeVar("_Function", bound=Callable[..., Any])


def _wrap_keyword_member_check(
    function: _Function, *, scope: str, owner: str
) -> _Function:
    @wraps(function)
    def checked(*args: Any, **kwargs: Any) -> Any:
        for name in kwargs:
            if name in _RENAMED_MEMBER_NAMES:
                _check_member(scope, name, "keyword", owner=owner)
        return function(*args, **kwargs)

    return cast(_Function, checked)


def _missing_history_table_error(columns: Mapping[str, Any]) -> NoReturn:
    for name in columns:
        if name in _RENAMED_MEMBER_NAMES:
            _check_member("history", name, "keyword", owner="History.append")
    raise TypeError("History.append() missing 1 required positional argument: 'table'")


def _old_registered_replacement(name: str) -> str | None:
    if name not in _OLD_REGISTERED_NAMES:
        return None
    return _OLD_TO_NEW.get(f"saealib.{name}")


def _old_registered_guidance(name: str) -> str | None:
    replacement = _old_registered_replacement(name)
    if replacement is None:
        return None
    relative = replacement.removeprefix("saealib.")
    return f"use {relative!r} (or {replacement!r}) instead"


def _retired_descendant_names(old: str) -> list[str]:
    prefix = f"{old}."
    names = {
        key[len(prefix) :].rsplit(".", 1)[-1]
        for key in _NO_LONGER_PUBLIC
        if key.startswith(prefix)
    }
    return sorted(names)


def _no_longer_public_message(old: str) -> str:
    names = _retired_descendant_names(old)
    if not names:
        return f"{old!r} is no longer public."
    listed = ", ".join(repr(name) for name in names)
    return f"{old!r} is no longer public. These names are no longer public: {listed}."


def _replacement_for(name: str) -> str | None:
    if not name or name in _NO_LONGER_PUBLIC:
        return None
    if not name.startswith("saealib."):
        return _old_registered_replacement(name)
    mapped = _OLD_TO_NEW.get(name)
    if mapped is not None:
        return mapped
    parts = name.split(".")
    for split in range(len(parts) - 1, 1, -1):
        prefix = ".".join(parts[:split])
        mapped_prefix = _OLD_TO_NEW.get(prefix)
        if mapped_prefix is None or mapped_prefix.startswith(_LITERAL_PREFIX):
            continue
        suffix = ".".join(parts[split:])
        if suffix and suffix.split(".")[0].startswith("_"):
            return f"{mapped_prefix}.{suffix}"
    return None


def _migrated_path(name: str) -> str | None:
    """Return the current public path for an earlier name, or ``None``."""
    mapped = _replacement_for(name)
    if mapped is None or mapped.startswith(_LITERAL_PREFIX):
        return None
    return mapped


def _migration_message(old: str, replacement: str) -> str:
    if old in _NO_LONGER_PUBLIC:
        return _no_longer_public_message(old)
    if replacement.startswith(_LITERAL_PREFIX):
        value = replacement.removeprefix(_LITERAL_PREFIX)
        message = f"{old!r} was removed; use the string literal {value!r} instead."
    else:
        targets = [replacement]
        prefix = f"{old}."
        for key, value in _OLD_TO_NEW.items():
            if not key.startswith(prefix):
                continue
            if value.startswith(_LITERAL_PREFIX) or value in targets:
                continue
            targets.append(value)
        if len(targets) == 1:
            message = f"{old!r} is no longer available; use {replacement!r} instead."
        else:
            choices = ", ".join(repr(target) for target in targets)
            message = f"{old!r} is no longer available; use one of {choices} instead."
    names = _retired_descendant_names(old)
    if names:
        listed = ", ".join(repr(name) for name in names)
        message = f"{message} These names are no longer public: {listed}."
    return message


def _missing_attribute(module_name: str, name: str) -> AttributeError:
    old = f"{module_name}.{name}"
    if old in _NO_LONGER_PUBLIC:
        return AttributeError(_no_longer_public_message(old))
    replacement = _replacement_for(old)
    if replacement is not None:
        return AttributeError(_migration_message(old, replacement))
    return AttributeError(f"module {module_name!r} has no attribute {name!r}")


class _NameMigrationFinder:
    """Report the current location when a retired module path is looked up."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        if not fullname.startswith("saealib."):
            return None
        if fullname in _NO_LONGER_PUBLIC:
            raise ModuleNotFoundError(_no_longer_public_message(fullname))
        replacement = _replacement_for(fullname)
        if replacement is None:
            return None
        raise ModuleNotFoundError(_migration_message(fullname, replacement))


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
    mapped = _member_renames_for("saved_document", "key").get(key)
    return key if mapped is None else mapped


def _uses_feedback_parameter(component_type: Any) -> bool:
    if not isinstance(component_type, str):
        return False
    current = _current_registry_name(component_type)
    return current.removeprefix("saealib.") in _FEEDBACK_PARAMETER_COMPONENTS


def _convert_params(params: Any, component_type: Any) -> Any:
    if isinstance(params, Mapping):
        renames_feedback = _uses_feedback_parameter(component_type)
        feedback_names = _member_renames_for("strategy", "keyword")
        renamed = {}
        for key, value in params.items():
            renamed_key = feedback_names.get(key) if isinstance(key, str) else None
            if (
                renames_feedback
                and renamed_key is not None
                and renamed_key not in params
            ):
                renamed[renamed_key] = _convert_value(value)
            else:
                renamed[key] = _convert_value(value)
        return renamed
    if isinstance(params, list):
        return [_convert_value(value) for value in params]
    if isinstance(params, tuple):
        return tuple(_convert_value(value) for value in params)
    return params


def _convert_component_spec(node: Mapping[str, Any]) -> dict[str, Any]:
    if _is_literal_wrapper(node):
        payload = copy.deepcopy(node["value"])
        return {
            "type": "$literal",
            "value": {key: _convert_value(value) for key, value in payload.items()},
        }
    if "callable" in node and "type" not in node:
        callable_name = node["callable"]
        if not isinstance(callable_name, str):
            return _convert_mapping_values(node)
        converted = {}
        for key, value in node.items():
            if key == "callable":
                converted[key] = _current_callable_path(callable_name)
            elif key == "_registry_stage_metadata":
                converted[key] = value
            else:
                converted[key] = _convert_value(value)
        return converted
    if isinstance(node.get("type"), str):
        converted = {}
        for key, value in node.items():
            if key == "type":
                converted[key] = _current_registry_name(value)
            elif key == "params":
                converted[key] = _convert_params(value, node.get("type"))
            elif key == "_registry_stage_metadata":
                converted[key] = value
            else:
                converted[key] = _convert_value(value)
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
    *,
    child_keys: tuple[str, ...] = _FLAT_CHILD_KEYS,
) -> dict[str, Any]:
    """Map flat component keys into one nested strategy mapping."""
    merged = dict(nested or {})
    children = {
        key: flat[key] for key in child_keys if key in flat and flat[key] is not None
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
            for key in child_keys:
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
        unknown = set(data) - _FLAT_SCHEMA_PRESET_KEYS
        if unknown:
            raise ValidationError(
                f"Unknown preset key(s): {sorted(unknown)}. Allowed keys: "
                f"{sorted(_FLAT_SCHEMA_PRESET_KEYS)}."
            )
        flat = {key: value for key, value in data.items() if key != "schema_version"}
        nested = _nested_from_flat_keys(flat, child_keys=_FLAT_SCHEMA_CHILD_KEYS)
        converted: dict[str, Any] = {}
        for key, value in nested.items():
            if key == "shared":
                converted[key] = value
            else:
                converted[key] = _convert_component_value(value)
        return {"schema_version": PRESET_SCHEMA_VERSION, **converted}
    if version == 4:
        return data
    if version in (2, 3):
        return {
            "schema_version": PRESET_SCHEMA_VERSION,
            **_convert_document_body(data),
        }
    raise ValidationError(f"Unsupported preset schema_version: {version!r}.")


def _converted_saved_document(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a saved experiment document with current keys."""
    converted: dict[str, Any] = {}
    for key, value in document.items():
        moved = _moved_key(key)
        if moved != key and moved in document:
            raise ValidationError(
                f"Saved experiment document has both {key!r} and {moved!r}; "
                f"remove {key!r} and keep only {moved!r}."
            )
        converted[moved] = value
    return converted
