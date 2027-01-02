"""Public component arguments resolve to a module of the same name."""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys

import pytest

# A component argument whose module is not ``saealib.<argument>`` states why.
DOCUMENTED_EXCEPTIONS: dict[str, tuple[str, str]] = {
    "accuracy_evaluator": (
        "saealib.surrogate.accuracy_evaluator",
        "surrogate management parts live below surrogate",
    ),
    "constraint_rule": (
        "saealib.comparator.constraint_rule",
        "constraint rules live below comparator",
    ),
    "dominator": (
        "saealib.comparator.dominator",
        "dominance predicates live below comparator",
    ),
    "duplicate_elimination": (
        "saealib.algorithm",
        "duplicate elimination belongs to algorithms",
    ),
    "fit_scope": (
        "saealib.surrogate.fit_scope",
        "fit scopes live below surrogate",
    ),
    "kernel": (
        "saealib.surrogate.rbf_kernel",
        "the kernel argument keeps its short name while the module says which kernel",
    ),
    "metrics": (
        "saealib.surrogate.metric",
        "the evaluator takes several metrics from the singular metric module",
    ),
    "rows": (
        "saealib.surrogate.rows",
        "row selectors live below surrogate",
    ),
    "surrogate_manager": (
        "saealib.surrogate.manager",
        "managers live below surrogate",
    ),
    "training_set": (
        "saealib.surrogate.training_set",
        "training sets live below surrogate",
    ),
    "violation_aggregator": (
        "saealib.problem",
        "violation aggregation is defined beside problem constraints",
    ),
}

COMPONENT_ARGUMENT_COMPONENTS: dict[str, tuple[str, ...]] = {
    "acquisition": ("AcquisitionFunction", "ExpectedImprovement"),
    "algorithm": ("Algorithm", "GA", "PSO"),
    "comparator": ("Comparator", "Decomposition", "NSGA2", "Pareto"),
    "constraint_rule": ("ConstraintRule", "FeasibilityFirst", "Penalty"),
    "controller": ("Controller", "Threshold"),
    "crossover": ("Crossover", "SBX", "Uniform"),
    "decomposition": ("Decomposition", "Tchebycheff"),
    "dominator": ("Dominator", "Pareto", "Epsilon"),
    "duplicate_elimination": ("DuplicateElimination",),
    "evaluation_planner": ("EvaluationPlanner", "EvaluateAll", "Ratio"),
    "evaluator": ("Evaluator", "Serial"),
    "feedback": ("FeedbackBuilder", "TrueOnly", "Mixed"),
    "fit_scope": ("FitScope", "Shared", "PerCandidate"),
    "initializer": ("Initializer", "LHS", "Random"),
    "kernel": ("RBFKernel", "Gaussian", "Linear"),
    "metrics": ("SurrogateAccuracyMetric", "RMSE", "SpearmanCorrelation"),
    "mutation": ("Mutation", "Polynomial", "Uniform"),
    "parent_selection": (
        "ParentSelection",
        "Tournament",
        "Sequential",
    ),
    "repair": ("Repair", "BoundReflect", "BoundReinit"),
    "rows": ("RowSelector", "AllRows", "Nearest"),
    "strategy": ("OptimizationStrategy", "Direct", "IndividualBased"),
    "surrogate": ("Surrogate", "RBF", "RegressionSurrogate"),
    "surrogate_manager": (
        "SurrogateManager",
        "Global",
        "Single",
    ),
    "survivor_selection": ("SurvivorSelection", "Truncation"),
    "termination": ("Termination", "TerminationCondition"),
    "training_set": ("TrainingSet", "KNNObjective", "PairwiseComparison"),
    "transform": ("Transform", "Scaling", "BoundsScaling"),
    "accuracy_evaluator": (
        "AccuracyEvaluator",
        "KFold",
        "LOO",
    ),
    "violation_aggregator": ("ViolationAggregator",),
}

NESTED_PUBLIC_MODULES = (
    "saealib.comparator.constraint_rule",
    "saealib.comparator.dominator",
    "saealib.surrogate.accuracy_evaluator",
    "saealib.surrogate.fit_scope",
    "saealib.surrogate.manager",
    "saealib.surrogate.metric",
    "saealib.surrogate.rbf_kernel",
    "saealib.surrogate.rows",
    "saealib.surrogate.switcher",
    "saealib.surrogate.training_set",
)


def _argument_module(argument: str) -> str:
    exception = DOCUMENTED_EXCEPTIONS.get(argument)
    if exception is not None:
        return exception[0]
    return f"saealib.{argument}"


def test_every_component_argument_has_a_module_holding_its_components():
    for argument, expected in COMPONENT_ARGUMENT_COMPONENTS.items():
        module_path = _argument_module(argument)
        module = importlib.import_module(module_path)
        assert module.__name__ == module_path
        namespace = getattr(module, "__all__", ())
        assert namespace, f"{module_path} declares no public namespace"
        for name in expected:
            assert name in namespace, f"{argument}: {name} is not in {module_path}"
            assert getattr(module, name) is not None


def test_documented_module_exceptions_state_their_reason():
    for argument, (module_path, reason) in DOCUMENTED_EXCEPTIONS.items():
        assert argument in COMPONENT_ARGUMENT_COMPONENTS
        assert module_path != f"saealib.{argument}"
        assert reason


@pytest.mark.parametrize("module_path", NESTED_PUBLIC_MODULES)
def test_nested_modules_resolve_from_the_root_package(module_path: str) -> None:
    script = (
        "import saealib as sl\n"
        f"module = {module_path!r}\n"
        "parts = module.split('.')\n"
        "value = sl\n"
        "for part in parts[1:]:\n"
        "    value = getattr(value, part)\n"
        "assert value.__name__ == module\n"
        "assert all(hasattr(value, name) for name in value.__all__)\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


def test_component_modules_reach_every_nested_module_without_optional_extras():
    script = (
        "import sys\n"
        "import saealib as sl\n"
        "from saealib.algorithm import DuplicateElimination\n"
        "from saealib.comparator.constraint_rule import FeasibilityFirst\n"
        "from saealib.comparator.dominator import Pareto\n"
        "from saealib.parent_selection import Tournament\n"
        "from saealib.surrogate.manager import SurrogateManager\n"
        "from saealib.surrogate.rbf_kernel import Gaussian\n"
        "from saealib.survivor_selection import Truncation\n"
        "assert sl.surrogate.manager.SurrogateManager is SurrogateManager\n"
        "assert not hasattr(sl, 'SurrogateManager')\n"
        "assert sl.surrogate.rbf_kernel.Gaussian is Gaussian\n"
        "assert not hasattr(sl, 'Gaussian')\n"
        "assert sl.comparator.constraint_rule.FeasibilityFirst is FeasibilityFirst\n"
        "assert not hasattr(sl, 'FeasibilityFirst')\n"
        "assert sl.comparator.dominator.Pareto is Pareto\n"
        "assert not hasattr(sl, 'Pareto')\n"
        "assert sl.parent_selection.Tournament is Tournament\n"
        "assert not hasattr(sl, 'Tournament')\n"
        "assert sl.survivor_selection.Truncation is Truncation\n"
        "assert not hasattr(sl, 'Truncation')\n"
        "assert sl.algorithm.DuplicateElimination is DuplicateElimination\n"
        "assert not hasattr(sl, 'DuplicateElimination')\n"
        "optional = ('sklearn', 'pymoo', 'deap', 'torch', 'h5py', "
        "'matplotlib', 'joblib', 'rich', 'tqdm')\n"
        "loaded = [name for name in optional if any(\n"
        "    module == name or module.startswith(name + '.')\n"
        "    for module in sys.modules)]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


def test_short_component_names_are_not_exported_from_root():
    import saealib

    for name in (
        "SBX",
        "Uniform",
        "RBF",
        "Mixed",
        "Direct",
        "LHS",
        "Gaussian",
        "KNNObjective",
        "Pareto",
        "Decomposition",
    ):
        assert name not in saealib.__all__
        assert not hasattr(saealib, name)


REMOVED_ROOT_COMPONENTS = {
    "saealib.acquisition": (
        "AcquisitionFunction",
        "BatchExpectedImprovement",
        "CORSDistance",
        "ExpectedImprovement",
        "LowerConfidenceBound",
        "MaxUncertainty",
        "MeanPrediction",
        "PointwiseAcquisition",
        "ProbabilityOfFeasibility",
        "ProductOfFeasibility",
    ),
    "saealib.algorithm": (
        "Algorithm",
        "DuplicateElimination",
        "GA",
        "GenomeGA",
        "PSO",
    ),
    "saealib.comparator.constraint_rule": (
        "FeasibilityFirst",
        "Penalty",
        "StochasticRanking",
    ),
    "saealib.controller": (
        "Controller",
        "EpsilonSchedule",
        "FixedSchedule",
        "ParameterSchedule",
    ),
    "saealib.crossover": ("Crossover",),
    "saealib.evaluation_planner": (
        "EvaluateAll",
        "EvaluationPlanner",
        "FidelityPromotion",
    ),
    "saealib.evaluator": ("Evaluator",),
    "saealib.feedback": (
        "ComparatorWorstFallback",
        "FeedbackBuilder",
        "NoFeedback",
    ),
    "saealib.initializer": ("Initializer",),
    "saealib.mutation": ("Mutation",),
    "saealib.parent_selection": ("ParentSelection",),
    "saealib.problem": ("ViolationAggregator",),
    "saealib.repair": (
        "BoundReflect",
        "BoundReinit",
        "Repair",
    ),
    "saealib.strategy": ("OptimizationStrategy",),
    "saealib.surrogate": (
        "ComparisonSurrogate",
        "PostFitSurrogate",
        "RegressionSurrogate",
        "SklearnClassificationSurrogate",
        "SklearnSurrogate",
        "Surrogate",
    ),
    "saealib.surrogate.accuracy_evaluator": ("AccuracyEvaluator",),
    "saealib.surrogate.fit_scope": ("PerCandidate",),
    "saealib.surrogate.manager": ("SurrogateManager",),
    "saealib.surrogate.metric": (
        "R2Score",
        "RMSE",
        "SpearmanCorrelation",
        "SurrogateAccuracyMetric",
    ),
    "saealib.surrogate.rbf_kernel": ("RBFKernel",),
    "saealib.surrogate.switcher": ("AccuracyBasedSurrogateSwitcher",),
    "saealib.surrogate.training_set": ("TrainingSet",),
    "saealib.survivor_selection": ("SurvivorSelection",),
    "saealib.transform": (
        "BoundsScaling",
        "RangeScaling",
        "StandardScaling",
    ),
}


def test_component_and_base_exports_are_only_in_their_kind_modules():
    import saealib

    for module_path, names in REMOVED_ROOT_COMPONENTS.items():
        module = importlib.import_module(module_path)
        for name in names:
            assert name in module.__all__, f"{name} missing from {module_path}"
            assert getattr(module, name) is not None
            assert name not in saealib.__all__
            assert name not in saealib._LAZY_EXPORTS
            assert not hasattr(saealib, name)
    for name in (
        "Optimizer",
        "Problem",
        "Runtime",
        "Result",
        "Population",
        "Islands",
        "Termination",
        "TerminationCondition",
        "max_fe",
    ):
        assert name in saealib.__all__
        assert hasattr(saealib, name)


def test_evaluator_types_are_public_only_from_the_evaluator_module():
    import importlib

    import saealib

    evaluator = importlib.import_module("saealib.evaluator")
    names = (
        "EvaluationAdapter",
        "EvaluationErrorInfo",
        "EvaluationHandle",
        "EvaluationLimits",
        "EvaluationQuery",
        "EvaluationRequest",
        "EvaluationResult",
        "EvaluationStatus",
        "EvaluationUpdate",
        "PendingEvaluation",
    )
    for name in names:
        assert name in evaluator.__all__
        assert name not in saealib.__all__
        assert not hasattr(saealib, name)


def test_transition_names_are_public_only_from_the_transition_module():
    import importlib

    import saealib

    transition = importlib.import_module("saealib.transition")
    names = (
        "Chain",
        "EvaluateRows",
        "EvaluatedRows",
        "StagedColumns",
        "Transition",
        "TransitionContext",
        "chain",
    )
    for name in names:
        assert name in transition.__all__
        assert name not in saealib.__all__
        assert not hasattr(saealib, name)
    for old_name in ("EvaluateRequest", "EvaluationOutcome"):
        assert old_name not in transition.__all__
        assert not hasattr(transition, old_name)
        assert old_name not in saealib.__all__
        assert not hasattr(saealib, old_name)
    execution = importlib.import_module("saealib.execution")
    assert all(not hasattr(execution, name) for name in names)
    assert (
        saealib.ReplaceComponent
        is importlib.import_module("saealib.execution.commit").ReplaceComponent
    )
    assert (
        saealib.SetParameter
        is importlib.import_module("saealib.execution.commit").SetParameter
    )


def test_observation_string_constants_are_not_exported_from_root():
    import importlib

    import saealib

    observations = importlib.import_module("saealib._observations")
    literals = {
        "BEHAVIOR": "behavior",
        "CANCELLED": "cancelled",
        "CONSTRAINT": "constraint",
        "COST": "cost",
        "CV": "cv",
        "FAILED": "failed",
        "FEATURE": "feature",
        "HUMAN": "human",
        "IMPUTED": "imputed",
        "OBJECTIVE": "objective",
        "OK": "ok",
        "SIMULATOR": "simulator",
        "SURROGATE": "surrogate",
        "TIMEOUT": "timeout",
        "TRUE": "true",
    }
    assert observations.OBSERVATION_SOURCES.names() == (
        "true",
        "surrogate",
        "human",
        "simulator",
        "imputed",
        "unknown",
    )
    assert observations.OBSERVATION_STATUSES.names() == (
        "ok",
        "failed",
        "cancelled",
        "timeout",
    )
    assert observations.OBSERVATION_QUANTITY_KINDS.names() == (
        "objective",
        "constraint",
        "cv",
        "feature",
        "behavior",
        "cost",
    )
    for name in literals:
        assert name not in saealib.__all__
        assert name not in saealib._LAZY_EXPORTS
        assert not hasattr(saealib, name)
        assert not hasattr(observations, name)


def test_comparator_names_are_public_only_from_the_comparator_module():
    import importlib

    import saealib

    comparator = importlib.import_module("saealib.comparator")
    dominator = importlib.import_module("saealib.comparator.dominator")
    decomposition = importlib.import_module("saealib.decomposition")
    for name in ("Pareto", "Decomposition"):
        assert name in comparator.__all__
        assert name not in saealib.__all__
        assert name not in saealib._LAZY_EXPORTS
        assert not hasattr(saealib, name)
    for old_name in ("ParetoComparator", "DecompositionComparator"):
        assert old_name not in comparator.__all__
        assert not hasattr(comparator, old_name)
        assert old_name not in decomposition.__all__
        assert not hasattr(decomposition, old_name)
        assert old_name not in saealib.__all__
        assert not hasattr(saealib, old_name)
    assert comparator.Pareto is not dominator.Pareto
    assert "Pareto" in dominator.__all__
    assert comparator.Decomposition is not decomposition.Decomposition
    assert "Decomposition" in decomposition.__all__
    for name, module_name in (
        ("Comparator", "saealib.comparator"),
        ("ConstraintRule", "saealib.comparator.constraint_rule"),
        ("Decomposition", "saealib.decomposition"),
        ("Dominator", "saealib.comparator.dominator"),
    ):
        module = importlib.import_module(module_name)
        assert getattr(module, name) is not None
        assert name not in saealib.__all__
        assert name not in saealib._LAZY_EXPORTS
        assert not hasattr(saealib, name)


CORE_NAMES = (
    "ArchiveMixin",
    "Attribute",
    "BoundsService",
    "CandidateIds",
    "CloneService",
    "ComparisonService",
    "ComponentReference",
    "ComponentTree",
    "Configuration",
    "ConfigurationEntry",
    "DenseNumericView",
    "DerivedSamplingService",
    "DerivedValidationService",
    "DistanceService",
    "EquivalenceService",
    "FingerprintService",
    "GenomeCodec",
    "IDAllocator",
    "Index",
    "Key",
    "OptimizationState",
    "ParetoMixin",
    "Position",
    "PositionSegment",
    "ProblemView",
    "RoleCallEvent",
    "SamplingService",
    "ServiceRegistry",
    "UnrecordedValue",
    "UnverifiedValue",
    "ValidationResult",
    "ValidationService",
    "build_from_spec",
    "build_tree",
    "capture_configuration",
    "diagnostic_for",
    "position_problems",
    "refuses_injected_rows",
    "same_evaluated_problem",
    "settable_parameters",
)


def test_core_names_are_public_only_from_core():
    import importlib

    import saealib

    core = importlib.import_module("saealib.core")
    for name in CORE_NAMES:
        assert name in core.__all__, name
        assert getattr(core, name) is not None
        assert name not in saealib.__all__
        assert name not in saealib._LAZY_EXPORTS
        assert not hasattr(saealib, name)
        for package_name in (
            "component",
            "execution",
            "population",
            "problem",
            "space",
        ):
            package = importlib.import_module(f"saealib.{package_name}")
            assert name not in getattr(package, "__all__", ()), (package_name, name)
    with pytest.raises(ImportError) as raised:
        importlib.util.find_spec("saealib.identity")
    assert "saealib.core" in str(raised.value)
    space = importlib.import_module("saealib.space")
    assert "FeatureEncoder" in space.__all__
    assert not hasattr(core, "FeatureEncoder")


def test_strategy_and_evaluation_planner_types_are_public_only_from_their_kind():
    import importlib

    import saealib

    strategy = importlib.import_module("saealib.strategy")
    planner = importlib.import_module("saealib.evaluation_planner")
    for name in ("Progress", "Proposal", "ProposalResults"):
        assert name in strategy.__all__
        value = getattr(strategy, name)
        assert value.__module__ == strategy.__name__
        assert repr(value) == f"<class '{strategy.__name__}.{name}'>"
        assert name not in saealib.__all__
        assert not hasattr(saealib, name)
        for module_path in (
            "saealib.execution.optimizer",
            "saealib.execution.step_status",
        ):
            assert name not in importlib.import_module(module_path).__all__
    for name in ("EvaluationPlan", "ReplicateSummary", "aggregate_replicates"):
        assert name in planner.__all__
        assert name not in saealib.__all__
        assert name not in saealib._LAZY_EXPORTS
        assert not hasattr(saealib, name)
    assert planner.EvaluationPlan.__module__ == planner.__name__
    assert planner.PlannedEvaluation.__module__ == planner.__name__
    assert repr(planner.EvaluationPlan) == (
        f"<class '{planner.__name__}.EvaluationPlan'>"
    )
    assert repr(planner.PlannedEvaluation) == (
        f"<class '{planner.__name__}.PlannedEvaluation'>"
    )
