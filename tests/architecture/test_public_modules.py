"""Public component arguments resolve to a module of the same name."""

from __future__ import annotations

import importlib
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
    "feedback_builder": (
        "saealib.feedback",
        "the builder module keeps the feedback name while the keyword is "
        "feedback_builder",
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
    "comparator": ("Comparator", "NSGA2Comparator", "ParetoComparator"),
    "constraint_rule": ("ConstraintRule", "FeasibilityFirst", "Penalty"),
    "controller": ("Controller", "ThresholdController"),
    "crossover": ("Crossover", "CrossoverSBX", "CrossoverUniform"),
    "decomposition": ("Decomposition", "TchebycheffDecomposition"),
    "dominator": ("Dominator", "ParetoDominator", "EpsilonDominator"),
    "duplicate_elimination": ("DuplicateElimination",),
    "evaluation_planner": ("EvaluationPlanner", "EvaluateAll", "RatioEvaluation"),
    "evaluator": ("Evaluator", "SerialEvaluator"),
    "feedback_builder": ("FeedbackBuilder", "TrueOnlyFeedback", "MixedFeedback"),
    "fit_scope": ("FitScope", "Shared", "PerCandidate"),
    "initializer": ("Initializer", "LHSInitializer", "RandomInitializer"),
    "kernel": ("RBFKernel", "GaussianKernel", "LinearKernel"),
    "metrics": ("SurrogateAccuracyMetric", "RMSE", "SpearmanCorrelation"),
    "mutation": ("Mutation", "MutationPolynomial", "MutationUniform"),
    "parent_selection": (
        "ParentSelection",
        "TournamentSelection",
        "SequentialSelection",
    ),
    "repair": ("Repair", "BoundReflect", "BoundReinit"),
    "rows": ("RowSelector", "AllRows", "NearestRows"),
    "strategy": ("OptimizationStrategy", "DirectStrategy", "IndividualBasedStrategy"),
    "surrogate": ("Surrogate", "RBFSurrogate", "RegressionSurrogate"),
    "surrogate_manager": (
        "SurrogateManager",
        "GlobalSurrogateManager",
        "SingleSurrogateManager",
    ),
    "survivor_selection": ("SurvivorSelection", "TruncationSelection"),
    "termination": ("Termination", "TerminationCondition"),
    "training_set": ("TrainingSet", "KNNObjectiveSet", "PairwiseComparisonSet"),
    "transform": ("Transform", "Scaling", "BoundsScaling"),
    "accuracy_evaluator": (
        "AccuracyEvaluator",
        "KFoldAccuracyEvaluator",
        "LOOAccuracyEvaluator",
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
        "assert sl.surrogate.manager.SurrogateManager is sl.SurrogateManager\n"
        "assert sl.surrogate.rbf_kernel.GaussianKernel is sl.GaussianKernel\n"
        "assert sl.comparator.constraint_rule.FeasibilityFirst is sl.FeasibilityFirst\n"
        "assert sl.comparator.dominator.ParetoDominator is sl.ParetoDominator\n"
        "assert sl.parent_selection.TournamentSelection is sl.TournamentSelection\n"
        "assert sl.survivor_selection.TruncationSelection is sl.TruncationSelection\n"
        "assert sl.algorithm.DuplicateElimination is sl.DuplicateElimination\n"
        "optional = ('sklearn', 'pymoo', 'deap', 'torch', 'h5py', "
        "'matplotlib', 'joblib', 'rich', 'tqdm')\n"
        "loaded = [name for name in optional if any(\n"
        "    module == name or module.startswith(name + '.')\n"
        "    for module in sys.modules)]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
