"""Superseded public spellings fail with their current location."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import inspect
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import saealib
from saealib import _migration
from saealib.acquisition import MeanPrediction
from saealib.component import Component
from saealib.component.config import build_from_spec, capture_configuration
from saealib.component.tree import build_tree
from saealib.evaluation_planner import EvaluateAll
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.history import History
from saealib.execution.optimizer import Optimizer
from saealib.experiment import AlgorithmEntry, ExperimentConfig, run_trial
from saealib.feedback import TrueOnly
from saealib.registry import _BUILTIN_REGISTRY, build, get
from saealib.result import Result
from saealib.strategy import (
    Direct,
    GenerationBased,
    IndividualBased,
    OptimizationStrategy,
    PreSelection,
    SteadyState,
)
from saealib.surrogate import SurrogatePrediction
from saealib.viz import plot_history

_SOURCE_ROOT = Path(saealib.__file__).resolve().parent


def _call_with_old_keyword(callable_object: Any, *args: Any, **kwargs: Any) -> Any:
    return callable_object(*args, **kwargs)


def _result_with_summary_history() -> Result:
    history = History(("summary",))
    history.append("summary", gen=1, fe=1, best_f=1.0)
    problem = SimpleNamespace(n_obj=1, direction=np.array([-1.0]))
    ctx = SimpleNamespace(problem=problem)
    return Result(
        np.array([0.0]),
        np.array([0.0]),
        0,
        0,
        ctx,  # ty: ignore[invalid-argument-type]
        history,
    )


_NAMES = {
    old: new
    for old, new in _migration._OLD_TO_NEW.items()
    if old.startswith("saealib.")
}
_LITERALS = {
    old: new
    for old, new in _NAMES.items()
    if new.startswith(_migration._LITERAL_PREFIX)
}
_TARGETS = {old: new for old, new in _NAMES.items() if old not in _LITERALS}
_ROOT = {
    old: new
    for old, new in _TARGETS.items()
    if old.count(".") == 1 and old.removeprefix("saealib.") not in saealib.__all__
}
_PRESERVED_ROOT = {
    old: new
    for old, new in _TARGETS.items()
    if old.count(".") == 1 and old.removeprefix("saealib.") in saealib.__all__
}
_CHANGED = {old: new for old, new in _TARGETS.items() if old not in _PRESERVED_ROOT}


def _qualified_attributes() -> dict[str, tuple[str, str, str]]:
    found: dict[str, tuple[str, str, str]] = {}
    for old, new in sorted(_CHANGED.items()):
        parent_name, _, leaf = old.rpartition(".")
        try:
            importlib.import_module(parent_name)
        except ImportError:
            continue
        found[old] = (parent_name, leaf, new)
    return found


def _is_module_target(target: str) -> bool:
    try:
        return importlib.util.find_spec(target) is not None
    except (ImportError, AttributeError, ModuleNotFoundError):
        return False


_MODULE_PATHS = {old: new for old, new in _CHANGED.items() if _is_module_target(new)}
_QUALIFIED = _qualified_attributes()


def _resolve_public(path: str) -> object:
    assert path.startswith("saealib.")
    relative = path.removeprefix("saealib.")
    if "." not in relative:
        assert relative in saealib.__all__
        return getattr(saealib, relative)
    parts = path.split(".")
    for index in range(len(parts), 1, -1):
        module_name = ".".join(parts[:index])
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if getattr(module, "__name__", None) != module_name:
            continue
        value: object = module
        for attribute in parts[index:]:
            assert hasattr(value, attribute), path
            value = getattr(value, attribute)
        return value
    raise AssertionError(path)


def test_preserved_root_exports_keep_their_current_target() -> None:
    for old, new in _PRESERVED_ROOT.items():
        name = old.removeprefix("saealib.")
        assert name in saealib.__all__
        assert getattr(saealib, name) is _resolve_public(new)


def test_every_replacement_target_is_current_and_public() -> None:
    assert len(_TARGETS) > 500
    for old, new in _TARGETS.items():
        assert old != new
        assert new.startswith("saealib.")
        assert all(not part.startswith("_") for part in new.split(".")[1:])
        assert _resolve_public(new) is not None


@pytest.mark.parametrize(("old", "new"), sorted(_ROOT.items()))
def test_root_spellings_fail_with_their_current_location(old: str, new: str) -> None:
    name = old.removeprefix("saealib.")
    assert not hasattr(saealib, name)
    with pytest.raises(AttributeError) as attribute:
        getattr(saealib, name)
    assert new in str(attribute.value)
    with pytest.raises(ImportError) as imported:
        exec(f"from saealib import {name}", {})
    assert new in str(imported.value)
    with pytest.raises(ImportError) as module:
        importlib.import_module(old)
    assert new in str(module.value)


@pytest.mark.parametrize(
    ("old", "parent_name", "leaf", "new"),
    sorted(
        (old, parent_name, leaf, new)
        for old, (parent_name, leaf, new) in _QUALIFIED.items()
    ),
)
def test_qualified_attribute_spellings_fail_with_their_current_location(
    old: str, parent_name: str, leaf: str, new: str
) -> None:
    parent = importlib.import_module(parent_name)
    assert not hasattr(parent, leaf)
    with pytest.raises(AttributeError) as attribute:
        getattr(parent, leaf)
    assert new in str(attribute.value)
    with pytest.raises(ImportError) as imported:
        exec(f"from {parent_name} import {leaf}", {})
    assert new in str(imported.value)
    with pytest.raises(ImportError) as module:
        importlib.import_module(old)
    assert new in str(module.value)


@pytest.mark.parametrize(("old", "new"), sorted(_CHANGED.items()))
def test_every_changed_spelling_import_fails_with_its_target(
    old: str, new: str
) -> None:
    with pytest.raises(ImportError) as raised:
        importlib.import_module(old)
    assert new in str(raised.value)


_RETIRED_CLASS_PATHS = {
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
    "saealib.execution.evaluator.EvaluationQuery": "saealib.evaluator.EvaluationQuery",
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
    "saealib.operators.crossover.CrossoverCategorical": "saealib.crossover.Categorical",
    "saealib.operators.crossover.CrossoverIntegerSBX": "saealib.crossover.IntegerSBX",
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


def test_retired_operator_policy_initializer_and_evaluator_paths_convert() -> None:
    assert len(_RETIRED_CLASS_PATHS) == 61
    for old, new in _RETIRED_CLASS_PATHS.items():
        assert _migration._OLD_TO_NEW[old] == new
        assert _migration._replacement_for(old) == new
        with pytest.raises(ImportError) as imported:
            importlib.import_module(old)
        assert new in str(imported.value)


@pytest.mark.parametrize(("old", "new"), sorted(_LITERALS.items()))
def test_removed_string_constants_name_their_literal(old: str, new: str) -> None:
    literal = new.removeprefix(_migration._LITERAL_PREFIX)
    name = old.removeprefix("saealib.")
    assert not hasattr(saealib, name)
    for action in (
        lambda: getattr(saealib, name),
        lambda: exec(f"from saealib import {name}", {}),
        lambda: importlib.import_module(old),
    ):
        with pytest.raises((AttributeError, ImportError)) as raised:
            action()
        message = str(raised.value)
        assert "string literal" in message
        assert repr(literal) in message


@pytest.mark.parametrize("old", sorted(_MODULE_PATHS))
def test_old_module_paths_have_no_source_files(old: str) -> None:
    parts = old.removeprefix("saealib.").split(".")
    path = _SOURCE_ROOT.joinpath(*parts)
    assert not path.exists()
    assert not path.with_suffix(".py").exists()
    assert not path.with_suffix(".pyi").exists()


@pytest.mark.parametrize(("old", "new"), sorted(_MODULE_PATHS.items()))
def test_old_module_paths_report_their_target_to_find_spec(old: str, new: str) -> None:
    with pytest.raises(ImportError) as direct:
        importlib.import_module(old)
    with pytest.raises(ImportError) as inspected:
        importlib.util.find_spec(old)
    assert new in str(direct.value)
    assert str(inspected.value) == str(direct.value)


def test_old_module_paths_raise_module_not_found_for_version_fallbacks() -> None:
    for old, new in (
        ("saealib.algorithms", "saealib.algorithm"),
        ("saealib.strategies", "saealib.strategy"),
    ):
        with pytest.raises(ModuleNotFoundError) as direct:
            importlib.import_module(old)
        assert direct.value.name is None
        assert new in str(direct.value)
        with pytest.raises(ModuleNotFoundError) as statement:
            exec(f"import {old}", {})
        assert statement.value.name is None
        with pytest.raises(ModuleNotFoundError) as inspected:
            importlib.util.find_spec(old)
        assert inspected.value.name is None
        assert str(inspected.value) == str(direct.value)
    try:
        exec("from saealib.strategies import GenerationBasedStrategy", {})
    except ModuleNotFoundError as error:
        assert error.name is None
        assert "saealib.strategy.GenerationBased" in str(error)
    else:
        pytest.fail("from-import did not raise ModuleNotFoundError")


@pytest.mark.parametrize(
    "old",
    [
        "saealib.comparator.spea2_truncation_order",
        "saealib.space.Contained",
        "saealib.space.representation",
    ],
)
def test_retired_paths_without_destination_raise_module_not_found(old: str) -> None:
    with pytest.raises(ModuleNotFoundError) as direct:
        importlib.import_module(old)
    assert direct.value.name is None
    assert "no longer public" in str(direct.value)
    with pytest.raises(ModuleNotFoundError) as statement:
        exec(f"import {old}", {})
    assert statement.value.name is None
    with pytest.raises(ModuleNotFoundError) as inspected:
        importlib.util.find_spec(old)
    assert inspected.value.name is None
    assert str(inspected.value) == str(direct.value)


def test_ga_public_path_is_the_algorithm_module() -> None:
    from saealib.algorithm import GA

    assert _resolve_public("saealib.algorithm.GA") is GA
    source = inspect.getsource(GA)
    assert source.startswith("@") or source.startswith("class GA")


def test_current_imports_pickle_and_inspection_still_work() -> None:
    module = importlib.import_module("saealib.crossover")
    assert module.SBX is saealib.crossover.SBX
    assert pickle.loads(pickle.dumps(module.SBX)) is module.SBX
    assert "prob" in inspect.signature(module.SBX).parameters
    source = inspect.getsource(module.SBX)
    assert source.startswith("class SBX")
    component = module.SBX(0.5, 2.0)
    assert type(copy.copy(component)) is module.SBX
    assert type(copy.deepcopy(component)) is module.SBX
    assert "SBX" in dir(saealib.crossover)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "saealib.initializers.initializer.LHSInitializer",
            "saealib.initializer.LHS",
        ),
        (
            "saealib.surrogate.sklearn_surrogate.SklearnGPRSurrogate",
            "saealib.surrogate.SklearnGPR",
        ),
        ("saealib.surrogate.accuracy.RMSE", "saealib.surrogate.metric.RMSE"),
        ("saealib.space.vector", "saealib.space.VectorSpace"),
        ("saealib.space.space", "saealib.space"),
        ("saealib.space.services", "saealib.core"),
        ("saealib.acquisition.ehvi", "saealib.acquisition.EHVI"),
        ("saealib.crossover.order", "saealib.crossover.Order"),
        ("saealib.benchmarks.dtlz", "saealib.benchmarks"),
        ("saealib.surrogate.rbf", "saealib.surrogate.RBF"),
    ],
)
def test_retired_dotted_paths_report_their_current_location(old: str, new: str) -> None:
    assert _migration._replacement_for(old) == new


def test_from_import_of_retired_accuracy_name_reports_the_right_module() -> None:
    with pytest.raises(ImportError) as raised:
        exec("from saealib.surrogate.accuracy import RMSE", {})

    assert "saealib.surrogate.metric.RMSE" in str(raised.value)


@pytest.mark.parametrize(
    ("module_name", "old_name", "new"),
    [
        (
            "saealib.surrogate.manager",
            "GlobalSurrogateManager",
            "saealib.surrogate.manager.Global",
        ),
        (
            "saealib.surrogate.manager",
            "LocalSurrogateManager",
            "saealib.surrogate.manager.Local",
        ),
        (
            "saealib.surrogate.training_set",
            "KNNObjectiveSet",
            "saealib.surrogate.training_set.KNNObjective",
        ),
        (
            "saealib.surrogate.training_set",
            "ArchiveObjectiveSet",
            "saealib.surrogate.training_set.ArchiveObjective",
        ),
        (
            "saealib.acquisition.base",
            "CompositeAcquisition",
            "saealib.acquisition.Composite",
        ),
        (
            "saealib.surrogate.base",
            "PostFitComparisonSurrogate",
            "saealib.surrogate.PostFitComparison",
        ),
    ],
)
def test_retired_attributes_on_existing_modules_name_their_current_location(
    module_name: str, old_name: str, new: str
) -> None:
    module = importlib.import_module(module_name)
    assert not hasattr(module, old_name)
    with pytest.raises(AttributeError) as attribute:
        getattr(module, old_name)
    assert new in str(attribute.value)
    with pytest.raises(ImportError) as imported:
        exec(f"from {module_name} import {old_name}", {})
    assert new in str(imported.value)


_REPRESENTATION_NAMES = (
    "Contained",
    "Fixed",
    "ParameterSpec",
    "Product",
    "REPRESENTATION_KINDS",
    "RepresentationKind",
    "RepresentationSpec",
    "SCHEMA_CONFLICT_REASONS",
    "SCHEMA_VARIABLES",
    "SchemaBinding",
    "SchemaConstraint",
    "Substitution",
    "UnificationResult",
    "Var",
    "is_set_like",
    "unify_bindings",
    "unify_representation_specs",
)
_NO_DESTINATION_PATHS = tuple(
    sorted(
        [
            (
                f"saealib.space.representation.{name}",
                f"saealib.space.{name}",
            )
            for name in _REPRESENTATION_NAMES
        ]
        + [
            (
                "saealib.space.space.encode_features",
                "saealib.space.encode_features",
            ),
            (
                "saealib.space.services.ServiceDescriptor",
                "saealib.space.ServiceDescriptor",
            ),
            (
                "saealib.comparators.nds.spea2_truncation_order",
                "saealib.comparator.spea2_truncation_order",
            ),
        ]
    )
)


def test_names_without_a_destination_are_not_published() -> None:
    assert len(_NO_DESTINATION_PATHS) == 20
    for old_path, current_path in _NO_DESTINATION_PATHS:
        name = old_path.rsplit(".", 1)[1]
        assert old_path in _migration._NO_LONGER_PUBLIC
        assert current_path in _migration._NO_LONGER_PUBLIC
        assert _migration._replacement_for(old_path) is None
        assert _migration._replacement_for(current_path) is None
        module_name = current_path.rpartition(".")[0]
        module = importlib.import_module(module_name)
        assert name not in getattr(module, "__all__", ())
        assert not hasattr(module, name)


@pytest.mark.parametrize(("old_path", "current_path"), _NO_DESTINATION_PATHS)
def test_names_without_a_destination_report_no_longer_public(
    old_path: str, current_path: str
) -> None:
    name = old_path.rsplit(".", 1)[1]
    for path in (old_path, current_path):
        with pytest.raises(ImportError) as imported:
            importlib.import_module(path)
        message = str(imported.value)
        assert "no longer public" in message
        assert name in message
    old_module_name = old_path.rpartition(".")[0]
    with pytest.raises(ImportError) as imported:
        exec(f"from {old_module_name} import {name}", {})
    message = str(imported.value)
    assert "no longer public" in message
    assert name in message
    module_name = current_path.rpartition(".")[0]
    parent = importlib.import_module(module_name)
    with pytest.raises(AttributeError) as attribute:
        getattr(parent, name)
    message = str(attribute.value)
    assert "no longer public" in message
    assert name in message
    with pytest.raises(ImportError) as imported:
        exec(f"from {module_name} import {name}", {})
    message = str(imported.value)
    assert "no longer public" in message
    assert name in message


def test_retired_representation_module_reports_no_destination() -> None:
    old_module = "saealib.space.representation"
    assert _migration._replacement_for(old_module) is None
    with pytest.raises(ImportError) as raised:
        importlib.import_module(old_module)
    message = str(raised.value)
    assert f"{old_module!r} is no longer public" in message
    assert "use 'saealib.space' instead" not in message
    for name in _REPRESENTATION_NAMES:
        assert name in message
    with pytest.raises(ImportError) as inspected:
        importlib.util.find_spec(old_module)
    assert str(inspected.value) == message


def test_retired_names_in_moved_modules_keep_valid_destinations() -> None:
    with pytest.raises(ImportError) as services:
        exec("from saealib.space.services import FeatureEncoder", {})
    assert "saealib.space.FeatureEncoder" in str(services.value)
    with pytest.raises(ImportError) as services_retired:
        exec("from saealib.space.services import ServiceDescriptor", {})
    services_message = str(services_retired.value)
    assert "no longer public" in services_message
    assert "ServiceDescriptor" in services_message
    with pytest.raises(ImportError) as service_space:
        exec("from saealib.space.space import SearchSpace", {})
    assert "saealib.space.SearchSpace" in str(service_space.value)
    with pytest.raises(ImportError) as service_space_retired:
        exec("from saealib.space.space import encode_features", {})
    space_message = str(service_space_retired.value)
    assert "no longer public" in space_message
    assert "encode_features" in space_message
    with pytest.raises(ImportError) as comparator:
        exec("from saealib.comparators.nds import spea2_fitness", {})
    assert "saealib.spea2_fitness" in str(comparator.value)
    with pytest.raises(ImportError) as comparator_retired:
        exec("from saealib.comparators.nds import spea2_truncation_order", {})
    comparator_message = str(comparator_retired.value)
    assert "no longer public" in comparator_message
    assert "spea2_truncation_order" in comparator_message


def test_retired_member_names_are_absent_from_dir_and_vars(tmp_path: Path) -> None:
    old_names = (
        "channels",
        "channel",
        "feedback_builder",
        "history_channels",
        "reads_max_fe",
        "reads_shared",
        "reads_targets",
        "select_channel",
        "writes_shared",
    )
    config = ExperimentConfig(
        problems=[tmp_path / "problem.py"],
        algorithms=[AlgorithmEntry(name="a")],
        seeds=[0],
        output_dir=tmp_path,
    )
    component_classes = (MeanPrediction, Direct)
    retired_member_classes = (History, SurrogatePrediction, ExperimentConfig)
    instances = (
        MeanPrediction(),
        Direct(),
        History(),
        SurrogatePrediction({}),
        config,
    )
    for obj in (*component_classes, *instances):
        for old_name in old_names:
            assert old_name not in dir(obj)
            assert not hasattr(obj, old_name)
            if not isinstance(obj, type):
                assert old_name not in vars(obj)
                with pytest.raises(AttributeError):
                    getattr(obj, old_name)
    for cls in retired_member_classes:
        for old_name in old_names:
            assert not hasattr(cls, old_name)
    for cls in component_classes:
        member_names = {name for name, _ in inspect.getmembers(cls)}
        assert not set(old_names) & member_names


def test_acquisition_channel_names_guide_to_quantities() -> None:
    with pytest.raises(ConfigurationError) as declared:

        class ValueMean(MeanPrediction):
            channels = ("value",)

    assert declared.value.code == "unknown_declared_value"
    assert "channels" in str(declared.value)
    assert "quantities" in str(declared.value)

    with pytest.raises(ConfigurationError) as assigned:
        MeanPrediction.channels = ("value",)
    assert assigned.value.code == "unknown_declared_value"
    assert "channels" in str(assigned.value)
    assert "quantities" in str(assigned.value)

    with pytest.raises(ConfigurationError) as instance_assigned:
        MeanPrediction().channels = ("value",)
    assert instance_assigned.value.code == "unknown_declared_value"
    assert "channels" in str(instance_assigned.value)
    assert "quantities" in str(instance_assigned.value)

    for action in (
        lambda: MeanPrediction().channels,
        lambda: MeanPrediction.channels,  # ty: ignore[missing-attribute]
        lambda: MeanPrediction().reads_targets,
        lambda: MeanPrediction().channel,
    ):
        with pytest.raises(AttributeError) as read:
            action()
        assert "quantities" in str(read.value)


def test_retired_member_classes_accept_subclasses_with_custom_metaclass() -> None:
    class CustomMeta(type):
        pass

    class CustomHistory(History, metaclass=CustomMeta):
        pass

    class CustomPrediction(SurrogatePrediction, metaclass=CustomMeta):
        pass

    history = CustomHistory()
    assert not hasattr(CustomHistory, "channel")
    assert "channel" not in dir(history)
    with pytest.raises(AttributeError) as channel:
        history.channel  # ty: ignore[missing-attribute]
    assert "table" in str(channel.value)

    prediction = CustomPrediction({})
    assert not hasattr(CustomPrediction, "channels")
    assert not hasattr(CustomPrediction, "select_channel")
    assert "channels" not in dir(prediction)
    with pytest.raises(AttributeError) as channels:
        prediction.channels  # ty: ignore[missing-attribute]
    assert "quantities" in str(channels.value)


def test_property_attribute_error_message_survives_missing_lookup() -> None:
    class BrokenProperty(Component):
        @property
        def value(self) -> Any:
            raise AttributeError("the property could not be read")

    with pytest.raises(AttributeError, match="the property could not be read"):
        BrokenProperty().value


def test_property_attribute_error_is_evaluated_once() -> None:
    class CountingProperty(Component):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def value(self) -> Any:
            self.calls += 1
            raise AttributeError(f"failed access {self.calls}")

    component = CountingProperty()
    with pytest.raises(AttributeError) as raised:
        component.value
    assert str(raised.value) == "failed access 1"
    assert component.calls == 1
    assert getattr(component, "value", "fallback") == "fallback"
    assert component.calls == 2


def test_retired_member_descriptors_leave_inspection_copy_and_configuration_intact(
    tmp_path: Path,
) -> None:
    direct = Direct(feedback=TrueOnly(), evaluation_planner=EvaluateAll())
    tree = build_tree(direct)
    rows = tree.describe()
    assert rows[0]["class"] == "saealib.strategy.Direct"
    assert all("feedback_builder" not in str(row) for row in rows)
    configuration = capture_configuration(tree)
    assert configuration.fingerprint()
    assert "feedback_builder" not in str(configuration.to_spec())

    prediction = SurrogatePrediction({})
    history = History()
    config = ExperimentConfig(
        problems=[tmp_path / "problem.py"],
        algorithms=[AlgorithmEntry(name="a")],
        seeds=[0],
        output_dir=tmp_path,
    )
    for original, expected_type in (
        (direct, Direct),
        (prediction, SurrogatePrediction),
        (history, History),
        (config, ExperimentConfig),
    ):
        for copied in (
            copy.copy(original),
            copy.deepcopy(original),
            pickle.loads(pickle.dumps(original)),
        ):
            assert type(copied) is expected_type
            assert not hasattr(copied, "feedback_builder")
            assert not hasattr(copied, "channels")
            assert not hasattr(copied, "history_channels")


def test_missing_component_attributes_keep_custom_lookup_copy_and_pickle() -> None:
    class CustomLookup(Component):
        def __getattr__(self, name: str) -> Any:
            return f"custom:{name}"

    assert CustomLookup().anything == "custom:anything"

    incomplete = object.__new__(Direct)
    assert getattr(incomplete, "missing", "fallback") == "fallback"
    assert not hasattr(incomplete, "feedback_builder")
    with pytest.raises(AttributeError) as read:
        incomplete.feedback_builder  # ty: ignore[missing-attribute]
    assert "feedback_builder" in str(read.value)
    assert "use 'feedback' instead" in str(read.value)
    assert type(copy.copy(incomplete)) is Direct
    assert type(pickle.loads(pickle.dumps(incomplete))) is Direct


@pytest.mark.parametrize(
    ("strategy_type", "arguments"),
    [
        (Direct, ()),
        (SteadyState, ()),
        (GenerationBased, (0,)),
        (IndividualBased, (0.5,)),
        (PreSelection, (5, 2)),
    ],
)
def test_bundled_strategies_guide_feedback_builder_to_feedback(
    strategy_type: type, arguments: tuple[Any, ...]
) -> None:
    with pytest.raises(TypeError) as keyword:
        strategy_type(*arguments, feedback_builder=None)
    assert "feedback_builder" in str(keyword.value)
    assert "use 'feedback' instead" in str(keyword.value)

    strategy = strategy_type(*arguments)
    with pytest.raises(AttributeError) as read:
        getattr(strategy, "feedback_builder")
    assert "feedback_builder" in str(read.value)
    assert "use 'feedback' instead" in str(read.value)

    with pytest.raises(ConfigurationError) as assigned:
        strategy.feedback_builder = None
    assert assigned.value.code == "unknown_declared_value"
    assert "feedback_builder" in str(assigned.value)
    assert "use 'feedback' instead" in str(assigned.value)

    with pytest.raises(ConfigurationError) as class_assigned:
        setattr(strategy_type, "feedback_builder", None)
    assert class_assigned.value.code == "unknown_declared_value"
    assert "use 'feedback' instead" in str(class_assigned.value)


def test_bundled_strategy_subclasses_guide_feedback_builder() -> None:
    with pytest.raises(ConfigurationError) as declared:

        class Declared(Direct):
            feedback_builder = None

    assert "feedback_builder" in str(declared.value)
    assert "use 'feedback' instead" in str(declared.value)

    class AssignedInInit(Direct):
        def __init__(self) -> None:
            self.feedback_builder = None

    with pytest.raises(ConfigurationError) as assigned:
        AssignedInInit()
    assert assigned.value.code == "unknown_declared_value"
    assert "feedback_builder" in str(assigned.value)
    assert "use 'feedback' instead" in str(assigned.value)


def test_user_strategy_directly_from_optimization_strategy_keeps_own_member() -> None:
    class UserStrategy(OptimizationStrategy):
        feedback_builder: Any = None

        def __init__(self, feedback_builder: Any = None) -> None:
            self.feedback_builder = feedback_builder

    strategy = UserStrategy(feedback_builder="custom")
    assert strategy.feedback_builder == "custom"
    strategy.feedback_builder = "changed"
    assert strategy.feedback_builder == "changed"
    assert UserStrategy.feedback_builder is None


def test_history_member_names_guide_to_table_and_append_stays_unwrapped() -> None:
    with pytest.raises(TypeError) as channels:
        _call_with_old_keyword(History, channels=("summary",))
    assert "channels" in str(channels.value)
    assert "tables" in str(channels.value)

    history = History()
    with pytest.raises(AttributeError) as channel_read:
        history.channel  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
    assert "channel" in str(channel_read.value)
    assert "table" in str(channel_read.value)

    for action in (
        lambda: history.channel("summary"),  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
        lambda: _call_with_old_keyword(history.append, channel="summary", gen=1),
        lambda: _call_with_old_keyword(
            history.append_block, channel="summary", blocks={}
        ),
        lambda: _call_with_old_keyword(history.blocks, channel="summary", column="f"),
        lambda: _call_with_old_keyword(history.get, channel="summary", column="best_f"),
        lambda: _call_with_old_keyword(history.records, channel="summary"),
    ):
        with pytest.raises((AttributeError, TypeError)) as raised:
            action()
        assert "channel" in str(raised.value)
        assert "table" in str(raised.value)

    with pytest.raises(TypeError) as append_channel:
        _call_with_old_keyword(history.append, channel="summary", gen=1)
    assert str(append_channel.value) == (
        "History.append() got an unexpected keyword argument 'channel'; "
        "use 'table' instead"
    )

    assert not hasattr(History.append, "__wrapped__")
    history.append("summary", gen=1, fe=2)
    assert history.table("summary")["gen"].tolist() == [1]

    column_history = History(("summary",))
    column_history.append("summary", gen=1, channel=7)
    column_history.append(table="summary", gen=2, channel=8)
    columns = column_history.table("summary")
    assert columns["gen"].tolist() == [1, 2]
    assert columns["channel"].tolist() == [7, 8]


def test_surrogate_prediction_member_names_guide_to_quantities() -> None:
    with pytest.raises(TypeError) as channels:
        _call_with_old_keyword(SurrogatePrediction, channels={})
    assert "channels" in str(channels.value)
    assert "quantities" in str(channels.value)

    prediction = SurrogatePrediction({})
    with pytest.raises(AttributeError) as read_channels:
        prediction.channels  # ty: ignore[missing-attribute]
    assert "channels" in str(read_channels.value)
    assert "quantities" in str(read_channels.value)

    with pytest.raises(AttributeError) as read_method:
        prediction.select_channel("objective")  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
    assert "select_channel" in str(read_method.value)
    assert "select_quantity" in str(read_method.value)

    with pytest.raises(ConfigurationError) as write_channels:
        prediction.channels = {}  # ty: ignore[missing-attribute]
    assert write_channels.value.code == "unknown_declared_value"
    assert "channels" in str(write_channels.value)
    assert "quantities" in str(write_channels.value)


def test_function_and_configuration_member_names_guide_to_record_and_table(
    tmp_path: Path,
) -> None:
    for action in (
        lambda: _call_with_old_keyword(
            saealib.minimize,
            lambda x: 0.0,
            dim=2,
            lb=-1,
            ub=1,
            history_channels=("summary",),
        ),
        lambda: _call_with_old_keyword(
            saealib.maximize,
            lambda x: 0.0,
            dim=2,
            lb=-1,
            ub=1,
            history_channels=("summary",),
        ),
        lambda: _call_with_old_keyword(
            Optimizer.create_runtime, object(), history_channels=("summary",)
        ),
        lambda: _call_with_old_keyword(
            run_trial, object(), history_channels=("summary",)
        ),
        lambda: _call_with_old_keyword(
            ExperimentConfig,
            problems=[],
            algorithms=[],
            seeds=[],
            output_dir=tmp_path,
            history_channels=("summary",),
        ),
    ):
        with pytest.raises(TypeError) as raised:
            action()
        assert "history_channels" in str(raised.value)
        assert "record" in str(raised.value)

    config = ExperimentConfig(
        problems=[tmp_path / "problem.py"],
        algorithms=[AlgorithmEntry(name="a")],
        seeds=[0],
        output_dir=tmp_path,
    )
    with pytest.raises(AttributeError) as read_config:
        config.history_channels  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
    assert "history_channels" in str(read_config.value)
    assert "record" in str(read_config.value)

    result = _result_with_summary_history()
    for action in (
        lambda: _call_with_old_keyword(
            result.history_series, "best", channel="summary"
        ),
        lambda: _call_with_old_keyword(plot_history, result, "best", channel="summary"),
    ):
        with pytest.raises(TypeError) as raised:
            action()
        assert "channel" in str(raised.value)
        assert "table" in str(raised.value)


def test_wrapped_callables_keep_signatures_and_source() -> None:
    expected_parameters = {
        saealib.minimize: {"record"},
        saealib.maximize: {"record"},
        Optimizer.create_runtime: {"record"},
        run_trial: {"record"},
        ExperimentConfig: {"record"},
        History: {"tables"},
        History.append: {"table"},
        SurrogatePrediction: {"quantities"},
        Result.history_series: {"table"},
        plot_history: {"table"},
    }
    old_names = ("history_channels", "channels", "channel")
    for callable_object, names in expected_parameters.items():
        parameters = inspect.signature(callable_object).parameters
        assert names <= set(parameters)
        assert not set(old_names) & set(parameters)

    assert str(inspect.signature(History.append)) == (
        "(self, table: 'str', **columns: 'float | int') -> 'None'"
    )

    for callable_object, source_start in (
        (saealib.minimize, "def minimize("),
        (saealib.maximize, "def maximize("),
        (Optimizer.create_runtime, "def create_runtime("),
        (run_trial, "def run_trial("),
        (ExperimentConfig, "@dataclass(frozen=True)\nclass ExperimentConfig:"),
        (History, "class History:"),
        (History.append, "def append("),
        (SurrogatePrediction, "@dataclass\nclass SurrogatePrediction:"),
        (Result.history_series, "def history_series("),
        (plot_history, "def plot_history("),
    ):
        assert inspect.getsource(callable_object).lstrip().startswith(source_start)


def test_old_registered_names_guide_in_registry_and_spec_building() -> None:
    pairs = {}
    for old, new in _migration._OLD_TO_NEW.items():
        old_name = old.removeprefix("saealib.")
        new_name = new.removeprefix("saealib.")
        if (
            "." in old_name
            or old_name not in _migration._OLD_REGISTERED_NAMES
            or new_name not in _BUILTIN_REGISTRY
        ):
            continue
        pairs[old_name] = new_name
    assert len(pairs) == 62
    for old_name, new_name in pairs.items():
        for action in (
            lambda old_name=old_name: get(old_name),
            lambda old_name=old_name: build({"type": old_name, "params": {}}),
            lambda old_name=old_name: build_from_spec({"type": old_name, "params": {}}),
        ):
            with pytest.raises(ValidationError) as raised:
                action()
            message = str(raised.value)
            assert old_name in message
            assert f"use {new_name!r} (or {'saealib.' + new_name!r}) instead" in message

    with pytest.raises(ValidationError) as keyword:
        build_from_spec(
            {
                "type": "saealib.strategy.Direct",
                "params": {"feedback_builder": 1},
            }
        )
    assert "feedback_builder" in str(keyword.value)
    assert "use 'feedback' instead" in str(keyword.value)

    with pytest.raises(ValidationError) as built_keyword:
        build({"type": "strategy.Direct", "params": {"feedback_builder": 1}})
    assert "feedback_builder" in str(built_keyword.value)
    assert "use 'feedback' instead" in str(built_keyword.value)


def test_user_defined_components_keep_their_own_member_names() -> None:
    class CustomComponent(Component):
        channels = ("custom",)

        def __init__(self, feedback_builder: Any = None) -> None:
            self.feedback_builder = feedback_builder

    component = CustomComponent(feedback_builder="value")
    assert component.channels == ("custom",)
    assert component.feedback_builder == "value"


def test_acquisition_subclasses_keep_constructor_keywords_for_retired_names() -> None:
    class ByChannel(MeanPrediction):
        def __init__(self, channel: Any = None) -> None:
            super().__init__()
            self.received = channel

    class ByChannels(MeanPrediction):
        def __init__(self, *, channels: Any = None) -> None:
            super().__init__()
            self.received = channels

    class ByReadsTargets(MeanPrediction):
        def __init__(self, reads_targets: Any = None) -> None:
            super().__init__()
            self.received = reads_targets

    class Variadic(MeanPrediction):
        def __init__(self, **options: Any) -> None:
            super().__init__()
            self.options = options

    assert ByChannel(channel=1).received == 1
    assert ByChannels(channels=("value",)).received == ("value",)
    assert ByReadsTargets(reads_targets=("value",)).received == ("value",)
    assert Variadic(channel=1, channels=("value",), reads_targets=("x",)).options == {
        "channel": 1,
        "channels": ("value",),
        "reads_targets": ("x",),
    }

    with pytest.raises(TypeError) as raised:
        MeanPrediction(channel=1)
    assert "channel" in str(raised.value)
    assert "accepts and quantities" in str(raised.value)


def test_strategy_subclasses_keep_constructor_keyword_feedback_builder() -> None:
    class Explicit(Direct):
        def __init__(self, feedback_builder: Any = None) -> None:
            super().__init__()
            self.received = feedback_builder

    class Variadic(Direct):
        def __init__(self, **options: Any) -> None:
            super().__init__()
            self.options = options

    assert Explicit(feedback_builder=3).received == 3
    assert Variadic(feedback_builder=4).options == {"feedback_builder": 4}


def test_acquisition_subclass_keeps_inherited_channel_and_reads_targets() -> None:
    class Labelled:
        channel = "red"
        reads_targets = ("value",)

    class Custom(Labelled, MeanPrediction):
        pass

    custom = Custom()
    assert custom.channel == "red"
    assert custom.reads_targets == ("value",)


def test_acquisition_subclass_refuses_own_channel_and_reads_targets() -> None:
    with pytest.raises(ConfigurationError) as channel:

        class DeclaresChannel(MeanPrediction):
            channel = 0

    assert channel.value.code == "unknown_declared_value"
    assert "channel" in str(channel.value)
    assert "quantities" in str(channel.value)

    with pytest.raises(ConfigurationError) as reads_targets:

        class DeclaresReadsTargets(MeanPrediction):
            reads_targets = ("value",)

    assert reads_targets.value.code == "unknown_declared_value"
    assert "reads_targets" in str(reads_targets.value)
    assert "quantities" in str(reads_targets.value)


def test_acquisition_subclass_refuses_inherited_channels_declaration() -> None:
    class ChannelsCarrier:
        channels = ("value",)

    with pytest.raises(ConfigurationError) as raised:

        class Custom(ChannelsCarrier, MeanPrediction):
            pass

    assert raised.value.code == "unknown_declared_value"
    assert "channels" in str(raised.value)
    assert "quantities" in str(raised.value)


def test_strategy_subclass_refuses_inherited_feedback_builder_declaration() -> None:
    class FeedbackCarrier:
        feedback_builder = None

    with pytest.raises(ConfigurationError) as raised:

        class Custom(FeedbackCarrier, Direct):
            pass

    assert raised.value.code == "unknown_declared_value"
    assert "feedback_builder" in str(raised.value)
    assert "feedback" in str(raised.value)
