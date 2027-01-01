"""Superseded public spellings fail with their current location."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import inspect
import pickle
from pathlib import Path

import pytest

import saealib
from saealib._migration import (
    _LITERAL_PREFIX,
    _NO_LONGER_PUBLIC,
    _OLD_TO_NEW,
    _replacement_for,
)

_SOURCE_ROOT = Path(saealib.__file__).resolve().parent
_NAMES = {old: new for old, new in _OLD_TO_NEW.items() if old.startswith("saealib.")}
_LITERALS = {old: new for old, new in _NAMES.items() if new.startswith(_LITERAL_PREFIX)}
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


@pytest.mark.parametrize(("old", "new"), sorted(_LITERALS.items()))
def test_removed_string_constants_name_their_literal(old: str, new: str) -> None:
    literal = new.removeprefix(_LITERAL_PREFIX)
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
    assert _replacement_for(old) == new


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
        assert old_path in _NO_LONGER_PUBLIC
        assert current_path in _NO_LONGER_PUBLIC
        assert _replacement_for(old_path) is None
        assert _replacement_for(current_path) is None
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
    assert _replacement_for(old_module) is None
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
