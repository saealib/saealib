"""Public package layout, root access, and implementation-module boundaries."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

import saealib

SOURCE_ROOT = Path(saealib.__file__).resolve().parent

PUBLIC_PACKAGES = {
    "acquisition": "ExpectedImprovement",
    "algorithm": "GA",
    "benchmarks": "sphere",
    "callback": "CallbackManager",
    "comparator": "Comparator",
    "component": "Component",
    "controller": "Controller",
    "core": "OptimizationState",
    "crossover": "SBX",
    "decomposition": "Decomposition",
    "evaluation_planner": "EvaluateAll",
    "evaluator": "Serial",
    "execution": "Runtime",
    "experiment": "ExperimentConfig",
    "feedback": "TrueOnly",
    "indicators": "hypervolume",
    "initializer": "LHS",
    "mutation": "Uniform",
    "parent_selection": "Tournament",
    "population": "Population",
    "problem": "Problem",
    "registry": "register",
    "repair": "repair_clipping",
    "space": "VectorSpace",
    "strategy": "Direct",
    "surrogate": "RBF",
    "survivor_selection": "Truncation",
    "transform": "BoundsScaling",
    "transition": "Transition",
    "variables": "ContinuousVariable",
    "viz": "plot_result",
}

PRIVATE_MODULES = (
    "saealib._defaults",
    "saealib._observations",
    "saealib._rules",
    "saealib._rng",
    "saealib._wrappers",
    "saealib.acquisition._kernels",
    "saealib.component._bindings",
    "saealib.component._pending",
    "saealib.component._representation",
    "saealib.comparator._comparator",
    "saealib.comparator._nds",
    "saealib.execution._archive_rows",
    "saealib.execution._composition_defaults",
    "saealib.execution._nested_optimization",
    "saealib.execution._component_streams",
    "saealib.execution._fidelity_continuation",
    "saealib.execution._history_recording",
    "saealib.execution._step_execution",
    "saealib.execution._event_translation",
    "saealib.execution._event_delivery",
    "saealib.execution._true_evaluations",
    "saealib.execution._random_streams",
    "saealib.execution._row_recording",
    "saealib.execution.preparation._components",
    "saealib.execution.preparation._delivery",
    "saealib.execution.preparation._flow",
    "saealib.execution.preparation._problem_hooks",
    "saealib.execution.preparation._provenance",
    "saealib.execution.preparation._report",
    "saealib.execution.preparation._representation",
    "saealib.execution.preparation._requirements",
    "saealib.surrogate._learning",
    "saealib.surrogate._manager",
)

REMOVED_PUBLIC_MODULES = (
    "saealib.operators",
    "saealib.algorithms",
    "saealib.comparators",
    "saealib.controllers",
    "saealib.evaluators",
    "saealib.initializers",
    "saealib.planning",
    "saealib.selection",
    "saealib.strategies",
    "saealib.transforms",
    "saealib.surrogate.accuracy",
    "saealib.surrogate.learning",
    "saealib.surrogate.rbf_kernels",
    "saealib.surrogate.single",
    "saealib.surrogate.switching",
    "saealib.policies",
    "saealib.utils",
    "saealib.defaults",
    "saealib.wrappers",
    "saealib.acquisition.kernels",
    "saealib.component.bindings",
    "saealib.component.pending",
    "saealib.component.representation",
    "saealib.execution.driver",
    "saealib.execution.driving",
    "saealib.execution.ledger",
    "saealib.execution.bindings",
    "saealib.execution.branch",
    "saealib.execution.component_streams",
    "saealib.execution.event_translation",
    "saealib.execution.random_streams",
    "saealib.execution.archive_rows",
    "saealib.execution.continuation",
    "saealib.execution.driven_history",
    "saealib.execution.events",
    "saealib.execution.evaluator",
    "saealib.execution.initializer",
    "saealib.execution.preparation.components",
    "saealib.execution.preparation.delivery",
    "saealib.execution.preparation.problem_hooks",
    "saealib.execution.preparation.provenance",
    "saealib.execution.preparation.representation",
    "saealib.execution.preparation.requirements",
    "saealib.execution.preparation.uncertainty",
    "saealib.acquisition.archive_based",
    "saealib.acquisition.batch",
    "saealib.acquisition.ehvi",
    "saealib.acquisition.ei",
    "saealib.acquisition.lcb",
    "saealib.acquisition.mean",
    "saealib.acquisition.parego",
    "saealib.acquisition.pof",
    "saealib.acquisition.smsego",
    "saealib.acquisition.uncertainty",
    "saealib.acquisition.winrate",
    "saealib.benchmarks.dtlz",
    "saealib.benchmarks.singleobj",
    "saealib.benchmarks.zdt",
    "saealib.callback.events",
    "saealib.callback.handlers",
    "saealib.callback.manager",
    "saealib.crossover.crossover",
    "saealib.crossover.deap_crossover",
    "saealib.crossover.order",
    "saealib.crossover.pymoo_crossover",
    "saealib.indicators.weight_vectors",
    "saealib.mutation.deap_mutation",
    "saealib.mutation.mutation",
    "saealib.mutation.pymoo_mutation",
    "saealib.mutation.representation",
    "saealib.population.archive",
    "saealib.population.population",
    "saealib.problem.problem",
    "saealib.problem.pymoo_problem",
    "saealib.problem.view",
    "saealib.repair.repair",
    "saealib.space.object_space",
    "saealib.space.permutation",
    "saealib.space.representation",
    "saealib.space.sequence",
    "saealib.space.services",
    "saealib.space.space",
    "saealib.space.vector",
    "saealib.surrogate.per_objective",
    "saealib.surrogate.prediction",
    "saealib.surrogate.rbf",
    "saealib.surrogate.sklearn_surrogate",
    "saealib.surrogate.torch_surrogate",
)

REMOVED_ALIASES = {"ThreadPoolEvaluator", "ColumnSpec", "StateCodec"}


def _is_importable_module(name: str) -> bool:
    """Return whether ``name`` resolves to an importable module, not a namespace."""
    spec = importlib.util.find_spec(name)
    return spec is not None and (spec.origin is not None or spec.loader is not None)


def _removed_module_residue(name: str) -> list[Path]:
    """Return source-tree entries left at a removed public module path."""
    relative = name.removeprefix("saealib.")
    path = SOURCE_ROOT.joinpath(*relative.split("."))
    found: list[Path] = []
    module_file = path.with_suffix(".py")
    if module_file.exists():
        found.append(module_file)
    if path.is_dir():
        for entry in sorted(path.rglob("*")):
            if "__pycache__" in entry.relative_to(path).parts:
                continue
            found.append(entry)
    return found


OBSERVATION_CONSTANTS = {
    "TRUE",
    "SURROGATE",
    "HUMAN",
    "SIMULATOR",
    "IMPUTED",
    "OK",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OBJECTIVE",
    "CONSTRAINT",
    "CV",
    "FEATURE",
    "BEHAVIOR",
    "COST",
}


def _public_package_modules() -> list[str]:
    return sorted(saealib._SUBPACKAGES)


def test_fresh_interpreter_rejects_no_optional_dependency_and_reaches_public_packages():
    package_checks = "\n".join(
        f"assert getattr(sl, {name!r}).__name__ == 'saealib.{name}'\n"
        f"assert hasattr(getattr(sl, {name!r}), {attr!r})"
        for name, attr in sorted(PUBLIC_PACKAGES.items())
    )
    script = (
        "import sys\n"
        "import saealib as sl\n"
        f"{package_checks}\n"
        "assert not hasattr(sl, 'TRUE') and not hasattr(sl, 'SURROGATE')\n"
        "assert callable(sl.load_preset) and callable(sl.save_preset)\n"
        "optional = ('sklearn', 'pymoo', 'deap', 'torch', 'h5py', "
        "'matplotlib', 'joblib', 'rich', 'tqdm')\n"
        "loaded = [name for name in optional if any(\n"
        "    module == name or module.startswith(name + '.')\n"
        "    for module in sys.modules)]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


def test_root_exports_stub_and_package_list_are_synchronized():
    exports = saealib.__all__
    assert len(exports) == len(set(exports))
    assert dir(saealib) == sorted(exports)
    assert set(saealib._LAZY_EXPORTS) <= set(exports)
    assert set(saealib._SUBPACKAGES) <= set(exports)
    assert set(saealib._SUBPACKAGES) == set(PUBLIC_PACKAGES)
    assert set(exports).isdisjoint(OBSERVATION_CONSTANTS)
    assert all(not hasattr(saealib, name) for name in OBSERVATION_CONSTANTS)
    assert {"load_preset", "save_preset"} <= set(exports)
    assert not any(name.startswith("_") for name in exports)
    for name in exports:
        assert hasattr(saealib, name), f"{name} is listed but does not resolve"

    stub = Path(saealib.__file__).with_suffix(".pyi")
    nodes = ast.parse(stub.read_text(encoding="utf-8")).body
    stub_all = next(
        ast.literal_eval(node.value)
        for node in nodes
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        )
    )
    assert sorted(stub_all) == sorted(exports)

    stub_sources: dict[str, tuple[str, str]] = {}
    for node in nodes:
        if not isinstance(node, ast.ImportFrom) or node.module is None:
            continue
        for alias in node.names:
            stub_sources[alias.asname or alias.name] = (node.module, alias.name)
    assert set(exports) <= set(stub_sources)
    for package in PUBLIC_PACKAGES:
        assert stub_sources[package] == ("saealib", package)
    for name in exports:
        module_name, imported_name = stub_sources[name]
        module = importlib.import_module(module_name)
        assert getattr(module, imported_name) is getattr(saealib, name), name


def test_single_public_path_and_removed_alias_routes():
    owners: dict[str, list[str]] = defaultdict(list)
    for packagename in saealib._SUBPACKAGES:
        package = importlib.import_module(f"saealib.{packagename}")
        namespace = getattr(package, "__all__", ())
        assert not any(name.startswith("_") for name in namespace)
        for name in namespace:
            owners[name].append(packagename)
    duplicates = {
        name: sorted(modules) for name, modules in owners.items() if len(modules) > 1
    }
    assert duplicates == {
        "Categorical": ["crossover", "mutation"],
        "Deap": ["crossover", "mutation"],
        "Decomposition": ["comparator", "decomposition"],
        "Post": ["crossover", "mutation"],
        "Pymoo": ["algorithm", "crossover", "mutation"],
        "Random": ["initializer", "parent_selection"],
        "Uniform": ["crossover", "mutation"],
        "WeightedSum": ["comparator", "decomposition"],
    }
    assert not (set(duplicates) & set(saealib.__all__))
    for name, modules in owners.items():
        for packagename in modules:
            package = importlib.import_module(f"saealib.{packagename}")
            if hasattr(saealib, name):
                assert getattr(saealib, name) is getattr(package, name)

    for alias in REMOVED_ALIASES:
        assert not hasattr(saealib, alias)
        assert alias not in saealib.__all__
        for packagename in saealib._SUBPACKAGES:
            package = importlib.import_module(f"saealib.{packagename}")
            assert not hasattr(package, alias), f"{packagename}.{alias}"
    assert hasattr(saealib.core, "CandidateIds")
    with pytest.raises(ImportError) as raised:
        importlib.util.find_spec("saealib.identity")
    assert "saealib.core" in str(raised.value)
    assert not hasattr(saealib.population, "CandidateIds")
    assert not hasattr(
        importlib.import_module("saealib.population._population"), "CandidateIds"
    )
    assert not hasattr(saealib.core, "PopulationAttribute")
    assert saealib.PopulationAttribute is saealib.population.PopulationAttribute


def test_base_classes_live_beside_their_concrete_components():
    import saealib.algorithm.base as algorithm_base
    import saealib.initializer.base as initializer_base
    import saealib.strategy.base as strategy_base

    assert saealib.algorithm.Algorithm is algorithm_base.Algorithm
    assert saealib.strategy.OptimizationStrategy is strategy_base.OptimizationStrategy
    assert saealib.initializer.Initializer is initializer_base.Initializer
    for name in ("Algorithm", "OptimizationStrategy", "Initializer", "GA"):
        assert name not in saealib.__all__
        assert name not in saealib._LAZY_EXPORTS
        assert not hasattr(saealib, name)
    assert issubclass(saealib.algorithm.GA, saealib.algorithm.Algorithm)
    assert issubclass(saealib.strategy.Direct, saealib.strategy.OptimizationStrategy)
    for name in (
        "IndividualBased",
        "GenerationBased",
        "PreSelection",
        "SteadyState",
    ):
        assert issubclass(
            getattr(saealib.strategy, name), saealib.strategy.OptimizationStrategy
        )
        assert not hasattr(saealib, name)
    for name in (
        "Genome",
        "LHS",
        "Random",
        "Sobol",
    ):
        assert issubclass(
            getattr(saealib.initializer, name), saealib.initializer.Initializer
        )
        assert not hasattr(saealib, name)
    optimizer = importlib.import_module("saealib.execution.optimizer")
    assert not hasattr(optimizer, "OptimizationStrategy")
    assert not hasattr(optimizer, "Initializer")


def test_private_module_boundaries_and_removed_public_modules():
    assert all(importlib.util.find_spec(name) is not None for name in PRIVATE_MODULES)
    migration = importlib.import_module("saealib._migration")
    for name in REMOVED_PUBLIC_MODULES:
        replacement = migration._replacement_for(name)
        if name in migration._NO_LONGER_PUBLIC:
            assert replacement is None
            with pytest.raises(ImportError, match="no longer public"):
                importlib.util.find_spec(name)
        elif replacement is None:
            assert not _is_importable_module(name), name
        else:
            with pytest.raises(ImportError) as raised:
                importlib.util.find_spec(name)
            assert replacement in str(raised.value)
        assert not _removed_module_residue(name), name
    allowed_private_lazy = {"saealib._observations", "saealib._defaults._presets"}
    for name, module_name in saealib._LAZY_EXPORTS.items():
        if any(part.startswith("_") for part in module_name.split(".")[1:]):
            assert module_name in allowed_private_lazy, (name, module_name)

    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        relative = path.relative_to(SOURCE_ROOT)
        if "__pycache__" in relative.parts:
            continue
        if any(part.startswith("_") for part in relative.parts[:-1]):
            continue
        if path.name.startswith("_"):
            continue
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        public_definitions: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not node.name.startswith("_"):
                    public_definitions.append(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and not target.id.startswith("_"):
                        public_definitions.append(target.id)
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and not node.target.id.startswith("_")
            ):
                public_definitions.append(node.target.id)
        if not public_definitions:
            namespace = next(
                (
                    ast.literal_eval(node.value)
                    for node in tree.body
                    if isinstance(node, ast.Assign)
                    and any(
                        isinstance(target, ast.Name) and target.id == "__all__"
                        for target in node.targets
                    )
                ),
                None,
            )
            assert namespace, (
                f"{relative} is a public module with only private definitions"
            )
            assert not any(name.startswith("_") for name in namespace)


def test_literal_logger_names_use_public_module_paths():
    pattern = re.compile(
        r"""logging\.getLogger\(\s*["'](saealib(?:\.[^"']+)*)["']\s*\)"""
    )
    private: list[str] = []
    for root in (SOURCE_ROOT, SOURCE_ROOT.parents[1] / "examples"):
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            for match in pattern.finditer(path.read_text(encoding="utf-8")):
                name = match.group(1)
                if any(part.startswith("_") for part in name.split(".")):
                    private.append(f"{path}: {name}")
    assert not private


def test_old_public_names_live_only_in_the_migration_module():
    migration = importlib.import_module("saealib._migration")
    table = dict(migration._OLD_TO_NEW)
    member_names = set(migration._MEMBER_RENAMES)
    problem_member_names = {
        name
        for name, scopes in migration._MEMBER_RENAMES.items()
        if set(scopes) == {"problem"}
    }
    generic_member_names = {"channel", "channels"} & member_names
    # Current public modules and live member names cannot be treated as retired
    # strings when bare words are scanned across the source tree.
    live_member_names = set(saealib._SUBPACKAGES) | {"eps_cv", "surrogate_manager"}
    retired_member_names = (
        member_names - generic_member_names - problem_member_names - live_member_names
    )
    for old in retired_member_names:
        table[old] = "renamed member"
    assert table
    assert all(old != new for old, new in table.items())
    pattern = re.compile(
        r"(?<![A-Za-z0-9_.])("
        + "|".join(re.escape(old) for old in sorted(table, key=len, reverse=True))
        + r")(?![A-Za-z0-9_.])"
    )
    migration_path = SOURCE_ROOT / "_migration.py"
    found: dict[str, list[str]] = {}
    for path in sorted(SOURCE_ROOT.rglob("*")):
        if path == migration_path or path.suffix not in (".py", ".pyi"):
            continue
        if "__pycache__" in path.relative_to(SOURCE_ROOT).parts:
            continue
        source = path.read_text(encoding="utf-8")
        matches = sorted(set(pattern.findall(source)))
        if matches:
            found[str(path.relative_to(SOURCE_ROOT))] = matches
        if generic_member_names:
            tree = ast.parse(source)
            exact = sorted(
                {
                    node.value
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and node.value in generic_member_names
                }
            )
            if exact:
                found.setdefault(str(path.relative_to(SOURCE_ROOT)), []).extend(
                    f"literal:{name}" for name in exact
                )
    assert not found
