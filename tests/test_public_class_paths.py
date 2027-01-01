"""Public classes can be inspected and saved through their public modules."""

from __future__ import annotations

import ast
import copy
import importlib
import inspect
import json
import pickle
import pkgutil
import re
import subprocess
import sys
import textwrap
import typing
from pathlib import Path

import numpy as np
import pytest
import yaml

import saealib as sl
import saealib.registry as registry
from saealib.algorithm import GA
from saealib.comparator import (
    NSGA2,
    NSGA3,
    RNSGA2,
    EpsilonDominance,
    Hypervolume,
    Pareto,
)
from saealib.core import (
    ProblemView,
    build_from_spec,
    build_tree,
    capture_configuration,
)
from saealib.crossover import SBX, BLXAlpha
from saealib.execution.optimizer import Optimizer
from saealib.initializer import LHS
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.population import Population
from saealib.problem import Problem
from saealib.strategy import Direct
from saealib.surrogate import RBF
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.survivor_selection import Truncation
from saealib.termination import max_fe, max_gen

PUBLIC_CLASS_PATHS = (
    (sl.Optimizer, "saealib.Optimizer"),
    (GA, "saealib.algorithm.GA"),
    (SBX, "saealib.crossover.SBX"),
    (sl.Problem, "saealib.Problem"),
    (ProblemView, "saealib.core.ProblemView"),
    (sl.surrogate.manager.Local, "saealib.surrogate.manager.Local"),
    (sl.ReplaceComponent, "saealib.ReplaceComponent"),
    (sl.PredictedQuantity, "saealib.PredictedQuantity"),
)


def _private_module_paths() -> tuple[str, ...]:
    source_root = Path(sl.__file__).resolve().parent
    paths: set[str] = set()
    for path in source_root.rglob("*.py"):
        relative = path.relative_to(source_root)
        if "__pycache__" in relative.parts:
            continue
        parts = list(relative.parts)
        module_parts = [*parts[:-1], path.stem]
        if module_parts[-1] == "__init__":
            module_parts.pop()
        if not any(part.startswith("_") for part in module_parts):
            continue
        paths.add("saealib." + ".".join(module_parts))
    return tuple(sorted(paths))


def _contains_private_module(text: str) -> bool:
    for module_path in _private_module_paths():
        if re.search(
            r"(?<![A-Za-z0-9_])" + re.escape(module_path) + r"(?![A-Za-z0-9_])",
            text,
        ):
            return True
    return False


_ALLOWED_PRIVATE_SAVED_PATHS = frozenset(
    {
        "saealib.evaluation_planner._StrategyRatioPlanner",
        "saealib.evaluation_planner._StrategyTopKPlanner",
    }
)
_SAEALIB_PATH = re.compile(r"saealib(?:\.[A-Za-z_][A-Za-z0-9_]*)+")


def _forbidden_private_saved_paths(spec: object) -> list[str]:
    found = set()
    for path in _SAEALIB_PATH.findall(json.dumps(spec)):
        if path in _ALLOWED_PRIVATE_SAVED_PATHS:
            continue
        if any(part.startswith("_") for part in path.split(".")[1:]):
            found.add(path)
    return sorted(found)


def _public_modules() -> list[tuple[str, object]]:
    modules = [("saealib", sl)]
    for info in pkgutil.walk_packages(sl.__path__, "saealib."):
        if any(part.startswith("_") for part in info.name.split(".")[1:]):
            continue
        modules.append((info.name, importlib.import_module(info.name)))
    return modules


def _public_classes() -> list[type]:
    classes: dict[type, None] = {}
    for _, module in _public_modules():
        for name in getattr(module, "__all__", ()):
            value = getattr(module, name)
            if isinstance(value, type) and str(
                getattr(value, "__module__", "")
            ).startswith("saealib"):
                classes[value] = None
    return sorted(classes, key=lambda cls: (cls.__module__, cls.__qualname__))


def _public_callables() -> list[tuple[str, str, typing.Any]]:
    callables: dict[object, tuple[str, str, typing.Any]] = {}
    for module_name, module in _public_modules():
        for entry in getattr(module, "__all__", ()):
            value = getattr(module, entry)
            if not (inspect.isfunction(value) or inspect.isbuiltin(value)):
                continue
            if str(getattr(value, "__module__", "")).startswith("saealib"):
                callables[value] = (module_name, entry, value)
    return sorted(
        callables.values(),
        key=lambda item: (item[2].__module__, item[2].__qualname__),
    )


def _bundled_callable_defaults() -> list[tuple[str, str, typing.Any]]:
    callables: dict[object, tuple[str, str, typing.Any]] = {}
    for cls in _public_classes():
        try:
            parameters = inspect.signature(cls.__init__).parameters.values()
        except (TypeError, ValueError):
            continue
        for parameter in parameters:
            default = parameter.default
            if default is inspect.Parameter.empty:
                continue
            if not (inspect.isfunction(default) or inspect.isbuiltin(default)):
                continue
            if not str(getattr(default, "__module__", "")).startswith("saealib"):
                continue
            callables[default] = (cls.__module__, cls.__qualname__, default)
    return sorted(
        callables.values(),
        key=lambda item: (item[2].__module__, item[2].__qualname__),
    )


@pytest.mark.parametrize("cls", _public_classes(), ids=lambda cls: cls.__qualname__)
def test_every_public_python_class_source_starts_at_its_class_definition(
    cls: type,
) -> None:
    source = textwrap.dedent(inspect.getsource(cls)).lstrip()
    assert source.startswith(("class ", "@"))
    tree = ast.parse(source)
    assert len(tree.body) == 1
    node = tree.body[0]
    assert isinstance(node, ast.ClassDef)
    assert node.name == cls.__name__


@pytest.mark.parametrize(
    "cls",
    [
        GA,
        SBX,
        Optimizer,
        Problem,
        ProblemView,
        sl.strategy.Proposal,
        sl.strategy.ProposalResults,
        sl.comparator.Decomposition,
    ],
)
def test_public_class_type_hints_resolve(cls: type) -> None:
    assert isinstance(typing.get_type_hints(cls), dict)


@pytest.mark.parametrize(
    "cls",
    [
        SBX,
        ProblemView,
        sl.strategy.Proposal,
        sl.strategy.ProposalResults,
        sl.comparator.Decomposition,
    ],
)
def test_public_constructor_type_hints_resolve(cls: type) -> None:
    assert isinstance(typing.get_type_hints(cls.__init__), dict)


@pytest.mark.parametrize(("cls", "expected"), PUBLIC_CLASS_PATHS)
def test_representative_public_classes_resolve_through_their_public_path(
    cls: type, expected: str
) -> None:
    module_name, _, public_name = expected.rpartition(".")
    assert getattr(importlib.import_module(module_name), public_name) is cls
    assert pickle.loads(pickle.dumps(cls)) is cls


def test_public_component_instances_copy_and_pickle_by_class() -> None:
    ga = GA(
        crossover=SBX(0.5, 2.0),
        mutation=Uniform(prob_var=0.3),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )
    cases = (
        (SBX(0.5, 2.0), SBX),
        (ga, GA),
        (Population([]), Population),
    )
    for value, cls in cases:
        duplicates = (
            copy.copy(value),
            copy.deepcopy(value),
            pickle.loads(pickle.dumps(value)),
        )
        for duplicate in duplicates:
            assert type(duplicate) is cls


def test_saved_config_spec_uses_public_class_paths_and_rebuilds(
    tmp_path: Path,
) -> None:
    configuration = capture_configuration(build_tree(SBX(0.5, 2.0)))
    spec = configuration.to_spec()
    assert spec["type"] == "saealib.crossover.SBX"
    path = tmp_path / "configuration.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    rebuilt = build_from_spec(json.loads(path.read_text(encoding="utf-8")))
    assert type(rebuilt) is SBX
    assert rebuilt.prob == pytest.approx(0.5)
    assert rebuilt.eta == pytest.approx(2.0)


def test_saved_preset_writes_public_names_and_reloads(tmp_path: Path) -> None:
    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    ga = GA(
        crossover=SBX(0.5, 2.0),
        mutation=Uniform(prob_var=0.3),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=ga),
        initializer=LHS(4, 2),
        termination=max_gen(1),
    )
    path = sl.save_preset(optimizer, tmp_path / "preset.yaml")
    text = path.read_text(encoding="utf-8")
    assert "algorithm.GA" in text
    assert "crossover.SBX" in text
    assert not _contains_private_module(text)
    loaded = sl.load_preset(path)
    rebuilt = Optimizer(problem, **loaded)
    strategy = rebuilt.strategy
    assert type(strategy).__name__ == "Direct"
    assert type(strategy.algorithm) is GA
    assert type(strategy.algorithm.crossover) is SBX
    assert type(strategy.algorithm.mutation) is Uniform


def _registered_component(name: str, target: type) -> object:
    if name == "algorithm.GA":
        return target(
            crossover=BLXAlpha(0.5, 0.5),
            mutation=Uniform(),
            parent_selection=Sequential(),
            survivor_selection=Truncation(),
        )
    if name == "algorithm.DE":
        from saealib.algorithm.de import RandomBase
        from saealib.crossover import Binomial

        return target(RandomBase(), 1, Binomial(rate=0.9), F=0.5)
    if name == "algorithm.EnsembleDE":
        from saealib.algorithm.de import CoDEAllocation, RandomBase, Variant
        from saealib.crossover import Binomial

        return target(
            [Variant(RandomBase(), 1, Binomial(), F=0.5)],
            CoDEAllocation(),
        )
    if name == "algorithm.de.Variant":
        from saealib.algorithm.de import RandomBase
        from saealib.crossover import Binomial

        return target(RandomBase(), 1, Binomial(), F=0.5)
    if name == "crossover.BLXAlpha":
        return target(prob=0.5, alpha=0.5)
    if name == "evaluation_planner.Ratio":
        return target(ratio=0.5)
    if name == "evaluation_planner.TopK":
        return target(k=2)
    if name == "strategy.GenerationBased":
        return target(gen_ctrl=1)
    if name == "strategy.PreSelection":
        return target(n_candidates=10, n_select=2)
    if name == "surrogate.RBF":
        return target(kernel=Gaussian())
    if name == "surrogate.manager.Local":
        return target(surrogate=RBF(kernel=Gaussian()))
    if name == "surrogate.manager.Single":
        return target(surrogate=RBF(kernel=Gaussian()), targets=("f",))
    if name == "termination.Termination":
        return target(max_fe(1))
    return target()


def test_saved_specs_of_every_registered_component_are_public_and_reload() -> None:
    names = sorted(registry._BUILTIN_REGISTRY)
    assert names
    for name in names:
        target = registry.get(name)
        value = (
            _registered_component(name, target) if isinstance(target, type) else target
        )
        spec = registry.to_spec(value)
        assert not _contains_private_module(json.dumps(spec)), name
        assert not _forbidden_private_saved_paths(spec), name
        saved = yaml.safe_load(yaml.safe_dump(spec, sort_keys=False))
        rebuilt = registry.build(saved)
        if isinstance(target, type):
            assert type(rebuilt) is target, name
        else:
            assert rebuilt is target, name


def test_saved_specs_of_every_bundled_callable_use_public_paths_and_reload() -> None:
    callables = _public_callables()
    assert any(
        module_name == "saealib.benchmarks" and entry == "sphere"
        for module_name, entry, _ in callables
    )
    for module_name, entry, value in callables:
        spec = registry.to_spec(value)
        assert set(spec) == {"callable"}, (module_name, entry, spec)
        assert not _forbidden_private_saved_paths(spec), (module_name, entry, spec)
        saved = yaml.safe_load(yaml.safe_dump(spec, sort_keys=False))
        assert registry.build(saved) is value, (module_name, entry)


def test_lazy_root_callable_uses_root_public_path_without_root_access() -> None:
    script = (
        "import importlib, sys\n"
        "from saealib.registry import to_spec\n"
        "module = importlib.import_module('saealib._defaults._presets')\n"
        "load_preset = module.load_preset\n"
        "assert 'load_preset' not in sys.modules['saealib'].__dict__\n"
        "assert to_spec(load_preset) == {'callable': 'saealib.load_preset'}\n"
    )
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=60)


def test_bundled_callable_defaults_use_public_paths_and_reload() -> None:
    callables = _bundled_callable_defaults()
    assert any(value is sl.non_dominated_sort for _, _, value in callables)
    for module_name, class_name, value in callables:
        spec = registry.to_spec(value)
        assert not _forbidden_private_saved_paths(spec), (module_name, class_name)
        saved = yaml.safe_load(yaml.safe_dump(spec, sort_keys=False))
        assert registry.build(saved) is value, (module_name, class_name)


def test_saved_comparator_specs_use_public_sorter_paths_and_reload() -> None:
    reference_points = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    comparators = (
        Pareto(),
        NSGA2(),
        Hypervolume(),
        NSGA3(reference_points),
        RNSGA2(reference_points),
        EpsilonDominance(0.5),
    )
    for comparator in comparators:
        spec = registry.to_spec(comparator)
        assert not _forbidden_private_saved_paths(spec), type(comparator).__name__
        assert spec["params"]["sorter"] == {"callable": "saealib.non_dominated_sort"}
        saved = yaml.safe_load(yaml.safe_dump(spec, sort_keys=False))
        rebuilt = registry.build(saved)
        assert type(rebuilt) is type(comparator)
        assert rebuilt.sorter is sl.non_dominated_sort
