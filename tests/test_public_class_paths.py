"""Public classes display, pickle, and save through their public modules."""

from __future__ import annotations

import copy
import importlib
import json
import pickle
import pkgutil
from pathlib import Path

import numpy as np
import pytest

import saealib as sl
from saealib.algorithm import GA
from saealib.core import (
    ProblemView,
    build_from_spec,
    build_tree,
    capture_configuration,
)
from saealib.crossover import SBX
from saealib.execution.optimizer import Optimizer
from saealib.initializer import LHS
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.population import Population
from saealib.problem import Problem
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation
from saealib.termination import max_gen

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


def _public_modules() -> list[tuple[str, object]]:
    modules = [("saealib", sl)]
    for info in pkgutil.walk_packages(sl.__path__, "saealib."):
        if any(part.startswith("_") for part in info.name.split(".")[1:]):
            continue
        modules.append((info.name, importlib.import_module(info.name)))
    return modules


def test_public_classes_name_one_of_their_public_modules() -> None:
    exports: dict[type, set[str]] = {}
    for module_name, module in _public_modules():
        for name in getattr(module, "__all__", ()):
            value = getattr(module, name)
            if isinstance(value, type) and value.__module__.startswith("saealib"):
                exports.setdefault(value, set()).add(module_name)
    assert exports
    wrong = {
        f"{value.__module__}.{value.__qualname__}": sorted(modules)
        for value, modules in exports.items()
        if value.__module__ not in modules
    }
    assert not wrong


@pytest.mark.parametrize(("cls", "expected"), PUBLIC_CLASS_PATHS)
def test_representative_public_classes_show_their_canonical_path(
    cls: type, expected: str
) -> None:
    module_name, _, public_name = expected.rpartition(".")
    assert cls.__module__ == module_name
    assert repr(cls) == f"<class '{expected}'>"
    assert getattr(importlib.import_module(module_name), public_name) is cls


@pytest.mark.parametrize(("cls", "expected"), PUBLIC_CLASS_PATHS)
def test_public_classes_pickle_through_their_canonical_path(
    cls: type, expected: str
) -> None:
    assert pickle.loads(pickle.dumps(cls)) is cls


def test_public_component_instances_copy_and_pickle_by_canonical_class() -> None:
    ga = GA(
        crossover=SBX(0.5, 2.0),
        mutation=Uniform(prob_var=0.3),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )
    cases = (
        (SBX(0.5, 2.0), SBX, "saealib.crossover"),
        (ga, GA, "saealib.algorithm"),
        (Population([]), Population, "saealib"),
    )
    for value, cls, module_name in cases:
        assert cls.__module__ == module_name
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
    assert "saealib.algorithm._ga" not in text
    loaded = sl.load_preset(path)
    rebuilt = Optimizer(problem, **loaded)
    strategy = rebuilt.strategy
    assert type(strategy).__name__ == "Direct"
    assert type(strategy.algorithm) is GA
    assert type(strategy.algorithm.crossover) is SBX
    assert type(strategy.algorithm.mutation) is Uniform
