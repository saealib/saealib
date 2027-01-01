"""User-facing component names in messages use public module paths."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import saealib as sl
from saealib._component_names import _component_name
from saealib.crossover import Crossover
from saealib.exceptions import ValidationError


@pytest.mark.parametrize(
    ("component", "expected"),
    [
        (sl.crossover.Uniform, "crossover.Uniform"),
        (sl.mutation.Uniform, "mutation.Uniform"),
        (sl.crossover.Categorical, "crossover.Categorical"),
        (sl.mutation.Categorical, "mutation.Categorical"),
        (sl.crossover.Deap, "crossover.Deap"),
        (sl.mutation.Deap, "mutation.Deap"),
        (sl.crossover.Post, "crossover.Post"),
        (sl.mutation.Post, "mutation.Post"),
        (sl.algorithm.GA, "algorithm.GA"),
        (sl.algorithm.Pymoo, "algorithm.Pymoo"),
        (sl.crossover.Pymoo, "crossover.Pymoo"),
        (sl.mutation.Pymoo, "mutation.Pymoo"),
        (sl.comparator.Decomposition, "comparator.Decomposition"),
        (sl.decomposition.Decomposition, "decomposition.Decomposition"),
        (sl.comparator.WeightedSum, "comparator.WeightedSum"),
        (sl.decomposition.WeightedSum, "decomposition.WeightedSum"),
        (sl.comparator.Pareto, "comparator.Pareto"),
        (sl.comparator.dominator.Pareto, "comparator.dominator.Pareto"),
        (sl.mutation.Gaussian, "mutation.Gaussian"),
        (sl.surrogate.rbf_kernel.Gaussian, "surrogate.rbf_kernel.Gaussian"),
        (sl.surrogate.manager.Local, "surrogate.manager.Local"),
    ],
)
def test_library_components_have_public_kind_paths(
    component: type, expected: str
) -> None:
    assert _component_name(component) == expected
    assert "saealib." not in expected
    assert "sl." not in expected


def test_custom_component_keeps_its_class_name() -> None:
    class MyCrossover(Crossover):
        def crossover_batch(
            self,
            parents_batch: np.ndarray,
            bounds: tuple[np.ndarray, np.ndarray] | None = None,
            rng: np.random.Generator | None = None,
        ) -> np.ndarray:
            return parents_batch

    assert _component_name(MyCrossover) == "MyCrossover"
    assert _component_name(MyCrossover()) == "MyCrossover"


def test_error_messages_use_public_component_paths() -> None:
    with pytest.raises(TypeError, match=r"^mutation\.Uniform takes prob="):
        sl.mutation.Uniform(0.5)
    with pytest.raises(ValidationError, match=r"^acquisition\.MeanPrediction\.weights"):
        sl.acquisition.MeanPrediction(weights=[-1.0])
    with pytest.raises(
        ValidationError,
        match=r"^surrogate\.rbf_kernel\.Gaussian\.length_scale is unresolved",
    ):
        sl.surrogate.rbf_kernel.Gaussian().evaluate(np.zeros((1, 1)))


def test_importing_saealib_does_not_compute_public_class_names() -> None:
    script = (
        "import sys\n"
        "import saealib\n"
        "names = sys.modules['saealib._component_names']\n"
        "assert 'saealib.core' not in sys.modules\n"
        "assert not names._MODULE_NAMES\n"
        "assert not names._NAMES\n"
    )
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=60)


def test_public_class_paths_do_not_depend_on_core_import_order() -> None:
    script = (
        "import json, sys\n"
        "if sys.argv[1] == 'core-first':\n"
        "    import saealib.core\n"
        "from saealib import Optimizer\n"
        "from saealib._component_names import _class_path\n"
        "from saealib.component.position import Attribute, Position\n"
        "from saealib.crossover import SBX\n"
        "print(json.dumps({\n"
        "    'Attribute': _class_path(Attribute),\n"
        "    'Optimizer': _class_path(Optimizer),\n"
        "    'Position': _class_path(Position),\n"
        "    'SBX': _class_path(SBX),\n"
        "}))\n"
    )
    outputs = [
        json.loads(
            subprocess.run(
                [sys.executable, "-B", "-c", script, order],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout
        )
        for order in ("no-core-first", "core-first")
    ]
    assert outputs == [
        {
            "Attribute": "saealib.core.Attribute",
            "Optimizer": "saealib.Optimizer",
            "Position": "saealib.core.Position",
            "SBX": "saealib.crossover.SBX",
        },
        {
            "Attribute": "saealib.core.Attribute",
            "Optimizer": "saealib.Optimizer",
            "Position": "saealib.core.Position",
            "SBX": "saealib.crossover.SBX",
        },
    ]
