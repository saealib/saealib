"""Documented MOEA/D examples, guards, and sample script run."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import saealib as sl
from saealib.exceptions import ConfigurationError, ValidationError

_DOCS = Path(__file__).resolve().parents[2] / "docs"
_ROOT = Path(__file__).resolve().parents[2]
_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
_FENCE = re.compile(r"```.*?```", re.DOTALL)
_SL_NAME = re.compile(
    r"(?<![A-Za-z0-9_])sl\.[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)


def _block(language: str, needle: str) -> str:
    path = _DOCS / language / "algorithms" / "moead.md"
    text = path.read_text(encoding="utf-8")
    matches = [block for block in _BLOCK.findall(text) if needle in block]
    assert len(matches) == 1, f"{language}: {needle!r} matched {len(matches)}"
    return matches[0]


def _exec(language: str, needle: str) -> dict[str, Any]:
    block = _block(language, needle)
    namespace: dict[str, Any] = {"__name__": "docpage"}
    exec(compile(block, f"{language}/algorithms/moead.md", "exec"), namespace)
    return namespace


@pytest.mark.parametrize("language", ["en", "ja"])
def test_documented_original_moead_example_runs(language: str, checked_runtime) -> None:
    optimizer = _exec(language, "def build_optimizer()")["build_optimizer"]()
    algorithm = optimizer.strategy.algorithm
    assert isinstance(algorithm, sl.algorithm.MOEAD)
    assert isinstance(algorithm.variation, sl.algorithm.moead.GeneticVariation)
    assert isinstance(algorithm.decomposition, sl.decomposition.Tchebycheff)
    assert algorithm.max_replaced is None
    assert algorithm.weights.flags.writeable is False
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    assert result.fe > 0
    _, front_f = result.front()
    assert len(front_f) > 0
    assert np.all(np.isfinite(front_f))


@pytest.mark.parametrize("language", ["en", "ja"])
def test_documented_differential_recipe_runs(language: str, checked_runtime) -> None:
    optimizer = _exec(language, "def build_differential_optimizer()")[
        "build_differential_optimizer"
    ]()
    algorithm = optimizer.strategy.algorithm
    assert isinstance(algorithm, sl.algorithm.MOEAD)
    assert isinstance(algorithm.variation, sl.algorithm.moead.DifferentialVariation)
    assert algorithm.n_neighbors == 20
    assert algorithm.neighbor_mating_prob == pytest.approx(0.9)
    assert algorithm.max_replaced == 2
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    assert result.fe > 0
    assert np.all(np.isfinite(result.f))


@pytest.mark.parametrize("language", ["en", "ja"])
def test_documented_weight_helper_makes_valid_tables(language: str) -> None:
    namespace = _exec(language, "weights = sl.uniform_weight_vectors")
    three = namespace["weights"]
    two = sl.uniform_weight_vectors(n_obj=2, n_divisions=3)
    assert two.shape == (4, 2)
    np.testing.assert_allclose(two.sum(axis=1), 1.0)
    assert three.shape == (6, 3)
    np.testing.assert_allclose(three.sum(axis=1), 1.0)
    assert np.all(three >= 0.0)


@pytest.mark.parametrize("language", ["en", "ja"])
def test_documented_runtime_decomposition_switch_uses_set_parameter(
    language: str, checked_runtime
) -> None:
    namespace = _exec(language, "def build_optimizer()")
    optimizer = namespace["build_optimizer"]()
    switch = _exec(language, "def switch_decomposition")["switch_decomposition"]
    with checked_runtime(optimizer, seed=0, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        placed_before = runtime.optimizer.strategy.algorithm
        switch(runtime)
        runtime.step()
        placed = runtime.optimizer.strategy.algorithm
    assert placed is placed_before
    assert isinstance(placed.decomposition, sl.decomposition.PBI)
    assert placed.decomposition.theta == pytest.approx(4.0)
    assert len(runtime.optimizer.observation.population) > 0


@pytest.mark.parametrize("language", ["en", "ja"])
def test_documented_custom_decomposition_saves_and_loads_preset(
    language: str, tmp_path: Path
) -> None:
    namespace = _exec(language, "class SquaredDeviation")
    path = tmp_path / f"{language}-moead.yaml"
    namespace["save_custom_decomposition"](path)
    text = path.read_text(encoding="utf-8")
    assert "type: decomposition.SquaredDeviation" in text
    loaded = sl.load_preset(path)
    restored = sl.Optimizer(sl.benchmarks.zdt1(n_var=3), **loaded)
    algorithm = restored.strategy.algorithm
    assert isinstance(algorithm, sl.algorithm.MOEAD)
    assert isinstance(algorithm.decomposition, namespace["SquaredDeviation"])


@pytest.mark.parametrize("language", ["en", "ja"])
def test_documented_moead_public_names_resolve(language: str) -> None:
    path = _DOCS / language / "algorithms" / "moead.md"
    text = path.read_text(encoding="utf-8")
    prose = _FENCE.sub("", text)
    for name in sorted(set(_SL_NAME.findall(prose))):
        target: object = sl
        for part in name.removeprefix("sl.").split("."):
            assert hasattr(target, part), f"{language}: {name} is missing"
            target = getattr(target, part)


def test_documented_moead_guards() -> None:
    weights = np.array([[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]])
    variation = sl.algorithm.moead.GeneticVariation(
        sl.crossover.SBX(prob=0.9, eta=15.0),
        sl.mutation.Polynomial(eta=20.0, prob_var=0.3),
    )
    algorithm = sl.algorithm.MOEAD(weights, variation, n_neighbors=2)
    assert algorithm._allows_concurrent_asks is False
    assert algorithm._requires_complete_batch is True
    with pytest.raises(ConfigurationError, match="refill"):
        sl.strategy.SteadyState(algorithm=algorithm)
    strategy = sl.strategy.Direct(algorithm=algorithm)
    strategy.completion = "partial_allowed"
    optimizer = sl.Optimizer(
        sl.benchmarks.zdt1(n_var=3),
        strategy=strategy,
        initializer=sl.initializer.LHS(3, 3),
        termination=sl.max_fe(6),
    )
    with pytest.raises(ConfigurationError, match=r"complete-batch|partial"):
        optimizer.create_runtime(seed=0)
    with pytest.raises(ValidationError):
        sl.algorithm.MOEAD(weights, variation, n_neighbors=20)
    with pytest.raises(ConfigurationError):
        sl.algorithm.MOEAD(weights, variation, decomposition=object())


def test_sample_moead_builds_and_runs(checked_runtime) -> None:
    import examples.sample_moead as sample_moead

    optimizer = sample_moead.build_optimizer()
    assert optimizer.strategy is not None
    algorithm = optimizer.strategy.algorithm
    assert isinstance(algorithm, sl.algorithm.MOEAD)
    assert isinstance(algorithm.variation, sl.algorithm.moead.GeneticVariation)
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    assert result.fe > 0
    _, front_f = result.front()
    assert len(front_f) > 0
    assert np.all(np.isfinite(front_f))


def test_sample_moead_script_runs_from_command_line() -> None:
    completed = subprocess.run(
        [sys.executable, str(_ROOT / "examples" / "sample_moead.py")],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "FE:" in completed.stdout
    assert "Front size:" in completed.stdout
    assert "First objective range:" in completed.stdout
