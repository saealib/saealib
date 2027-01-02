"""Documented differential-evolution examples and sample script run."""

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
_CASES = (
    ("algorithms/differential_evolution.md", "n_differences=1"),
    ("algorithms/differential_evolution.md", "JDEControl(tau_f=0.1"),
    ("algorithms/differential_evolution.md", "JADEControl(c=0.1)"),
    ("algorithms/differential_evolution.md", "SHADEControl(memory_size=6),"),
    ("algorithms/differential_evolution.md", "lpsr_after_generation"),
    ("algorithms/differential_evolution.md", "CoDEAllocation"),
    ("algorithms/differential_evolution.md", "SaDEAllocation"),
    ("algorithms/gde3.md", "GDE3("),
)


def _block(language: str, page: str, needle: str) -> str:
    text = (_DOCS / language / page).read_text(encoding="utf-8")
    matches = [block for block in _BLOCK.findall(text) if needle in block]
    assert len(matches) == 1, f"{language}/{page}: {needle!r} matched {len(matches)}"
    return matches[0]


@pytest.mark.parametrize("language", ["en", "ja"])
@pytest.mark.parametrize(("page", "needle"), _CASES)
def test_documented_de_example_runs(language: str, page: str, needle: str) -> None:
    block = _block(language, page, needle)
    namespace: dict[str, Any] = {"__name__": "__main__"}
    exec(compile(block, f"{language}/{page}", "exec"), namespace)
    result = namespace["result"]
    assert result.fe > 0
    assert np.all(np.isfinite(result.f))
    if page.endswith("gde3.md"):
        assert len(namespace["pareto_f"]) > 0


@pytest.mark.parametrize("language", ["en", "ja"])
@pytest.mark.parametrize(
    "page", ("algorithms/differential_evolution.md", "algorithms/gde3.md")
)
def test_documented_de_public_names_resolve(language: str, page: str) -> None:
    text = (_DOCS / language / page).read_text(encoding="utf-8")
    prose = _FENCE.sub("", text)
    for name in sorted(set(_SL_NAME.findall(prose))):
        target: object = sl
        for part in name.removeprefix("sl.").split("."):
            assert hasattr(target, part), f"{language}/{page}: {name} is missing"
            target = getattr(target, part)


def test_documented_de_configuration_rejections() -> None:
    with pytest.raises(ConfigurationError):
        sl.algorithm.DE(
            sl.algorithm.de.RandomBase(),
            1,
            sl.crossover.Binomial(),
            F=0.5,
            control=sl.algorithm.de.JDEControl(),
        )
    with pytest.raises(ConfigurationError):
        sl.algorithm.DE(
            sl.algorithm.de.RandomBase(),
            1,
            sl.crossover.Binomial(rate=0.9),
            control=sl.algorithm.de.JADEControl(),
        )
    with pytest.raises(ConfigurationError):
        sl.algorithm.DE(
            sl.crossover.Binomial(),
            1,
            sl.crossover.Binomial(),
        )
    with pytest.raises(ValidationError):
        sl.algorithm.EnsembleDE([], sl.algorithm.de.CoDEAllocation())


def test_sample_de_builds_and_runs(checked_runtime) -> None:
    import examples.sample_de as sample_de

    optimizer = sample_de.build_optimizer()
    strategy = optimizer.strategy
    assert strategy is not None
    algorithm = strategy.algorithm
    assert isinstance(algorithm, sl.algorithm.DE)
    assert isinstance(algorithm.base, sl.algorithm.de.RandomBase)
    assert isinstance(algorithm.crossover, sl.crossover.Binomial)
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    assert 48 <= result.fe < 64
    assert np.all(np.isfinite(result.f))
    assert np.all(np.isfinite(result.x))
    assert len(result.archive) > 0


def test_sample_de_script_runs_from_command_line() -> None:
    completed = subprocess.run(
        [sys.executable, str(_ROOT / "examples" / "sample_de.py")],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "FE:" in completed.stdout
    assert "Best f:" in completed.stdout
    assert "Best x:" in completed.stdout
