"""Documentation and example runs for the surrogate and selection components."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from examples.sample_surrogates_and_selection import (
    build_kriging_optimizer,
    build_quadratic_optimizer,
    build_random_optimizer,
    build_roulette_optimizer,
    build_rvea_optimizer,
)

_DOCS = Path(__file__).resolve().parents[2] / "docs"
_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
_LANGUAGES = ("en", "ja")


def _example(language: str, page: str, needle: str, name: str) -> dict[str, Any]:
    path = _DOCS / language / page
    text = path.read_text(encoding="utf-8")
    for match in _BLOCK.finditer(text):
        block = match.group(1)
        if needle in block:
            namespace: dict[str, Any] = {"__name__": "__main__"}
            exec(compile(block, name, "exec"), namespace)
            return namespace
    raise AssertionError(f"no python block with {needle!r} in {path}")


@pytest.mark.parametrize("language", _LANGUAGES)
def test_documented_kriging_and_quadratic_prediction_examples_run(
    language: str,
) -> None:
    namespace = _example(
        language,
        "concepts/surrogate_modeling/surrogate.md",
        "kriging.predict(test_x)",
        "surrogates_and_selection_surrogate_prediction_example",
    )
    prediction = namespace["prediction"]
    joint_prediction = namespace["joint_prediction"]
    quadratic_prediction = namespace["quadratic_prediction"]
    assert prediction.value.shape == (1, 1)
    assert prediction.std is not None and prediction.std.shape == (1, 1)
    assert prediction.quantities["objective"].covariance is None
    assert joint_prediction.quantities["objective"].covariance.shape == (1, 1)
    assert np.isfinite(prediction.value).all()
    assert np.isfinite(prediction.std).all()
    assert quadratic_prediction.value.shape == (1, 1)
    assert quadratic_prediction.std is None
    assert np.isfinite(quadratic_prediction.value).all()


@pytest.mark.parametrize("language", _LANGUAGES)
def test_documented_kriging_optimizer_example_runs(
    checked_runtime: Any, language: str
) -> None:
    optimizer = _example(
        language,
        "concepts/surrogate_modeling/surrogate.md",
        "surrogate_manager=manager",
        "surrogates_and_selection_kriging_optimizer_example",
    )["optimizer"]
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.run()
        result = runtime.result()
    assert 0 < result.fe <= 16
    assert result.f is not None and np.isfinite(result.f).all()
    assert len(result.archive) > 8


@pytest.mark.parametrize("language", _LANGUAGES)
def test_documented_parent_selection_examples_run(
    checked_runtime: Any, language: str
) -> None:
    namespace = _example(
        language,
        "concepts/search_algorithms/parent_selection.md",
        "roulette_optimizer = make_optimizer",
        "surrogates_and_selection_parent_selection_example",
    )
    for key, seed in (("roulette_optimizer", 2), ("random_optimizer", 3)):
        with checked_runtime(namespace[key], seed=seed) as runtime:
            runtime.run()
            result = runtime.result()
        assert 0 < result.fe <= 12
        assert result.f is not None and np.isfinite(result.f).all()
        assert len(result.population) == 6
        archive_f = result.archive.get_array("f")
        assert len(archive_f) > 6 and np.isfinite(archive_f).all()


@pytest.mark.parametrize("language", _LANGUAGES)
def test_documented_rvea_example_runs(checked_runtime: Any, language: str) -> None:
    optimizer = _example(
        language,
        "concepts/search_algorithms/survivor_selection.md",
        "survivor_selection=sl.survivor_selection.RVEA",
        "surrogates_and_selection_rvea_example",
    )["optimizer"]
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    assert 0 < result.fe <= 16
    assert result.f is not None and np.isfinite(result.f).all()
    assert len(result.population) == 4
    archive_f = result.archive.get_array("f")
    assert archive_f.shape[1] == 2 and len(archive_f) > 4
    assert np.isfinite(archive_f).all()


@pytest.mark.parametrize(
    "builder",
    [
        pytest.param(build_kriging_optimizer, id="kriging"),
        pytest.param(build_quadratic_optimizer, id="quadratic"),
        pytest.param(build_rvea_optimizer, id="rvea"),
        pytest.param(build_roulette_optimizer, id="roulette"),
        pytest.param(build_random_optimizer, id="random"),
    ],
)
def test_surrogates_and_selection_example_builders_run_with_checked_runtime(
    checked_runtime: Any, builder: Any
) -> None:
    with checked_runtime(builder(), seed=4) as runtime:
        runtime.run()
        result = runtime.result()
    assert result.fe > 0
    assert result.f is not None and np.isfinite(result.f).all()
    assert len(result.archive) > 0
