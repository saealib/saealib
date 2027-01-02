"""The ES family documentation and example script run all seven variants."""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import numpy as np
import pytest

_DOCS = Path(__file__).resolve().parents[2] / "docs"
_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
_LABELS = {
    "(1+1) one-fifth",
    "(3,9) comma",
    "(3+9) plus",
    "(4/2,10)",
    "(4/4,10) CSA",
    "sep-CMA-ES",
    "CMA-ES",
}


def _es_example(language: str) -> dict[str, object]:
    path = _DOCS / language / "algorithms" / "es.md"
    text = path.read_text(encoding="utf-8")
    for match in _BLOCK.finditer(text):
        block = match.group(1)
        if "def run_variant(" in block:
            namespace: dict[str, object] = {"__name__": "__main__"}
            exec(compile(block, str(path), "exec"), namespace)
            return namespace
    raise AssertionError(f"no ES example block in {path}")


@pytest.mark.parametrize("language", ["en", "ja"])
def test_the_documented_es_examples_run_all_variants(language: str) -> None:
    namespace = _es_example(language)
    results = namespace["results"]
    assert isinstance(results, dict)
    assert set(results) == _LABELS
    for result in results.values():
        assert result.fe > 0
        assert np.all(np.isfinite(result.f))


def test_the_es_example_script_runs_all_variants(capsys) -> None:
    path = Path(__file__).resolve().parents[2] / "examples" / "sample_es.py"
    runpy.run_path(str(path), run_name="__main__")
    captured = capsys.readouterr().out
    for label in _LABELS:
        assert label in captured
