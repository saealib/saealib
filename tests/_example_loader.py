"""Load example modules for tests that exercise their scripted behavior."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from saealib.optimizer import Optimizer


def load_example_module(name: str, path: Path) -> ModuleType:
    """Load one example module with the optimizer class its script expects."""
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The example files are still written for saealib.optimizer.Optimizer.
    setattr(module, "Optimizer", Optimizer)
    return module
