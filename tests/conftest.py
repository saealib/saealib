"""Test-session setup that runs before the library is imported."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import _randomness_guard

_randomness_guard.install()

import _support.hypothesis_profiles  # noqa: E402, F401
from _support.training_data import (  # noqa: E402, F401
    single_objective_training_data,
    two_objective_training_data,
)

_PAYLOAD_KEY = "randomness_guard"
_missing_record = False


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    config = session.config
    if hasattr(config, "workerinput"):
        config.workeroutput[_PAYLOAD_KEY] = _randomness_guard.export_payload()
        return
    if _randomness_guard.opted_out():
        return
    problems = _randomness_guard.unexpected()
    if config.pluginmanager.hasplugin("dsession") and _missing_record:
        problems.append("a test process returned no randomness guard record")
    unhit = _randomness_guard.unhit_runtime_sites()
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        if unhit:
            reporter.write_line(
                "runtime allowlist sites not exercised: " + "; ".join(unhit)
            )
        if problems:
            reporter.write_sep("=", "hidden randomness created at runtime", red=True)
            for problem in problems:
                reporter.write_line("  " + problem)
    if problems and exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: object, error: object | None) -> None:
    global _missing_record
    output = getattr(node, "workeroutput", None)
    payload = (
        output.get(_PAYLOAD_KEY) if error is None and isinstance(output, dict) else None
    )
    if payload is None:
        if not _randomness_guard.opted_out():
            _missing_record = True
        return
    _randomness_guard.merge_payload(payload)


@pytest.fixture
def checked_runtime():
    """Open a runtime with checks for public events, state and cleanup."""
    from _support.invariants import observe_run

    return observe_run
