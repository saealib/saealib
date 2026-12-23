"""Test-session setup that runs before the library is imported."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import _randomness_guard

_randomness_guard.install()

_PAYLOAD_KEY = "randomness_guard"
_remote_guard_active = False


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    config = session.config
    if hasattr(config, "workerinput"):
        config.workeroutput[_PAYLOAD_KEY] = _randomness_guard.export_payload()
        return
    distributed = config.pluginmanager.hasplugin("dsession")
    active = _remote_guard_active if distributed else _randomness_guard.installed()
    if not active:
        return
    problems = _randomness_guard.unexpected()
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
    global _remote_guard_active
    if error is not None:
        return
    output = getattr(node, "workeroutput", None)
    payload = output.get(_PAYLOAD_KEY) if isinstance(output, dict) else None
    if _randomness_guard.merge_payload(payload):
        _remote_guard_active = True


@pytest.fixture
def checked_runtime():
    """Open a runtime with checks for public events, state and cleanup."""
    from _support.invariants import observe_run

    return observe_run
