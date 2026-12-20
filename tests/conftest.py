"""Test-session setup that runs before the library is imported."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import _randomness_guard

_randomness_guard.install()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    problems = _randomness_guard.unexpected()
    unhit = _randomness_guard.unhit_runtime_sites()
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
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


@pytest.fixture
def checked_runtime():
    """Open a runtime with checks for public events, state and cleanup."""
    from _support.invariants import observe_run

    return observe_run
