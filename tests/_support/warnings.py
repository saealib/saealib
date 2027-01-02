"""Narrow warning expectations for deliberately failing evaluators."""

from typing import Any

import pytest

allows_skipped_evaluation = pytest.mark.filterwarnings(
    "default:^an evaluation failed and was skipped.*"
    ":RuntimeWarning:^saealib[.]execution[.]_step_execution$"
)


def assert_runtime_warnings(caught: Any, *expected: str) -> None:
    """Assert that exactly the expected RuntimeWarnings were recorded."""
    items = list(caught)
    messages = [str(item.message) for item in items]
    assert all(issubclass(item.category, RuntimeWarning) for item in items), messages
    assert sorted(messages) == sorted(expected), messages


def constraint_fallback_warnings(
    model: str, reason: str, *, diagnostic: bool = True
) -> list[str]:
    """Return the runtime and preparation warnings for a constraint fallback."""
    advice = (
        "Use surrogate.manager.Local(model) to keep objective-only learning "
        "without the warning, or surrogate.PerObjective([...]) to learn the "
        "constraints too."
    )
    runtime = (
        "surrogate.manager.Local cannot learn the problem's constraints with "
        f"{model}: {reason}; learning objective values only. {advice}"
    )
    if not diagnostic:
        return [runtime]
    return [
        "strategy.surrogate_manager: constraint_learning_fallback: "
        "surrogate.manager.Local cannot learn the problem's constraints with "
        f"{model}: {reason}. Learning objective values only. {advice}",
        runtime,
    ]
