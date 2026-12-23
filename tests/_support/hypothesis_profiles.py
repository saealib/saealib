"""Hypothesis profiles shared by the test session."""

from __future__ import annotations

import os

from hypothesis import settings


def _profile_name() -> str:
    return os.environ.get("HYPOTHESIS_PROFILE") or (
        "ci" if os.environ.get("CI") else "dev"
    )


settings.register_profile("dev", deadline=None, max_examples=30, stateful_step_count=8)
settings.register_profile(
    "ci",
    deadline=None,
    max_examples=30,
    stateful_step_count=8,
    derandomize=True,
    database=None,
)
settings.register_profile(
    "deep", deadline=None, max_examples=80, stateful_step_count=16
)
settings.load_profile(_profile_name())


def profile_settings() -> settings:
    """Return the loaded profile's settings for a stateful test."""
    return settings.get_profile(_profile_name())
