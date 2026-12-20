"""The event a published binding version dispatches.

A commit point that leaves the configuration unchanged publishes nothing; a
publication dispatches one event to the callback manager of the published
version, after the new version is live.
"""

from __future__ import annotations

import dataclasses

from saealib import (
    ConfigurationCommittedEvent,
)
from saealib.execution.history import SUPPORTED_HISTORY_CHANNELS


def test_the_event_carries_no_parameters_and_adds_no_history_channel() -> None:
    fields = {field.name for field in dataclasses.fields(ConfigurationCommittedEvent)}

    assert fields == {"ctx", "version", "changes"}
    assert "configuration" not in SUPPORTED_HISTORY_CHANNELS
