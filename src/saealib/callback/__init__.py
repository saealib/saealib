"""
Callback module.

This module contains event classes and the callback manager for
the optimization lifecycle.
"""

from saealib.callback._events import (
    AcquisitionEndEvent,
    AcquisitionStartEvent,
    ConfigurationChange,
    ConfigurationCommittedEvent,
    Event,
    GenerationEndEvent,
    GenerationStartEvent,
    InitialEvaluationEndEvent,
    InitialEvaluationStartEvent,
    PostAskEvent,
    PostCrossoverEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
    PostMutationEvent,
    PostSurrogateFitEvent,
    RunEndEvent,
    RunStartEvent,
    SurrogateEndEvent,
    SurrogateStartEvent,
)
from saealib.callback._handlers import logging_generation, logging_generation_hv
from saealib.callback._manager import CallbackManager

__all__ = [
    "AcquisitionEndEvent",
    "AcquisitionStartEvent",
    "CallbackManager",
    "ConfigurationChange",
    "ConfigurationCommittedEvent",
    "Event",
    "GenerationEndEvent",
    "GenerationStartEvent",
    "InitialEvaluationEndEvent",
    "InitialEvaluationStartEvent",
    "PostAskEvent",
    "PostCrossoverEvent",
    "PostEvaluationEvent",
    "PostEvaluationRequestEvent",
    "PostMutationEvent",
    "PostSurrogateFitEvent",
    "RunEndEvent",
    "RunStartEvent",
    "SurrogateEndEvent",
    "SurrogateStartEvent",
    "logging_generation",
    "logging_generation_hv",
]


def __getattr__(name: str) -> object:
    if name == "__path__":
        return []
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
