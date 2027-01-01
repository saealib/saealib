"""Outcome of one runtime step."""

from __future__ import annotations

import enum

__all__ = ["StepStatus"]


class StepStatus(enum.Enum):
    """Outcome of one :meth:`_Runtime.step` call.

    Attributes
    ----------
    ADVANCED : str
        A step was published and the next step can run.
    WAITING : str
        The trial stays open; the next call continues collecting its results.
    FINISHED : str
        The run published its last step or has nothing left to do.
    """

    ADVANCED = "advanced"
    WAITING = "waiting"
    FINISHED = "finished"
