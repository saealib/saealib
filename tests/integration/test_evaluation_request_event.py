"""The request-level evaluation event and the origin column in History.

``PostEvaluationRequestEvent`` fires once for every evaluation request whose
results are counted, on every evaluation path.  The History ``evaluation``
channel records who requested each evaluation in ``origin_kind``.
"""

from __future__ import annotations

import importlib

from saealib.execution.history import (
    SUPPORTED_HISTORY_CHANNELS,
)


def test_the_event_is_exported_from_the_callback_namespace_and_the_root() -> None:
    import saealib
    import saealib.callback

    assert (
        saealib.PostEvaluationRequestEvent
        is saealib.callback.PostEvaluationRequestEvent
    )
    assert "PostEvaluationRequestEvent" in saealib.__all__
    assert "PostEvaluationRequestEvent" in saealib.callback.__all__
    for module_name in (
        "saealib.execution",
        "saealib.stages",
        "saealib.pipeline",
        "saealib.exceptions",
    ):
        module = importlib.import_module(module_name)
        assert "PostEvaluationRequestEvent" not in getattr(module, "__all__", [])
    assert "configuration" not in SUPPORTED_HISTORY_CHANNELS
