from __future__ import annotations

from typing import Any, cast

from saealib._preparation_vocabulary import RUNTIME_CAPABILITIES


def test_pymoo_partial_tell_capability_is_configuration_dependent() -> None:
    from saealib.algorithms.pymoo_algorithm import PymooAlgorithm

    baseline = PymooAlgorithm(cast(Any, object()), allow_partial_tell=False)
    partial = PymooAlgorithm(cast(Any, object()), allow_partial_tell=True)
    assert baseline._requires_complete_batch
    assert not partial._requires_complete_batch


def test_only_partial_feedback_runtime_capability_is_registered() -> None:
    assert RUNTIME_CAPABILITIES.names() == ("partial_feedback",)
