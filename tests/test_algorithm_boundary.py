"""Guards for the canonical ask/tell algorithm boundary."""

from __future__ import annotations

import inspect

from saealib.algorithms import GA, PSO, Algorithm, GenomeGA
from saealib.algorithms.pymoo_algorithm import PymooAlgorithm
from saealib.core.state.store import StateStore


def test_builtin_algorithms_expose_only_canonical_ask_tell_signatures() -> None:
    for algorithm_type in (GA, PSO, GenomeGA, PymooAlgorithm):
        assert issubclass(algorithm_type, Algorithm)
        ask = inspect.signature(algorithm_type.ask)
        tell = inspect.signature(algorithm_type.tell)
        assert tuple(ask.parameters) == (
            "self",
            "population",
            "archive",
            "n_offspring",
            "comparator",
        )
        assert tuple(tell.parameters) == (
            "self",
            "population",
            "offspring",
            "feedback",
            "comparator",
        )


def test_algorithm_base_has_no_legacy_seam() -> None:
    import saealib.algorithms.base as base
    import saealib.core.state.store as store

    assert not any("legacy" in name.lower() for name in base.__dict__)
    assert not any("legacy" in name.lower() for name in store.__dict__)


def test_state_view_can_carry_runtime_context_without_widening_reads() -> None:
    marker = object()
    events: list[object] = []
    view = StateStore().view((), context=marker, dispatch=events.append)
    assert view.context is marker
    view.dispatch("event")
    assert events == ["event"]
