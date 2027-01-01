"""Guards for the canonical ask/tell algorithm boundary."""

from __future__ import annotations

import inspect

from saealib.algorithm import (
    GA,
    PSO,
    Algorithm,
    GenomeGA,
)
from saealib.algorithm.pymoo_algorithm import PymooAlgorithm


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
    import saealib.algorithm.base as base

    assert not any("legacy" in name.lower() for name in base.__dict__)
