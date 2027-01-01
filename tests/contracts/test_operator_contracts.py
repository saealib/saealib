from __future__ import annotations

from saealib.space._services import SERVICE_VOCABULARY


def test_comparison_service_is_registered_with_problem_provider() -> None:
    descriptor = SERVICE_VOCABULARY.get("ComparisonService")

    assert descriptor is not None
    assert descriptor.description == "order candidates by their objective values"
    assert descriptor.provider == "problem"
