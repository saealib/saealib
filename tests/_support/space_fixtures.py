"""Search-space helpers shared by tests that need partial service sets."""

from __future__ import annotations

from saealib.core import ServiceRegistry
from saealib.space import VectorSpace


def space_without_fingerprint(
    dim: int,
    lb: list[float],
    ub: list[float],
    *,
    atol: float = 1e-16,
    rtol: float = 0.0,
) -> VectorSpace:
    """Return a vector space keeping bounds, dense view, and equivalence only."""
    space = VectorSpace(dim, lb, ub, atol=atol, rtol=rtol)
    full = space.services
    reduced = ServiceRegistry()
    for name in (
        "BoundsService",
        "DenseNumericView",
        "EquivalenceService",
        "DistanceService",
    ):
        reduced.register(name, full.require(name))
    setattr(space, "_services", reduced)
    return space
