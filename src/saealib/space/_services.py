"""Service protocols for SearchSpace requirements.

This module defines the Protocol interfaces for the core services declared in
SERVICE_VOCABULARY in this module.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeAlias, runtime_checkable

import numpy as np

from saealib._public_module import _publish_public_module
from saealib._vocabulary import Vocabulary, VocabularyDescriptor
from saealib.exceptions import ValidationError
from saealib.population.genome import GenomeBatch

__all__ = [
    "BoundsService",
    "CloneService",
    "ComparisonService",
    "DenseNumericView",
    "DistanceService",
    "EquivalenceService",
    "FeatureEncoder",
    "FingerprintService",
    "GenomeCodec",
    "SamplingService",
    "ValidationService",
]


@runtime_checkable
class SamplingService(Protocol):
    """Service for drawing new genomes from a SearchSpace."""

    def sample(self, n: int, rng: np.random.Generator | None = None) -> GenomeBatch:
        """Draw n genomes from the space."""
        ...


@runtime_checkable
class ValidationService(Protocol):
    """Service for checking if genomes are well-formed for a space."""

    def validate(self, genomes: GenomeBatch) -> Any:
        """Validate a batch of genomes."""
        ...


@runtime_checkable
class CloneService(Protocol):
    """Service for producing independent copies of genomes."""

    def clone(self, genomes: GenomeBatch) -> GenomeBatch:
        """Produce an independent copy of the given genomes."""
        ...


@runtime_checkable
class FingerprintService(Protocol):
    """Service for producing an exact, canonical, hashable identity for genomes."""

    def fingerprint(self, genomes: GenomeBatch) -> tuple[Hashable, ...]:
        """Return a tuple of exact, hashable identity fingerprints."""
        ...

    def create_index(self) -> object:
        """Create an opaque collection index."""
        ...

    def add_to_index(self, index: object, genomes: GenomeBatch) -> None:
        """Append genomes to an existing index."""
        ...

    def find_matches(self, index: object, genomes: GenomeBatch) -> np.ndarray:
        """Return the first stored position matching each input genome."""
        ...


@runtime_checkable
class EquivalenceService(Protocol):
    """Service for approximate duplicate matching of genomes."""

    def find_duplicates(self, genomes: GenomeBatch) -> np.ndarray:
        """Return a boolean array marking duplicate rows within a batch."""
        ...

    def find_matches(self, collection: GenomeBatch, genomes: GenomeBatch) -> np.ndarray:
        """Return the first collection position matching each input genome."""
        ...


@runtime_checkable
class GenomeCodec(Protocol):
    """Service for encoding genomes into persistable primitives and decoding back."""

    def encode(self, genomes: GenomeBatch) -> dict[str, Any]:
        """Encode genomes into a dictionary of persistable primitives."""
        ...

    def decode(self, payload: dict[str, Any]) -> GenomeBatch:
        """Decode a dictionary payload back into a GenomeBatch."""
        ...


@runtime_checkable
class DenseNumericView(Protocol):
    """Service providing zero-copy dense numeric array access for vector spaces."""

    def get_view(self, genomes: GenomeBatch) -> np.ndarray:
        """Return a zero-copy 2D float64 NumPy array view of the genomes."""
        ...


@runtime_checkable
class FeatureEncoder(Protocol):
    """Service that maps opaque genomes to surrogate feature rows."""

    def encode(self, genomes: GenomeBatch) -> np.ndarray:
        """Return a numeric ``(n, features)`` representation of genomes."""
        ...


@runtime_checkable
class BoundsService(Protocol):
    """Service providing lower and upper variable bounds for vector spaces."""

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (lb, ub) array pair of lower and upper bounds."""
        ...


@runtime_checkable
class DistanceService(Protocol):
    """Service for computing distances between genomes."""

    def pairwise_distance(
        self, batch1: GenomeBatch, batch2: GenomeBatch | None = None
    ) -> np.ndarray:
        """Compute pairwise distance matrix between batch1 and batch2."""
        ...

    def create_index(self, genomes: GenomeBatch) -> object:
        """Create a lazy k-nearest-neighbor index for a collection."""
        ...

    def query_knn(
        self, index: object, genomes: GenomeBatch | np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return nearest-neighbor indices and distances."""
        ...


@runtime_checkable
class ComparisonService(Protocol):
    """Service for comparing objective vectors.

    Note: the provider is Problem, not SearchSpace.
    """

    def compare(self, f1: np.ndarray, f2: np.ndarray) -> int:
        """Compare two objective vectors."""
        ...


ServiceProvider: TypeAlias = Literal["space", "problem"]


@dataclass(frozen=True, kw_only=True)
class ServiceDescriptor(VocabularyDescriptor):
    """Metadata for a named service and the object that provides it."""

    provider: ServiceProvider

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.provider not in {"space", "problem"}:
            raise ValidationError(
                "Service providers must be either 'space' or 'problem'"
            )


SERVICE_VOCABULARY: Vocabulary[ServiceDescriptor] = Vocabulary()
for _name, _description in (
    (
        "SamplingService",
        "draw genomes (initialization, restart, random immigrants)",
    ),
    ("ValidationService", "is this genome well-formed for this space"),
    ("CloneService", "produce an independent copy"),
    (
        "FingerprintService",
        "an exact, canonical, hashable identity for a genome",
    ),
    ("EquivalenceService", "configurable approximate duplicate matching"),
    ("GenomeCodec", "genome ↔ persistable primitives"),
    (
        "DenseNumericView",
        "zero-copy dense numeric access, where it exists",
    ),
    (
        "FeatureEncoder",
        "explicit genome-to-feature conversion for surrogate consumers",
    ),
    ("BoundsService", "per-variable bounds, where they exist"),
    ("DistanceService", "distance between genomes"),
    ("ComparisonService", "order candidates by their objective values"),
):
    SERVICE_VOCABULARY.register(
        _name,
        ServiceDescriptor(
            name=_name,
            description=_description,
            provider="problem" if _name == "ComparisonService" else "space",
        ),
    )

_publish_public_module(
    "saealib.core",
    [
        BoundsService,
        CloneService,
        ComparisonService,
        DenseNumericView,
        DistanceService,
        EquivalenceService,
        FingerprintService,
        GenomeCodec,
        SamplingService,
        ValidationService,
    ],
)

_publish_public_module("saealib.space", [FeatureEncoder])
