"""Builders for dense bounded populations and archives in tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from saealib.core import DenseNumericView
from saealib.population import (
    DenseVectorBatch,
    Population,
    PopulationAttribute,
)
from saealib.space import VectorSpace


def bounded_space(
    dim: int = 1,
    *,
    lower: float = -1.0,
    upper: float = 1.0,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> VectorSpace:
    """Return a dense vector space centered on the requested bounds."""
    return VectorSpace(dim, [lower] * dim, [upper] * dim, atol=atol, rtol=rtol)


def bounds_attrs(
    dim: int = 1,
    *,
    objective: bool = False,
    include_id: bool = True,
    extra: Sequence[PopulationAttribute] = (),
    in_bounds_default: bool = True,
) -> list[PopulationAttribute]:
    """Return x, id, extra columns, and the in-bounds column."""
    attrs = [PopulationAttribute("x", np.float64, (dim,))]
    if objective:
        attrs.append(PopulationAttribute("f", np.float64, (1,)))
    if include_id:
        attrs.append(PopulationAttribute("id", np.int64, (), default=-1))
    attrs.extend(extra)
    attrs.append(
        PopulationAttribute("in_bounds", np.bool_, (), default=in_bounds_default)
    )
    return attrs


def dense_view(space: VectorSpace) -> DenseNumericView:
    """Return the dense numeric view service of a vector space."""
    return cast(DenseNumericView, space.services.require("DenseNumericView"))


def dense_collection(
    kind: type[Any],
    space: VectorSpace,
    rows: Sequence[Sequence[float]] | np.ndarray = (),
    *,
    attrs: list[PopulationAttribute] | None = None,
    capacity: int = 4,
    **kwargs: Any,
) -> Any:
    """Build a dense population or archive with the space's view service."""
    array = np.asarray(rows, dtype=np.float64)
    if array.size == 0:
        array = np.empty((0, space.dim), dtype=np.float64)
    elif array.ndim == 1:
        array = array.reshape(1, -1)
    genomes = DenseVectorBatch(array)
    return kind(
        bounds_attrs(space.dim) if attrs is None else attrs,
        max(capacity, len(genomes)),
        genomes=genomes,
        space=space,
        dense_numeric_view=dense_view(space),
        **kwargs,
    )


def typed_population(
    space: VectorSpace,
    rows: Sequence[Sequence[float]] | np.ndarray = (),
    *,
    attrs: list[PopulationAttribute] | None = None,
    capacity: int = 4,
) -> Population:
    """Build a dense population with type information preserved."""
    return cast(
        Population,
        dense_collection(Population, space, rows, attrs=attrs, capacity=capacity),
    )
