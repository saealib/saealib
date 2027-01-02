from __future__ import annotations

import warnings

import numpy as np
import pytest

from saealib.exceptions import ValidationError
from saealib.population.genome import (
    DenseVectorBatch,
    PermutationBatch,
    VariableLengthBatch,
)
from saealib.space import (
    PermutationSpace,
    SequenceSpace,
    VectorSpace,
)
from saealib.space._space import encode_features


class ExtendedVectorSpace(VectorSpace):
    pass


def test_standalone_does_not_replace_an_incompatible_explicit_encoder() -> None:
    space = VectorSpace(dim=2, lb=[-1, -1], ub=[1, 1])
    encoder = object()
    space.services.register("FeatureEncoder", encoder)
    genomes = DenseVectorBatch([[0.25, 0.5]])

    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        with pytest.raises(ValidationError, match="require the FeatureEncoder service"):
            encode_features(space, genomes)

    assert emitted == []
    assert space.services.get("FeatureEncoder") is encoder


@pytest.mark.parametrize(
    "space_kind", ["vector", "extended_vector", "permutation", "sequence"]
)
def test_standalone_feature_encoder_defaults_warn_and_preserve_results(
    space_kind: str,
) -> None:
    source_array: np.ndarray | None = None
    if space_kind in {"vector", "extended_vector"}:
        space = (
            ExtendedVectorSpace(dim=2, lb=[-1, -1], ub=[1, 1])
            if space_kind == "extended_vector"
            else VectorSpace(dim=2, lb=[-1, -1], ub=[1, 1])
        )
        genomes = DenseVectorBatch([[0.25, 0.5], [-0.75, 1.0]])
        expected = genomes.array
        source_array = genomes.array
        shares_memory = True
    elif space_kind == "permutation":
        space = PermutationSpace(length=3)
        genomes = PermutationBatch([[0, 2, 1], [2, 1, 0]], length=3)
        expected = np.array([[0, 2, 1], [2, 1, 0]], dtype=np.float64)
        source_array = genomes.array
        shares_memory = False
    else:
        space = SequenceSpace(["a", "b"], max_length=3)
        genomes = VariableLengthBatch([["a", "b"], ["b"]])
        expected = np.array([[2, 1, 2, 0], [1, 2, 0, 0]], dtype=np.float64)
        shares_memory = None

    assert space.services.get("FeatureEncoder") is None
    with pytest.warns(
        UserWarning, match="encode_features used the default FeatureEncoder"
    ) as emitted:
        encoded = encode_features(space, genomes)

    assert emitted[0].filename == __file__
    assert space.services.get("FeatureEncoder") is None
    np.testing.assert_array_equal(encoded, expected)
    if source_array is not None:
        assert shares_memory is not None
        assert np.shares_memory(encoded, source_array) is shares_memory
