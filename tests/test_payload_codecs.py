from typing import Any, cast

import numpy as np
import pytest

from saealib.exceptions import ValidationError
from saealib.execution.evaluator import EvaluationRequest
from saealib.population.genome import ObjectBatch


def test_request_normalizes_legacy_dense_x_and_exposes_readonly_view() -> None:
    request = EvaluationRequest(
        np.int64(1), np.array([10, 11]), np.array([[1.0, 2.0], [3.0, 4.0]])
    )

    assert request.x.dtype == np.float64
    np.testing.assert_array_equal(request.x, [[1.0, 2.0], [3.0, 4.0]])
    assert not request.x.flags.writeable


def test_object_payload_has_no_dense_compatibility_view() -> None:
    request = EvaluationRequest(np.int64(1), np.array([10]), ObjectBatch([{"x": 1}]))

    with pytest.raises(ValidationError, match=r"DenseNumericView.*DenseVectorBatch"):
        _ = request.x


def test_request_rejects_non_genome_payload_and_mismatched_ids() -> None:
    with pytest.raises(ValidationError, match="GenomeBatch"):
        EvaluationRequest(np.int64(1), np.array([10]), cast(Any, object()))
    with pytest.raises(ValidationError, match="match payload"):
        EvaluationRequest(np.int64(1), np.array([10]), ObjectBatch([1, 2]))
