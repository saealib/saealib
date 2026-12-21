import numpy as np
import pytest

from saealib.evaluators import (
    EvaluationRequest,
    EvaluationResult,
)
from saealib.exceptions import ValidationError


def test_request_owns_read_only_snapshot():
    ids = np.array([1, 2], dtype=np.int64)
    x = np.ones((2, 1), dtype=np.float64)
    request = EvaluationRequest(np.int64(3), ids, x)
    ids[0] = 9
    x[0, 0] = 9
    assert request.candidate_ids[0] == 1
    assert request.x[0, 0] == 1
    assert not request.x.flags.writeable


def test_result_rejects_wrong_dtype_and_shape():
    with pytest.raises(ValidationError):
        EvaluationResult(
            f=np.ones((2, 1), dtype=np.float32),
            g=np.empty((2, 0), dtype=np.float64),
            cv=np.zeros(2),
        )


def test_result_channels_have_exact_shapes_and_owned_arrays():
    result = EvaluationResult(
        np.ones((2, 2)),
        np.empty((2, 0)),
        np.zeros(2),
        np.array([1, 2], dtype=np.int64),
        np.ones(2),
        np.ones((2, 2)),
        {"raw": np.ones((2, 3))},
    )
    assert result.noise is not None and result.noise.shape == (2, 2)
    assert result.cost is not None and result.cost.shape == (2,)
    assert not result.noise.flags.writeable
    with pytest.raises(ValidationError):
        EvaluationResult(
            np.ones((2, 2)), np.empty((2, 0)), np.zeros(2), noise=np.ones(2)
        )
