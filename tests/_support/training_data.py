"""Training-data fixtures shared by surrogate tests."""

from __future__ import annotations

import numpy as np
import pytest

DIM = 2
N_SAMPLES = 20


@pytest.fixture
def single_objective_training_data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2.0, 2.0, size=(N_SAMPLES, DIM))
    y = np.sum(X**2, axis=1)
    return X, y


@pytest.fixture
def two_objective_training_data():
    rng = np.random.default_rng(1)
    X = rng.uniform(0.0, 2.0, size=(N_SAMPLES, DIM))
    y = np.column_stack([np.sum(X**2, axis=1), np.sum((X - 2.0) ** 2, axis=1)])
    return X, y
