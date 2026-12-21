"""End-to-end tests for constraint surrogate integration."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from saealib import (
    InequalityConstraint,
)
from saealib.execution._component_streams import _standalone
from saealib.space import VectorSpace
from saealib.surrogate.training_set import ConstraintObjectiveSet

# ---------------------------------------------------------------------------
# G01 benchmark definition
# ---------------------------------------------------------------------------

_DIM = 13
_N_CONSTRAINTS = 9


_G01_CONSTRAINTS = [
    InequalityConstraint(lambda x: 2 * x[0] + 2 * x[1] + x[9] + x[10] - 10.0),
    InequalityConstraint(lambda x: 2 * x[0] + 2 * x[2] + x[9] + x[11] - 10.0),
    InequalityConstraint(lambda x: 2 * x[1] + 2 * x[2] + x[10] + x[11] - 10.0),
    InequalityConstraint(lambda x: -8.0 * x[0] + x[9]),
    InequalityConstraint(lambda x: -8.0 * x[1] + x[10]),
    InequalityConstraint(lambda x: -8.0 * x[2] + x[11]),
    InequalityConstraint(lambda x: -2.0 * x[3] - x[4] + x[9]),
    InequalityConstraint(lambda x: -2.0 * x[5] - x[6] + x[10]),
    InequalityConstraint(lambda x: -2.0 * x[7] - x[8] + x[11]),
]


# ---------------------------------------------------------------------------
# G01 end-to-end test
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 2-D circle-constraint problem (continuous, feasibility ~12.6 %)
# ---------------------------------------------------------------------------

# g(x) = (x0 - 0.5)^2 + (x1 - 0.5)^2 - 0.04 ≤ 0
# Feasibility rate: π·r² = π·0.04 ≈ 12.6 % of [0, 1]²
_CIRCLE_R2 = 0.04


# ---------------------------------------------------------------------------
# Zero-constraint problems
# ---------------------------------------------------------------------------


class TestConstraintSurrogateBackwardCompat:
    """Zero-constraint problems work as before; ConstraintObjectiveSet raises."""

    def test_constraint_objective_set_raises_on_zero_constraints(self) -> None:
        """ConstraintObjectiveSet raises ValueError when archive has no g columns."""
        from saealib.population import Archive, PopulationAttribute

        attrs = [
            PopulationAttribute("x", np.float64, (3,)),
            PopulationAttribute("f", np.float64, (1,)),
            PopulationAttribute("g", np.float64, (0,)),
            PopulationAttribute("cv", np.float64, ()),
        ]
        arc = Archive(attrs, init_capacity=10)
        rng = np.random.default_rng(0)
        for _ in range(5):
            arc.add(x=rng.uniform(size=3), f=np.array([1.0]), cv=0.0)

        ts = ConstraintObjectiveSet()
        problem = SimpleNamespace(
            space=VectorSpace(3, [-1.0] * 3, [1.0] * 3), direction=(-1.0,), n_obj=1
        )
        with (
            _standalone(ts, problem, seed=0),
            pytest.raises(ValueError, match="0 columns"),
        ):
            ts.build(arc, None)
