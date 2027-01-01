"""Configuration fingerprints and spec exports for the DEAP adapters."""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import pytest

import saealib.crossover as _sl_crossover
import saealib.mutation as _sl_mutation

pytest.importorskip("deap")

from _support.operator_fixtures import identity_operator
from deap import cma

from saealib.algorithm import DeapGenerateUpdate
from saealib.component import Component
from saealib.core import (
    build_tree,
    capture_configuration,
)
from saealib.exceptions import ValidationError
from saealib.problem import Problem


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def _strategy(centroid: list[float], sigma: float) -> Any:
    return DeapGenerateUpdate(cma.Strategy(centroid, sigma, lambda_=4))


class _Holder(Component):
    def __init__(self, child: Component) -> None:
        self.child = child


def _capture(component: Component) -> Any:
    return capture_configuration(build_tree(component))


def test_deap_strategy_and_operator_settings_change_the_fingerprint() -> None:
    first_strategy = _capture(_strategy([0.3, 0.3], 1.0))
    same_strategy = _capture(_strategy([0.3, 0.3], 1.0))
    other_sigma = _capture(_strategy([0.3, 0.3], 0.5))
    other_centroid = _capture(_strategy([0.4, 0.3], 1.0))
    assert first_strategy.unverified == ()
    assert first_strategy.fingerprint() == same_strategy.fingerprint()
    assert first_strategy.fingerprint() != other_sigma.fingerprint()
    assert first_strategy.fingerprint() != other_centroid.fingerprint()

    first_crossover = _capture(
        _sl_crossover.Deap(functools.partial(identity_operator, eta=15))
    )
    same_crossover = _capture(
        _sl_crossover.Deap(functools.partial(identity_operator, eta=15))
    )
    other_crossover = _capture(
        _sl_crossover.Deap(functools.partial(identity_operator, eta=20))
    )
    assert first_crossover.unverified == ()
    assert first_crossover.fingerprint() == same_crossover.fingerprint()
    assert first_crossover.fingerprint() != other_crossover.fingerprint()

    first_mutation = _capture(
        _sl_mutation.Deap(functools.partial(identity_operator, eta=15))
    )
    same_mutation = _capture(
        _sl_mutation.Deap(functools.partial(identity_operator, eta=15))
    )
    other_mutation = _capture(
        _sl_mutation.Deap(functools.partial(identity_operator, eta=20))
    )
    assert first_mutation.unverified == ()
    assert first_mutation.fingerprint() == same_mutation.fingerprint()
    assert first_mutation.fingerprint() != other_mutation.fingerprint()


@pytest.mark.parametrize(
    ("build", "argument"),
    [
        (lambda: _strategy([0.3, 0.3], 1.0), "strategy"),
        (
            lambda: _sl_crossover.Deap(functools.partial(identity_operator, eta=15)),
            "operator",
        ),
        (
            lambda: _sl_mutation.Deap(functools.partial(identity_operator, eta=15)),
            "operator",
        ),
    ],
)
def test_deap_configuration_spec_export_is_refused_with_position_and_argument(
    build: Any, argument: str
) -> None:
    configuration = _capture(_Holder(build()))
    with pytest.raises(ValidationError) as raised:
        configuration.to_spec()
    message = str(raised.value)
    assert "child" in message
    assert argument in message
