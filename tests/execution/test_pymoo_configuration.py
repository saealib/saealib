"""Configuration fingerprints and spec exports for the pymoo adapters."""

from __future__ import annotations

import functools
from collections import Counter, OrderedDict
from typing import Any

import numpy as np
import pytest
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM

from saealib._external import _external_settings
from saealib.algorithms.pymoo_algorithm import PymooAlgorithm
from saealib.component import Component, build_tree, capture_configuration
from saealib.exceptions import ValidationError
from saealib.operators import PymooCrossover, PymooMutation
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


def _pymoo(engine: Any) -> Any:
    return PymooAlgorithm(engine)._for_driver(problem=_problem())


class _Holder(Component):
    def __init__(self, child: Component) -> None:
        self.child = child


class _ViewingHolder(Component):
    def __init__(self, operator: Any) -> None:
        self.operator = operator

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        if name != "operator":
            return None
        return _external_settings(value), None


class _Setting:
    def __init__(self, hidden: Any) -> None:
        self.hidden = hidden


def _toolbox_operator(individual: Any, eta: int = 15) -> Any:
    return individual, eta


def _capture(component: Component) -> Any:
    return capture_configuration(build_tree(component))


def test_pymoo_engine_and_operator_settings_change_the_fingerprint() -> None:
    problem = _problem()
    first_engine = _capture(
        PymooAlgorithm(NSGA2(pop_size=4))._for_driver(problem=problem)
    )
    same_engine = _capture(
        PymooAlgorithm(NSGA2(pop_size=4))._for_driver(problem=problem)
    )
    other_engine = _capture(
        PymooAlgorithm(NSGA2(pop_size=6))._for_driver(problem=problem)
    )
    assert first_engine.fingerprint() == same_engine.fingerprint()
    assert first_engine.fingerprint() != other_engine.fingerprint()

    first_crossover = _capture(PymooCrossover(SBX(eta=15)))
    same_crossover = _capture(PymooCrossover(SBX(eta=15)))
    other_crossover = _capture(PymooCrossover(SBX(eta=20)))
    assert first_crossover.unverified == ()
    assert first_crossover.fingerprint() == same_crossover.fingerprint()
    assert first_crossover.fingerprint() != other_crossover.fingerprint()

    first_mutation = _capture(PymooMutation(PM(eta=20)))
    same_mutation = _capture(PymooMutation(PM(eta=20)))
    other_mutation = _capture(PymooMutation(PM(eta=40)))
    assert first_mutation.unverified == ()
    assert first_mutation.fingerprint() == same_mutation.fingerprint()
    assert first_mutation.fingerprint() != other_mutation.fingerprint()


@pytest.mark.parametrize(
    ("build", "argument"),
    [
        (
            lambda: PymooAlgorithm(NSGA2(pop_size=4))._for_driver(problem=_problem()),
            "pymoo_algorithm",
        ),
        (lambda: PymooCrossover(SBX(eta=15)), "operator"),
        (lambda: PymooMutation(PM(eta=20)), "operator"),
    ],
)
def test_pymoo_configuration_spec_export_is_refused_with_position_and_argument(
    build: Any, argument: str
) -> None:
    configuration = _capture(_Holder(build()))
    with pytest.raises(ValidationError) as raised:
        configuration.to_spec()
    message = str(raised.value)
    assert "child" in message
    assert argument in message


def test_external_settings_view_compares_partials_and_lists_opaque_values() -> None:
    first = _capture(_ViewingHolder(functools.partial(_toolbox_operator, eta=15)))
    same = _capture(_ViewingHolder(functools.partial(_toolbox_operator, eta=15)))
    other_keyword = _capture(
        _ViewingHolder(functools.partial(_toolbox_operator, eta=20))
    )
    first_arg = _capture(
        _ViewingHolder(functools.partial(_toolbox_operator, 1, eta=15))
    )
    other_arg = _capture(
        _ViewingHolder(functools.partial(_toolbox_operator, 2, eta=15))
    )
    assert first.unverified == ()
    assert first.fingerprint() == same.fingerprint()
    assert first.fingerprint() != other_keyword.fingerprint()
    assert first_arg.fingerprint() != other_arg.fingerprint()

    generator_one = _capture(_ViewingHolder(_Setting(np.random.default_rng(1))))
    generator_two = _capture(_ViewingHolder(_Setting(np.random.default_rng(2))))
    object_one = _capture(_ViewingHolder(_Setting(object())))
    object_two = _capture(_ViewingHolder(_Setting(object())))
    assert generator_one.fingerprint() == generator_two.fingerprint()
    assert object_one.fingerprint() == object_two.fingerprint()
    assert any(
        item.type_name.endswith("Generator") for item in generator_one.unverified
    )
    assert any(item.type_name == "builtins.object" for item in object_one.unverified)


def test_external_settings_leave_builtin_subclasses_unverified() -> None:
    class Individual(list):
        pass

    first_individual = Individual([0.0, 0.0])
    first_individual.fitness = 1
    second_individual = Individual([5.0, 5.0])
    second_individual.fitness = 1
    pairs = [
        (OrderedDict(a=1), OrderedDict(a=2)),
        (Counter(a=1), Counter(a=5)),
        (first_individual, second_individual),
    ]
    for first, second in pairs:
        first_configuration = _capture(_ViewingHolder(first))
        second_configuration = _capture(_ViewingHolder(second))
        assert first_configuration.unverified
        assert second_configuration.unverified


def test_external_settings_leave_slotted_values_unverified() -> None:
    class SlottedBase:
        __slots__ = ("secret",)

    class DictChild(SlottedBase):
        pass

    def slotted(secret: int) -> DictChild:
        value = DictChild()
        value.secret = secret
        value.visible = 0
        return value

    first = _capture(_ViewingHolder(slotted(1)))
    second = _capture(_ViewingHolder(slotted(2)))

    assert first.unverified
    assert second.unverified
