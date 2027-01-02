"""How much an implementation of each role has to state."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator

import saealib
from saealib.component import Component
from saealib.component.roles import roles_of

Declared = type(vars(saealib.surrogate.training_set.TrainingSet)["target_kind"])
MOST_LINES_PER_CLASS = 2


def _bundled(cls: type) -> Iterator[type]:
    for child in cls.__subclasses__():
        if child.__module__.partition(".")[0] == saealib.__name__:
            yield child
            yield from _bundled(child)


def test_a_role_asks_for_at_most_two_declarations() -> None:
    required: dict[str, set[str]] = defaultdict(set)
    for cls in _bundled(Component):
        names = {
            name
            for base in cls.__mro__
            for name, value in vars(base).items()
            if isinstance(value, Declared)
        }
        for role in roles_of(cls):
            required[role.name] |= names

    assert {role: names for role, names in required.items() if names} == {
        "acquisition": {"accepts", "requires_uncertainty"},
        "surrogate_manager": {"predicts", "provides_uncertainty"},
        "training_set": {"target_kind"},
    }
    assert max(map(len, required.values())) <= MOST_LINES_PER_CLASS
