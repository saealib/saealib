"""Each rule answers yes, no, or not known."""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from saealib import _rules

_CASES: dict[str, dict[bool | None, list[tuple[Any, ...]]]] = {
    "_kind_is_read": {
        True: [
            (("objective",), "objective"),
            (("objective", "score"), "score"),
            ((), "constraint"),
            ((), None),
        ],
        False: [
            (("objective",), "score"),
            (("objective", "score"), "constraint"),
            (("score",), "objective"),
            (("objective",), ""),
        ],
        None: [(("objective",), None), (None, "score")],
    },
    "_uncertainty_arrives": {
        True: [(True, True), (False, False), (False, None)],
        False: [(True, False)],
        None: [(True, None)],
    },
    "_weights_fit": {
        True: [(2, 2), (None, 2), (None, None)],
        False: [(2, 1), (1, 2)],
        None: [(2, None)],
    },
}


def test_every_rule_has_a_case_for_each_answer() -> None:
    rules = {
        name
        for name, value in vars(_rules).items()
        if inspect.isfunction(value) and value.__module__ == _rules.__name__
    }
    assert rules == set(_CASES)
    assert all(
        answers.keys() == {True, False, None} and all(answers.values())
        for answers in _CASES.values()
    )


@pytest.mark.parametrize(
    ("name", "arguments", "answer"),
    [
        (name, arguments, answer)
        for name, answers in _CASES.items()
        for answer, cases in answers.items()
        for arguments in cases
    ],
)
def test_a_rule_compares_the_need_with_what_arrives(
    name: str, arguments: tuple[Any, ...], answer: bool | None
) -> None:
    assert getattr(_rules, name)(*arguments) is answer
