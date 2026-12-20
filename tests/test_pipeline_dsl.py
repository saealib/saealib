from __future__ import annotations

import pytest

from saealib import Branch, Condition, Loop, Pipeline, Repeat
from saealib.core import ComponentContract, StateContract
from saealib.exceptions import ValidationError


class _Component:
    def __init__(self, name: str) -> None:
        self.name = name

    def contract(self) -> ComponentContract:
        return ComponentContract()


class _Condition(Condition):
    def __init__(self, state: StateContract | None = None) -> None:
        self._state = state or StateContract()

    def contract(self) -> StateContract:
        return self._state

    def evaluate(self, context: object) -> bool:
        del context
        return True


def test_pipeline_is_structural_and_accepts_steps_keyword() -> None:
    pipeline = Pipeline(steps=[_Component("one")])

    assert not hasattr(pipeline, "execute")
    assert pipeline.stages is pipeline.steps
    entry = pipeline["one"]
    assert isinstance(entry, _Component)
    assert entry.name == "one"


@pytest.mark.parametrize("count", [-1, True, "2"])
def test_repeat_rejects_invalid_count(count: object) -> None:
    with pytest.raises(ValidationError):
        Repeat(_Component("body"), count)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


def test_loop_and_branch_validate_conditions() -> None:
    with pytest.raises(ValidationError):
        Loop(_Component("body"), until=object())  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValidationError):
        Branch(object(), then=_Component("body"))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
