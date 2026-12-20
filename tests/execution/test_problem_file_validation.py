"""Driven problem-file loading validates its declared components."""

from __future__ import annotations

import textwrap

import pytest

from saealib.exceptions import ValidationError
from saealib.execution.driving import Optimizer

_PROBLEM = """
import numpy as np
from saealib import Problem
problem = Problem(func=lambda x: float(np.sum(x * x)), dim=2, n_obj=1,
                 direction=np.array([-1.]), lb=[-1., -1.], ub=[1., 1.])
"""


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("algorithm", "'not an algorithm'"),
        ("strategy", "'not a strategy'"),
        ("surrogate_manager", "object()"),
        ("evaluation_planner", "object()"),
        ("feedback_builder", "object()"),
        ("termination", "'not a termination'"),
        ("seed", "7"),
    ],
)
def test_problem_file_rejects_invalid_component_variables(
    tmp_path, name: str, value: str
) -> None:
    path = tmp_path / "problem.py"
    path.write_text(textwrap.dedent(_PROBLEM) + f"\n{name} = {value}\n")

    with pytest.raises(ValidationError, match=name):
        Optimizer.from_problem_file(path)


def test_problem_file_requires_a_problem_instance(tmp_path) -> None:
    path = tmp_path / "problem.py"
    path.write_text("problem = 'not a problem'\n")

    with pytest.raises(ValidationError, match="Problem instance"):
        Optimizer.from_problem_file(path)


def test_problem_file_requires_a_problem_variable(tmp_path) -> None:
    path = tmp_path / "problem.py"
    path.write_text("value = 1\n")

    with pytest.raises(ValidationError, match="problem"):
        Optimizer.from_problem_file(path)
