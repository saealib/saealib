from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest

from saealib._deprecation import (
    _stacklevel_outside_package,
    deprecated_argument_alias,
    deprecated_function,
    warn_deprecated,
)
from saealib.comparators import SingleObjectiveComparator
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.exceptions import ValidationError
from saealib.problem import Problem


def _problem() -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )


def test_warn_deprecated_includes_release_and_replacement() -> None:
    with pytest.warns(
        DeprecationWarning,
        match="probe is deprecated since 0.2.0; use replacement_api instead",
    ):
        warn_deprecated(
            "probe",
            since="0.2.0",
            replacement="replacement_api",
            stacklevel=1,
        )


def test_deprecated_function_can_warn_conditionally() -> None:
    @deprecated_function(
        since="0.2.0",
        replacement="replacement_api",
        condition=lambda enabled: enabled,
    )
    def function(enabled: bool) -> bool:
        return enabled

    with pytest.warns(
        DeprecationWarning,
        match=r"deprecated since 0\.2\.0; use replacement_api instead",
    ):
        assert function(True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert not function(False)


def test_deprecated_argument_alias_preserves_precedence() -> None:
    with pytest.warns(
        DeprecationWarning,
        match=r"deprecated since 0\.2\.0; use Probe\.new_name instead",
    ):
        assert (
            deprecated_argument_alias(
                "alias",
                "canonical",
                owner="Probe",
                old_name="old_name",
                new_name="new_name",
                since="0.2.0",
                stacklevel=1,
            )
            == "canonical"
        )


class _DenseView:
    def get_view(self, genomes):
        return genomes.array


def _archive_attrs() -> list[PopulationAttribute]:
    return [
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, ()),
    ]


def test_population_dense_view_warns_and_keeps_alias() -> None:
    view = _DenseView()
    with pytest.warns(
        DeprecationWarning,
        match=(
            "Population.dense_view is deprecated since 0.2.0; "
            "use Population.dense_numeric_view instead"
        ),
    ) as caught:
        population = Population(_archive_attrs(), dense_view=view)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert population._dense_numeric_view is view


@pytest.mark.parametrize(
    ("archive_type", "warning_name"),
    [(Archive, "Archive"), (ParetoArchive, "ParetoArchive")],
)
def test_archive_dense_view_warns_and_keeps_alias(archive_type, warning_name) -> None:
    view = _DenseView()
    with pytest.warns(
        DeprecationWarning,
        match=(
            f"{warning_name}.dense_view is deprecated since 0.2.0; "
            f"use {warning_name}.dense_numeric_view instead"
        ),
    ) as caught:
        if archive_type is ParetoArchive:
            archive = archive_type(
                _archive_attrs(), dense_view=view, direction=np.array([-1.0])
            )
        else:
            archive = archive_type(_archive_attrs(), dense_view=view)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert archive._dense_numeric_view is view


@pytest.mark.parametrize("failure", [AttributeError, ValueError, RuntimeError])
def test_stack_level_falls_back_to_the_default_when_frame_introspection_fails(
    monkeypatch, failure
) -> None:
    def refuse(depth: int = 0):
        raise failure("frame access refused")

    monkeypatch.setattr(sys, "_getframe", refuse)

    assert _stacklevel_outside_package(default=7) == 7


@pytest.mark.parametrize(
    ("argument", "replacement"),
    (
        ("handler", "Optimizer("),
        ("cv_aggregator", "Optimizer(problem, violation_aggregator=...)"),
        ("comparator", "Optimizer(problem, comparator=...)"),
        ("eps_cv", "Optimizer(problem, comparator=...)"),
        ("eps_obj", "Optimizer(problem, comparator=...)"),
    ),
)
def test_removed_problem_arguments_name_their_replacements(
    argument: str, replacement: str
) -> None:
    with pytest.raises(ValidationError) as raised:
        Problem(
            lambda x: float(np.sum(np.asarray(x) ** 2)),
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0],
            ub=[1.0],
            **{argument: object()},
        )
    message = str(raised.value)
    assert f"Problem({argument}=...)" in message
    assert replacement in message
    assert "Optimizer(problem" in message
