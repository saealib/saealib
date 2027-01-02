from __future__ import annotations

import sys
import warnings
from typing import Any

import numpy as np
import pytest

from saealib import Optimizer
from saealib._deprecation import (
    _stacklevel_outside_package,
    deprecated_argument_alias,
    deprecated_function,
    warn_deprecated,
)
from saealib.comparator import SingleObjective
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.initializer import LHS
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.strategy import Direct
from saealib.termination import max_fe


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
    removed: Any = {argument: object()}
    with pytest.raises(ValidationError) as raised:
        Problem(
            lambda x: float(np.sum(np.asarray(x) ** 2)),
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0],
            ub=[1.0],
            **removed,
        )
    message = str(raised.value)
    assert f"Problem({argument}=...)" in message
    assert replacement in message
    assert "Optimizer(problem" in message


@pytest.fixture
def removable_problem() -> Problem:
    return Problem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0],
        ub=[1.0],
    )


@pytest.mark.parametrize(
    "argument",
    ("comparator", "eps_cv", "eps_obj", "handler"),
)
def test_removed_problem_attribute_assignment_matches_constructor_error(
    removable_problem: Problem, argument: str
) -> None:
    removed: Any = {argument: object()}
    with pytest.raises(ValidationError) as constructed:
        Problem(
            lambda x: float(np.sum(np.asarray(x) ** 2)),
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0],
            ub=[1.0],
            **removed,
        )
    with pytest.raises(ValidationError) as assigned:
        setattr(removable_problem, argument, object())
    assert str(assigned.value) == str(constructed.value)
    assert f"Problem({argument}=...)" in str(assigned.value)
    assert argument not in dir(removable_problem)
    assert argument not in vars(removable_problem)
    assert not hasattr(removable_problem, argument)
    assert not hasattr(Problem, argument)
    with pytest.raises(AttributeError) as read:
        getattr(removable_problem, argument)
    assert argument in str(read.value)
    assert "use " in str(read.value)


@pytest.mark.parametrize("argument", ("comparator", "eps_cv", "eps_obj", "handler"))
def test_removed_problem_attribute_assignment_is_refused_on_subclasses(
    argument: str,
) -> None:
    class DerivedProblem(Problem):
        pass

    problem = DerivedProblem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0],
        ub=[1.0],
    )
    with pytest.raises(ValidationError, match=rf"Problem\({argument}=\.\.\.\)"):
        setattr(problem, argument, object())


@pytest.mark.parametrize("argument", ("cv_aggregator", "fidelity"))
def test_unconfirmed_problem_attribute_assignment_is_not_refused(
    removable_problem: Problem, argument: str
) -> None:
    marker = object()
    setattr(removable_problem, argument, marker)
    assert getattr(removable_problem, argument) is marker


def test_removed_problem_guidance_names_resolve_in_current_api() -> None:
    import inspect

    import saealib as sl

    for argument in ("comparator", "eps_cv", "eps_obj", "handler"):
        removed: Any = {argument: object()}
        with pytest.raises(ValidationError) as raised:
            Problem(
                lambda x: float(np.sum(np.asarray(x) ** 2)),
                dim=1,
                n_obj=1,
                direction=np.array([-1.0]),
                lb=[-1.0],
                ub=[1.0],
                **removed,
            )
        message = str(raised.value)
        assert "Optimizer" in message
        assert callable(sl.Optimizer)
        if argument in ("eps_cv", "handler"):
            assert "controller.EpsilonSchedule" in message
            assert callable(sl.controller.EpsilonSchedule)
            assert "Runtime.add_controller" in message
            assert callable(sl.Runtime.add_controller)
        if argument in ("eps_cv", "eps_obj"):
            assert "comparator" in message
            if argument == "eps_cv":
                assert "comparator.constraint_rule.FeasibilityFirst" in message
                assert callable(sl.comparator.constraint_rule.FeasibilityFirst)
                assert (
                    "eps_cv"
                    in inspect.signature(
                        sl.comparator.constraint_rule.FeasibilityFirst
                    ).parameters
                )
            else:
                assert (
                    "eps_obj"
                    in inspect.signature(sl.comparator.SingleObjective).parameters
                )
    assert {"repair", "violation_aggregator", "comparator"} <= set(
        inspect.signature(sl.Optimizer).parameters
    )


@pytest.fixture
def removable_optimizer() -> Optimizer:
    return Optimizer(
        Problem(
            lambda x: float(np.sum(np.asarray(x) ** 2)),
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0],
            ub=[1.0],
        )
    )


@pytest.mark.parametrize(
    ("attribute", "expected"),
    [
        ("algorithm", ("Optimizer(problem, algorithm=...)", "strategy.algorithm")),
        (
            "evaluation_planner",
            (
                "evaluation_planner",
                "ReplaceComponent('strategy.evaluation_planner', ...)",
            ),
        ),
        (
            "feedback_builder",
            ("feedback", "ReplaceComponent('strategy.feedback', ...)"),
        ),
        (
            "acquisition",
            ("acquisition", "ReplaceComponent('strategy.acquisition', ...)"),
        ),
        (
            "surrogate_manager",
            (
                "Optimizer(problem, surrogate=...)",
                "ReplaceComponent('strategy.surrogate_manager', ...)",
            ),
        ),
        (
            "evaluator",
            ("create_runtime(evaluator=...)", "minimize(..., evaluator=...)"),
        ),
        ("history_channels", ("create_runtime(record=...)", "record")),
        (
            "async_evaluation_scheduler",
            ("evaluator.Async", "strategy.SteadyState"),
        ),
        ("cbmanager", ("Runtime.callbacks",)),
        ("instance_name", ("remove instance_name",)),
        (
            "surrogate",
            (
                "Optimizer(problem, surrogate=...)",
                "ReplaceComponent('strategy.surrogate_manager', ...)",
            ),
        ),
    ],
)
def test_removed_optimizer_attributes_refuse_assignment_with_current_guidance(
    removable_optimizer: Optimizer, attribute: str, expected: tuple[str, ...]
) -> None:
    with pytest.raises(ConfigurationError) as assigned:
        setattr(removable_optimizer, attribute, object())
    assert assigned.value.code == "unknown_declared_value"
    message = str(assigned.value)
    assert attribute in message
    for fragment in expected:
        assert fragment in message
    assert attribute not in dir(removable_optimizer)
    assert attribute not in vars(removable_optimizer)
    assert not hasattr(removable_optimizer, attribute)
    assert attribute not in dir(Optimizer)
    assert not hasattr(Optimizer, attribute)
    with pytest.raises(AttributeError) as read:
        getattr(removable_optimizer, attribute)
    assert attribute in str(read.value)
    for fragment in expected:
        assert fragment in str(read.value)


def test_removed_optimizer_attribute_assignment_is_refused_on_subclasses() -> None:
    class DerivedOptimizer(Optimizer):
        pass

    optimizer = DerivedOptimizer(
        Problem(
            lambda x: float(np.sum(np.asarray(x) ** 2)),
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0],
            ub=[1.0],
        )
    )
    with pytest.raises(ConfigurationError) as assigned:
        optimizer.algorithm = object()
    assert "algorithm" in str(assigned.value)
    assert "strategy.algorithm" in str(assigned.value)


def test_optimizer_keeps_working_child_attribute_assignments(
    removable_optimizer: Optimizer,
) -> None:
    strategy = Direct(2)
    comparator = SingleObjective()
    termination = max_fe(3)
    initializer = LHS(2, 2, seed=0)

    removable_optimizer.strategy = strategy
    removable_optimizer.comparator = comparator
    removable_optimizer.termination = termination
    removable_optimizer.initializer = initializer

    assert removable_optimizer.strategy is strategy
    assert removable_optimizer.comparator is comparator
    assert removable_optimizer.termination is termination
    assert removable_optimizer.initializer is initializer


def test_removed_comparator_eps_cv_assignment_guides_to_constraint_rule() -> None:
    comparator = SingleObjective()
    with pytest.raises(ConfigurationError) as assigned:
        comparator.eps_cv = 0.5
    assert assigned.value.code == "unknown_declared_value"
    message = str(assigned.value)
    assert "eps_cv" in message
    assert "comparator.constraint_rule.FeasibilityFirst(eps_cv=...)" in message
    assert "controller.EpsilonSchedule" in message
    assert "eps_cv" not in dir(comparator)
    assert "eps_cv" not in vars(comparator)
    assert not hasattr(comparator, "eps_cv")
    with pytest.raises(AttributeError) as read:
        getattr(comparator, "eps_cv")
    assert "eps_cv" in str(read.value)
    assert "comparator.constraint_rule.FeasibilityFirst" in str(read.value)
    comparator.constraint_rule.eps_cv = 0.25
    assert comparator.constraint_rule.eps_cv == 0.25
