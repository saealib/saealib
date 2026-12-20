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
from saealib.core.compiler.contract_diagnostics import (
    _optimizer_configuration_diagnostics,
)
from saealib.core.compiler.lowerer import lower_pipeline
from saealib.execution import (
    SerialEvaluator,
)
from saealib.identity import PopulationAttribute
from saealib.pipeline import Pipeline
from saealib.population import Archive, ParetoArchive, Population
from saealib.problem import ConstraintHandler, Problem
from saealib.stages import (
    ArchiveUpdateStage,
    AskStage,
    CountGenerationStage,
    EvaluationAcknowledgeStage,
    EvaluationApplyStage,
    EvaluationCollectStage,
    EvaluationPlanStage,
    EvaluationSubmitStage,
    FeedbackStage,
    TellStage,
    stage_component,
)
from saealib.strategies.base import OptimizationStrategy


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


class _GraphOnlyStrategy(OptimizationStrategy):
    """Custom strategy that lowers its own component graph."""

    requires_surrogate = False

    def build_graph(self, provider):
        return lower_pipeline(
            Pipeline(
                steps=[
                    stage_component(CountGenerationStage()),
                    stage_component(AskStage(provider.algorithm, n_offspring=2)),
                    stage_component(EvaluationPlanStage(None)),
                    stage_component(EvaluationSubmitStage(provider.evaluator)),
                    stage_component(EvaluationCollectStage(provider.evaluator)),
                    stage_component(EvaluationApplyStage()),
                    stage_component(ArchiveUpdateStage()),
                    stage_component(FeedbackStage(provider.feedback_builder)),
                    stage_component(TellStage(provider.algorithm)),
                    stage_component(EvaluationAcknowledgeStage(provider.evaluator)),
                ]
            )
        )


@pytest.mark.parametrize("failure", [AttributeError, ValueError, RuntimeError])
def test_stack_level_falls_back_to_the_default_when_frame_introspection_fails(
    monkeypatch, failure
) -> None:
    def refuse(depth: int = 0):
        raise failure("frame access refused")

    monkeypatch.setattr(sys, "_getframe", refuse)

    assert _stacklevel_outside_package(default=7) == 7


def test_build_graph_override_strategy_keeps_its_surrogate_requirement() -> None:
    class SurrogateGraphOnlyStrategy(_GraphOnlyStrategy):
        requires_surrogate = True

    strategy = SurrogateGraphOnlyStrategy()
    findings = _optimizer_configuration_diagnostics(
        {
            "algorithm": object(),
            "strategy": strategy,
            "initializer": object(),
            "termination": object(),
            "surrogate_manager": None,
            "acquisition": None,
            "evaluation_planner": None,
            "feedback_builder": None,
            "evaluator": SerialEvaluator(),
            "cbmanager": object(),
        },
        {},
        _problem(),
        SerialEvaluator(),
    )

    assert any(finding.code == "missing_surrogate_manager" for finding in findings)


def test_the_epsilon_constraint_handler_names_its_replacements() -> None:
    from saealib import EpsilonConstraintHandler, linear_epsilon_schedule

    with pytest.warns(DeprecationWarning) as captured:
        EpsilonConstraintHandler(linear_epsilon_schedule(eps0=0.4, n_gen=3))

    message = str(captured[0].message)
    assert "cv_aggregator" in message
    assert "EpsilonSchedule" in message
    assert captured[0].filename == __file__


def test_problem_eps_cv_names_the_schedule_and_the_aggregator() -> None:
    with pytest.warns(DeprecationWarning) as captured:
        Problem(
            lambda x: float(np.sum(np.asarray(x) ** 2)),
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0],
            ub=[1.0],
            eps_cv=1e-3,
        )

    message = str(captured[0].message)
    assert "EpsilonSchedule" in message
    assert "cv_aggregator" in message
    assert "EpsilonConstraintHandler" not in message


def test_a_handler_that_moves_its_threshold_is_reported_as_a_warning() -> None:
    from saealib import (
        EpsilonConstraintHandler,
        StaticToleranceHandler,
        linear_epsilon_schedule,
    )

    def diagnostics(handler: ConstraintHandler) -> list[str]:
        problem = Problem(
            lambda x: float(np.asarray(x)[0]) ** 2,
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0],
            ub=[1.0],
            handler=handler,
        )
        return [
            item.code
            for item in _optimizer_configuration_diagnostics({}, {}, problem, None)
        ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        moving = EpsilonConstraintHandler(linear_epsilon_schedule(eps0=0.4, n_gen=3))
    assert "constraint_handler_threshold_moves" in diagnostics(moving)
    assert "constraint_handler_threshold_moves" not in diagnostics(
        StaticToleranceHandler()
    )
