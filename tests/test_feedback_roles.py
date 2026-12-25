"""The role the feedback-builder base carries, and what a call may read.

A builder takes the candidates, the prediction, the evaluation and the
evaluated indices as arguments, borrows the population and comparator of the
run, and reads the objective count from the problem it is given or from the
problem a run bound to it.
"""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest
from _support.operator_fixtures import single_objective_comparator

from saealib._observations import (
    ObservationBatch,
    ObservationRecord,
    ObservationRecords,
    ObservationSchema,
)
from saealib.component._bindings import (
    _binding_of,
    _BindingStore,
)
from saealib.component.position import Position
from saealib.component.roles import ParameterKind, role_method, roles_of
from saealib.evaluators import EvaluationResult
from saealib.exceptions import ConfigurationError
from saealib.feedback import (
    ComparatorWorstFallback,
    FeedbackBuilder,
    MixedFeedback,
    NoFeedback,
    PredictedFeedback,
    TrueOnlyFeedback,
)
from saealib.population import Population, PopulationAttribute
from saealib.problem import Problem
from saealib.registry import build, to_spec
from saealib.surrogate.prediction import PredictionChannel, SurrogatePrediction


def _problem(n_obj: int = 1) -> Problem:
    return Problem(
        func=lambda x: np.array([float(np.sum(x))] * n_obj),
        dim=1,
        n_obj=n_obj,
        direction=np.array([-1.0] * n_obj),
        lb=[-1.0],
        ub=[1.0],
    )


def _population() -> Population:
    attributes = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (1,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,)),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]
    population = Population(attributes, 4)
    population._extend_internal(
        {
            "id": np.array([10, 11], dtype=np.int64),
            "x": np.array([[0.1], [0.2]], dtype=np.float64),
            "f": np.array([[1.0], [3.0]], dtype=np.float64),
            "g": np.empty((2, 0), dtype=np.float64),
            "cv": np.zeros(2, dtype=np.float64),
        },
        preserve_ids=True,
    )
    return population


def _prediction() -> SurrogatePrediction:
    return SurrogatePrediction(
        {"objective": PredictionChannel(np.array([[4.0], [6.0]]))}
    )


def _borrowed(population: Population | None = None) -> dict:
    return {
        "population": _population() if population is None else population,
        "comparator": single_objective_comparator(),
    }


def _bound(builder, problem: Problem):
    store = _BindingStore()
    store.bind(
        builder, position=Position.root(), rng=np.random.default_rng(0), problem=problem
    )
    return store


def test_the_feedback_base_carries_its_role() -> None:
    carried = roles_of(FeedbackBuilder)
    assert [role.name for role in carried] == ["feedback"]
    assert [method.name for method in carried[0].methods] == ["build"]
    for builder in (TrueOnlyFeedback(), MixedFeedback(), ComparatorWorstFallback()):
        assert roles_of(type(builder))[0].name == "feedback"


def test_the_role_parameters_are_the_borrowed_values() -> None:
    definition = role_method(FeedbackBuilder, "build")
    assert definition is not None
    assert definition.parameter_names == (
        "candidates",
        "prediction",
        "evaluation",
        "evaluated_indices",
        "problem",
        "population",
        "comparator",
    )
    parameters = {parameter.name: parameter for parameter in definition.parameters}
    assert parameters["problem"].kind is ParameterKind.POSITIONAL_OR_KEYWORD
    assert parameters["problem"].default is None
    for name in ("population", "comparator"):
        assert parameters[name].kind is ParameterKind.KEYWORD_ONLY
        assert not parameters[name].has_default


def test_an_unbound_builder_reads_the_problem_it_is_given() -> None:
    candidates = _population()
    evaluation = EvaluationResult(
        np.array([[4.0]]),
        np.empty((1, 0)),
        candidate_ids=np.array([10], dtype=np.int64),
    )
    builder = TrueOnlyFeedback()
    unbound = builder.build(
        candidates, None, evaluation, np.array([10]), _problem(), **_borrowed()
    )
    store = _bound(builder, _problem())
    try:
        bound = builder.build(
            candidates, None, evaluation, np.array([10]), **_borrowed()
        )
    finally:
        store.close()
    np.testing.assert_array_equal(bound.f, unbound.f)
    np.testing.assert_array_equal(bound.candidate_ids, unbound.candidate_ids)


def test_an_unbound_builder_without_a_problem_raises() -> None:
    candidates = _population()
    with pytest.raises(ConfigurationError) as true_only:
        TrueOnlyFeedback().build(candidates, None, None, [], **_borrowed())
    assert true_only.value.code == "component_unbound"
    with pytest.raises(ConfigurationError) as empty:
        NoFeedback().build(candidates, None, None, [], **_borrowed())
    assert empty.value.code == "component_unbound"
    with pytest.raises(ConfigurationError) as mixed:
        MixedFeedback().build(candidates, None, None, [], **_borrowed())
    assert mixed.value.code == "component_unbound"


def test_predicted_feedback_marks_rows_unevaluated() -> None:
    candidates = _population()
    predicted = PredictedFeedback().build(
        candidates, _prediction(), None, [], **_borrowed()
    )
    assert not np.any(predicted.evaluated_mask)
    np.testing.assert_array_equal(predicted.source, [1, 1])


def test_predicted_feedback_and_the_evaluation_width_need_no_problem() -> None:
    candidates = _population()
    predicted = PredictedFeedback().build(
        candidates, _prediction(), None, [], **_borrowed()
    )
    np.testing.assert_array_equal(predicted.f, [[4.0], [6.0]])
    batch = ObservationBatch(
        schema=ObservationSchema(objective_count=1),
        records=ObservationRecords(
            [
                ObservationRecord(
                    subject=("candidate", np.array([10], dtype=np.int64)),
                    quantity=("objective", 0),
                    value=4.0,
                    status="ok",
                    source="true",
                )
            ]
        ),
    )
    width = MixedFeedback().build(candidates, None, batch, [], **_borrowed())
    assert width.f[0, 0] == pytest.approx(4.0)
    assert np.isnan(width.f[1, 0])
    evaluation = EvaluationResult(
        np.array([[4.0]]),
        np.empty((1, 0)),
        candidate_ids=np.array([10], dtype=np.int64),
    )
    mixed = MixedFeedback().build(
        candidates, _prediction(), evaluation, np.array([10]), **_borrowed()
    )
    np.testing.assert_array_equal(mixed.f, [[4.0], [6.0]])


def test_the_fallback_borrows_the_population_and_comparator_it_is_given() -> None:
    candidates = _population()
    population = _population()
    population.update_rows(np.array([0, 1]), {"f": np.array([[1.0], [3.0]])})
    prediction = SurrogatePrediction(
        {"objective": PredictionChannel(np.array([[1.0], [np.nan]]))}
    )
    builder = ComparatorWorstFallback(MixedFeedback())
    borrowed = _borrowed(population)
    result = builder.build(candidates, prediction, None, [], _problem(), **borrowed)
    np.testing.assert_array_equal(result.source, [1, 2])
    np.testing.assert_array_equal(result.f[1], [3.0])

    store = _bound(builder, _problem())
    store.bind(
        builder.inner,
        position=Position.root().child_attribute("inner"),
        rng=np.random.default_rng(0),
        problem=_problem(),
    )
    try:
        bound = builder.build(
            candidates,
            prediction,
            None,
            [],
            population=population,
            comparator=single_objective_comparator(),
        )
    finally:
        store.close()
    np.testing.assert_array_equal(bound.f, result.f)


def test_a_renamed_role_parameter_is_refused() -> None:
    with pytest.raises(ConfigurationError) as refused:

        class Renamed(FeedbackBuilder):
            def build(  # ty: ignore[lost-keyword-for-regular-parameter]
                self,
                candidates,
                prediction,
                evaluation,
                indices,
                problem=None,
                *,
                population,
                comparator,
            ):
                return None

    assert refused.value.code == "role_signature_mismatch"
    assert "Renamed.build" in str(refused.value)


def test_an_override_with_trailing_kwargs_is_accepted() -> None:
    class Trailing(TrueOnlyFeedback):
        def build(
            self,
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem=None,
            *,
            population,
            comparator,
            **kwargs,
        ):
            return super().build(
                candidates,
                prediction,
                evaluation,
                evaluated_indices,
                problem,
                population=population,
                comparator=comparator,
            )

    assert roles_of(Trailing)[0].name == "feedback"
    result = Trailing().build(_population(), None, None, [], _problem(), **_borrowed())
    assert len(result.f) == 0


def test_a_builder_copy_pickles_and_serializes() -> None:
    builders = [
        TrueOnlyFeedback(),
        MixedFeedback(),
        NoFeedback(),
        PredictedFeedback(),
        ComparatorWorstFallback(MixedFeedback()),
    ]
    for builder in builders:
        spec = to_spec(builder)
        assert to_spec(build(spec)) == spec
        for clone in (
            copy.copy(builder),
            copy.deepcopy(builder),
            pickle.loads(pickle.dumps(builder)),
        ):
            assert to_spec(clone) == spec
            assert _binding_of(clone) is None
