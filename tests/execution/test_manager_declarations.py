"""What a surrogate manager with its own ``predict`` states about its predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import diagnostics_root, individual_strategy

from saealib import (
    GA,
    CompositeAcquisition,
    CompositeSurrogateManager,
    CrossoverBLXAlpha,
    ExpectedImprovement,
    GenerationBasedStrategy,
    GlobalSurrogateManager,
    LHSInitializer,
    MeanPrediction,
    MutationUniform,
    Optimizer,
    PointwiseAcquisition,
    PredictedFeedback,
    PreSelectionStrategy,
    Problem,
    SequentialSelection,
    SklearnGPRSurrogate,
    Termination,
    TruncationSelection,
    max_gen,
    product_combine,
)
from saealib.diagnostics import Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.preparation import preparation_diagnostics
from saealib.surrogate import ArchiveObjectiveSet, TopKBipartitionSet
from saealib.surrogate.manager import SurrogateManager
from saealib.surrogate.prediction import PredictionChannel, SurrogatePrediction

_CODES = {
    "cannot_verify_surrogate_uncertainty",
    "missing_acquisition_channel",
    "missing_declaration",
    "objective_count_mismatch",
    "prediction_kind_mismatch",
    "surrogate_uncertainty_mismatch",
    "unknown_declared_value",
}
MISMATCH = (Severity.ERROR, "prediction_kind_mismatch")
MISSING = (Severity.ERROR, "missing_acquisition_channel")


class _Returning(SurrogateManager):
    """Return zeros in the given channels."""

    predicts = "objective"
    provides_uncertainty = False

    def __init__(self, **kinds: str | None) -> None:
        self.kinds = kinds

    def fit(self, archive, **options):
        """Nothing to train."""

    def predict(self, candidates_x, archive, **options):
        n = len(candidates_x)
        return SurrogatePrediction(
            {
                name: PredictionChannel(np.arange(float(n))[:, None], kind=kind)
                for name, kind in self.kinds.items()
            }
        )


def _stating(predicts: Any, uncertainty: Any = False, **kinds: str | None) -> Any:
    attributes = {"predicts": predicts, "provides_uncertainty": uncertainty}
    return type("Own", (_Returning,), attributes)(**(kinds or {"objective": None}))


class _Labels(PointwiseAcquisition):
    reads = ("score",)
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        return prediction.channels[self.channel].value[:, 0]


class _Ranks(_Labels):
    channel = "rank"


def _codes(manager: Any, acquisition: Any) -> list[tuple[Severity, str]]:
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(
        individual_strategy(problem, manager=manager, acquisition=acquisition)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return [(d.severity, d.code) for d in diagnostics if d.code in _CODES]


def _optimizer(manager: Any, acquisition: Any, **options: Any) -> tuple[Any, list]:
    evaluated: list[float] = []

    def sphere(x: np.ndarray) -> float:
        evaluated.append(float(x @ x))
        return evaluated[-1]

    ga = GA(
        CrossoverBLXAlpha(1.0, 0.5),
        MutationUniform(prob_var=0.3),
        SequentialSelection(),
        TruncationSelection(),
    )
    strategy = options.pop("strategy", None) or PreSelectionStrategy(
        6, 2, surrogate_manager=manager, acquisition=acquisition, **options
    )
    problem = Problem(
        sphere, dim=2, n_obj=1, lb=[-1.0] * 2, ub=[1.0] * 2, direction=np.array([-1.0])
    )
    root = Optimizer(
        problem,
        algorithm=ga,
        strategy=strategy,
        initializer=LHSInitializer(n_init_archive=8, n_init_population=8),
        termination=Termination(max_gen(2)),
    )
    return root, evaluated


def _run(manager: Any, acquisition: Any, **options: Any) -> int:
    root, evaluated = _optimizer(manager, acquisition, **options)
    with root.create_runtime(seed=0) as runtime:
        runtime.run()
    return len(evaluated)


@pytest.mark.parametrize("base", [SurrogateManager, GlobalSurrogateManager])
@pytest.mark.parametrize(
    ("stated", "line"),
    [
        ({"provides_uncertainty": True}, "    predicts = 'training_set'  # what the"),
        ({"predicts": "score"}, "    provides_uncertainty = True  # returns"),
    ],
)
def test_a_class_that_predicts_states_both_attributes(
    base: type, stated: dict[str, Any], line: str
) -> None:
    methods = {"predict": _Returning.predict}
    with pytest.raises(ConfigurationError, match="Own defines predict") as refusal:
        type("Own", (base,), {**methods, **stated})
    assert refusal.value.code == "missing_declaration"
    assert line in str(refusal.value)


def test_a_manager_that_leaves_predict_alone_states_nothing() -> None:
    class Own(GlobalSurrogateManager):
        def on_generation_end(self, gen, archive):
            """Nothing to do."""

    manager = Own(SklearnGPRSurrogate())
    assert manager.predicts is None
    assert manager.provides_uncertainty is None
    assert _codes(manager, ExpectedImprovement()) == []


@pytest.mark.parametrize(
    ("predicts", "acquisition", "expected"),
    [
        ("objective", MeanPrediction, []),
        ("objective", _Labels, [MISMATCH]),
        ("score", _Labels, []),
        ("constraint", MeanPrediction, [MISMATCH]),
        ("unknown", _Labels, []),
        ({"objective": "score"}, _Labels, []),
        ({"objective": "objective", "rank": "score"}, _Ranks, []),
        ({"objective": "objective", "rank": "constraint"}, _Ranks, [MISMATCH]),
        ({"objective": "objective", "rank": "unknown"}, _Ranks, []),
        ({"objective": "score"}, _Ranks, [MISSING]),
        ({"rank": "score"}, MeanPrediction, [MISSING]),
        ("score", _Ranks, []),
        ("constraint", _Ranks, []),
    ],
)
def test_declared_predictions_are_checked_at_the_start(
    predicts: Any, acquisition: Any, expected: list[Any]
) -> None:
    assert _codes(_stating(predicts), acquisition()) == expected


@pytest.mark.parametrize(
    ("uncertainty", "expected"),
    [
        (True, []),
        ({"objective": True, "rank": False}, []),
        (False, [(Severity.ERROR, "surrogate_uncertainty_mismatch")]),
        (
            {"objective": False, "rank": True},
            [(Severity.ERROR, "surrogate_uncertainty_mismatch")],
        ),
        ("unknown", [(Severity.WARNING, "cannot_verify_surrogate_uncertainty")]),
        ({"rank": True}, [(Severity.WARNING, "cannot_verify_surrogate_uncertainty")]),
    ],
)
def test_declared_uncertainty_is_checked_at_the_start(
    uncertainty: Any, expected: list[Any]
) -> None:
    assert _codes(_stating("objective", uncertainty), ExpectedImprovement()) == expected


def test_the_kind_and_uncertainty_of_a_named_channel_reach_a_composite_part() -> None:
    manager = _stating(
        {"objective": "objective", "rank": "score"}, {"objective": True, "rank": False}
    )
    acquisition = CompositeAcquisition({"rank": ExpectedImprovement()}, product_combine)
    assert sorted(code for _, code in _codes(manager, acquisition)) == [
        "prediction_kind_mismatch",
        "surrogate_uncertainty_mismatch",
    ]


def test_a_manager_inside_a_composite_needs_the_channel_objective() -> None:
    inside = CompositeSurrogateManager({"a": _stating({"rank": "score"})})
    acquisition = CompositeAcquisition({"a": MeanPrediction()}, product_combine)
    assert _codes(inside, acquisition)[0] == MISSING


@pytest.mark.parametrize(
    ("training_set", "expected"),
    [(ArchiveObjectiveSet, []), (TopKBipartitionSet, [MISMATCH])],
)
def test_the_kind_of_the_training_set_can_be_kept(
    training_set: Any, expected: list[Any]
) -> None:
    class Kept(GlobalSurrogateManager):
        predicts = "training_set"
        provides_uncertainty = True

        def predict(self, candidates_x, archive, **options):
            return super().predict(candidates_x, archive, **options)

    found = _codes(Kept(SklearnGPRSurrogate(), training_set()), ExpectedImprovement())
    assert found == expected


def test_the_kind_of_a_training_set_needs_a_training_set() -> None:
    assert _codes(_stating("training_set"), MeanPrediction()) == [
        (Severity.ERROR, "unknown_declared_value")
    ]


def test_a_value_set_on_the_instance_is_checked_at_the_start() -> None:
    manager = _stating("objective")
    manager.predicts = "labels"
    assert _codes(manager, MeanPrediction()) == [
        (Severity.ERROR, "unknown_declared_value")
    ]


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("predicts", ["unknown", {"objective": "unknown"}])
def test_a_channel_that_states_no_kind_is_refused_before_it_is_scored(
    predicts: Any, inside: bool
) -> None:
    scored: list[Any] = []

    class Watching(MeanPrediction):
        reads = ("objective", "score", "constraint")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            scored.append(prediction)
            return super().score(prediction, reference, rng)

    manager = _stating(predicts)
    if inside:
        manager = CompositeSurrogateManager({"objective": manager})
    root, evaluated = _optimizer(manager, Watching())
    with (
        root.create_runtime(seed=0) as runtime,
        pytest.raises(
            ConfigurationError, match="channel 'objective' does not"
        ) as error,
    ):
        runtime.run()
    assert "its channel 'objective'" in str(error.value)
    assert "PredictionChannel(value, kind=...)" in str(error.value)
    assert (len(evaluated), scored) == (8, [])


def test_a_generation_without_evaluations_refuses_a_channel_without_a_kind() -> None:
    strategy = GenerationBasedStrategy(
        1, surrogate_manager=_stating("unknown"), acquisition=MeanPrediction()
    )
    root, _ = _optimizer(None, None, strategy=strategy)
    with (
        root.create_runtime(seed=0) as runtime,
        pytest.raises(ConfigurationError, match="does not state what it holds"),
    ):
        runtime.run()


def test_a_channel_that_states_its_kind_is_checked_when_it_is_scored() -> None:
    manager = _stating("unknown", "unknown", objective="score")
    assert _run(manager, _Labels()) > 8
    with pytest.raises(ConfigurationError, match="predicts labels or ranks") as refusal:
        _run(manager, ExpectedImprovement(reference=0.0))
    assert refusal.value.code == "prediction_kind_mismatch"


@pytest.mark.parametrize("predicts", ["score", {"objective": "score"}])
def test_the_declaration_counts_for_what_is_returned(predicts: Any) -> None:
    """Labels are larger is better, so the last candidate is preferred."""
    seen: list[np.ndarray] = []

    class Watching(MeanPrediction):
        reads = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            scores = super().score(prediction, reference, rng)
            seen.append(scores)
            return scores

    _run(_stating(predicts, objective="objective"), Watching())
    assert seen
    assert all((np.diff(scores) > 0).all() for scores in seen)


def test_one_declared_kind_leaves_the_kind_another_channel_states() -> None:
    kinds: list[dict[str, str | None]] = []

    class Watching(_Labels):
        reads = ("score",)
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            kinds.append({n: c.kind for n, c in prediction.channels.items()})
            return super().score(prediction, reference, rng)

    manager = _stating("score", objective=None, g="constraint", rank=None)
    _run(manager, Watching())
    assert kinds[0] == {"objective": "score", "g": "constraint", "rank": "score"}


@pytest.mark.parametrize("predicts", ["score", {"rank": "score"}])
def test_predictions_without_objectives_are_not_fed_back(predicts: Any) -> None:
    root, _ = _optimizer(
        _stating(predicts), _Labels(), feedback_builder=PredictedFeedback()
    )
    with pytest.raises(ConfigurationError, match="PredictedFeedback feeds"):
        root.create_runtime(seed=0)


def test_a_predict_assigned_later_needs_both_attributes() -> None:
    own: Any = type("Own", (GlobalSurrogateManager,), {})
    manager = own(SklearnGPRSurrogate())
    assert _codes(manager, MeanPrediction()) == []
    own.predict = _Returning.predict
    assert _codes(manager, MeanPrediction()) == [
        (Severity.ERROR, "missing_declaration"),
        (Severity.ERROR, "missing_declaration"),
    ]


def test_weights_are_not_counted_for_a_manager_with_its_own_columns() -> None:
    weighted = MeanPrediction(weights=np.ones(3))
    for manager, expected in (
        (_stating("objective"), []),
        (GlobalSurrogateManager(SklearnGPRSurrogate()), ["objective_count_mismatch"]),
    ):
        root, _ = _optimizer(manager, weighted)
        found = [d.code for d in root.diagnose() if d.severity is Severity.ERROR]
        assert found == expected


def test_a_channel_refuses_an_unknown_kind() -> None:
    with pytest.raises(ValidationError, match="kind is 'labels'; use one of"):
        PredictionChannel(np.zeros((1, 1)), kind="labels")
