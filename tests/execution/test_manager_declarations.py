"""What a surrogate manager with its own ``predict`` states about its predictions."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from _support.component_fakes import RecordingComparison
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import diagnostics_root, individual_strategy

import saealib.acquisition as _sl_acquisition
import saealib.surrogate.manager as _sl_surrogate_manager
from saealib import (
    AcquisitionResult,
    Optimizer,
    Problem,
    Termination,
    max_gen,
    product_combine,
)
from saealib.acquisition import (
    ExpectedImprovement,
    MeanPrediction,
    Novelty,
    PointwiseAcquisition,
)
from saealib.algorithm import GA
from saealib.crossover import BLXAlpha
from saealib.diagnostics import Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution.preparation import preparation_diagnostics
from saealib.feedback import Predicted
from saealib.initializer import LHS
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import (
    GenerationBased,
    PreSelection,
)
from saealib.surrogate import SklearnGPR
from saealib.surrogate.manager import (
    Global,
    Pairwise,
    SurrogateManager,
)
from saealib.surrogate.prediction import PredictedQuantity, SurrogatePrediction
from saealib.surrogate.training_set import (
    ArchiveObjective,
    TopKBipartition,
)
from saealib.survivor_selection import Truncation

_CODES = {
    "cannot_verify_acquisition_quantity",
    "cannot_verify_surrogate_uncertainty",
    "missing_acquisition_quantity",
    "missing_declaration",
    "objective_count_mismatch",
    "prediction_kind_mismatch",
    "surrogate_uncertainty_mismatch",
    "unknown_declared_value",
}
MISMATCH = (Severity.ERROR, "prediction_kind_mismatch")
MISSING = (Severity.ERROR, "missing_acquisition_quantity")
WARN = (Severity.WARNING, "cannot_verify_acquisition_quantity")


class _Returning(SurrogateManager):
    """Return zeros in the given quantities."""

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
                name: PredictedQuantity(np.arange(float(n))[:, None], kind=kind)
                for name, kind in self.kinds.items()
            }
        )


def _stating(predicts: Any, uncertainty: Any = False, **kinds: str | None) -> Any:
    attributes = {"predicts": predicts, "provides_uncertainty": uncertainty}
    return type("Own", (_Returning,), attributes)(**(kinds or {"objective": None}))


class _Labels(PointwiseAcquisition):
    accepts = ("score",)
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        quantity = prediction.quantities.get(self.quantities[0])
        if quantity is None:
            quantity = prediction.quantities[prediction._main]
        return quantity.value[:, 0]


class _Ranks(_Labels):
    quantities = ("rank",)


def _codes(manager: Any, acquisition: Any) -> list[tuple[Severity, str]]:
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(
        individual_strategy(problem, manager=manager, acquisition=acquisition)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return [(d.severity, d.code) for d in diagnostics if d.code in _CODES]


def _diagnostics(manager: Any, acquisition: Any) -> list[Any]:
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(
        individual_strategy(problem, manager=manager, acquisition=acquisition)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return list(diagnostics)


def _optimizer(manager: Any, acquisition: Any, **options: Any) -> tuple[Any, list]:
    evaluated: list[float] = []

    def sphere(x: np.ndarray) -> float:
        evaluated.append(float(x @ x))
        return evaluated[-1]

    ga = GA(
        BLXAlpha(1.0, 0.5),
        Uniform(prob_var=0.3),
        Sequential(),
        Truncation(),
    )
    strategy = options.pop("strategy", None) or PreSelection(
        6, 2, surrogate_manager=manager, acquisition=acquisition, **options
    )
    problem = Problem(
        sphere, dim=2, n_obj=1, lb=[-1.0] * 2, ub=[1.0] * 2, direction=np.array([-1.0])
    )
    root = Optimizer(
        problem,
        algorithm=ga,
        strategy=strategy,
        initializer=LHS(n_init_archive=8, n_init_population=8),
        termination=Termination(max_gen(2)),
    )
    return root, evaluated


def _run(manager: Any, acquisition: Any, checked_runtime: Any, **options: Any) -> int:
    root, evaluated = _optimizer(manager, acquisition, **options)
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    return len(evaluated)


@pytest.mark.parametrize("base", [SurrogateManager, Global])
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
    class Own(Global):
        def on_generation_end(self, gen, archive):
            """Nothing to do."""

    manager = Own(SklearnGPR())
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
        ("score", _Ranks, [WARN]),
        ("constraint", _Ranks, [WARN]),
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


def test_the_kind_and_uncertainty_of_a_named_quantity_reach_a_composite_part() -> None:
    manager = _stating(
        {"objective": "objective", "rank": "score"}, {"objective": True, "rank": False}
    )
    acquisition = _sl_acquisition.Composite(
        {"rank": ExpectedImprovement()}, product_combine
    )
    assert sorted(code for _, code in _codes(manager, acquisition)) == [
        "prediction_kind_mismatch",
        "surrogate_uncertainty_mismatch",
    ]


def test_a_manager_inside_a_composite_needs_the_quantity_objective() -> None:
    inside = _sl_surrogate_manager.Composite({"a": _stating({"rank": "score"})})
    acquisition = _sl_acquisition.Composite({"a": MeanPrediction()}, product_combine)
    assert _codes(inside, acquisition)[0] == MISSING


@pytest.mark.parametrize(
    ("training_set", "expected"),
    [(ArchiveObjective, []), (TopKBipartition, [MISMATCH])],
)
def test_the_kind_of_the_training_set_can_be_kept(
    training_set: Any, expected: list[Any]
) -> None:
    class Kept(Global):
        predicts = "training_set"
        provides_uncertainty = True

        def predict(self, candidates_x, archive, **options):
            return super().predict(candidates_x, archive, **options)

    found = _codes(Kept(SklearnGPR(), training_set()), ExpectedImprovement())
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
def test_a_quantity_that_states_no_kind_is_refused_before_it_is_scored(
    predicts: Any, inside: bool, checked_runtime: Any
) -> None:
    scored: list[Any] = []

    class Watching(MeanPrediction):
        accepts = ("objective", "score", "constraint")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            scored.append(prediction)
            return super().score(prediction, reference, rng)

    manager = _stating(predicts)
    if inside:
        manager = _sl_surrogate_manager.Composite({"objective": manager})
    root, evaluated = _optimizer(manager, Watching())
    with (
        checked_runtime(root, seed=0) as runtime,
        pytest.raises(
            ConfigurationError, match="quantity 'objective' does not"
        ) as error,
    ):
        runtime.run()
    assert "its quantity 'objective'" in str(error.value)
    assert "PredictedQuantity(value, kind=...)" in str(error.value)
    assert (len(evaluated), scored) == (8, [])


def test_a_generation_without_evaluations_refuses_a_quantity_without_a_kind(
    checked_runtime: Any,
) -> None:
    strategy = GenerationBased(
        1, surrogate_manager=_stating("unknown"), acquisition=MeanPrediction()
    )
    root, _ = _optimizer(None, None, strategy=strategy)
    with (
        checked_runtime(root, seed=0) as runtime,
        pytest.raises(ConfigurationError, match="does not state what it holds"),
    ):
        runtime.run()


def test_a_quantity_that_states_its_kind_is_checked_when_it_is_scored(
    checked_runtime: Any,
) -> None:
    manager = _stating("unknown", "unknown", objective="score")
    assert _run(manager, _Labels(), checked_runtime) > 8
    with pytest.raises(ConfigurationError, match="predicts labels or ranks") as refusal:
        _run(manager, ExpectedImprovement(reference=0.0), checked_runtime)
    assert refusal.value.code == "prediction_kind_mismatch"


@pytest.mark.parametrize("predicts", ["score", {"objective": "score"}])
def test_the_declaration_counts_for_what_is_returned(
    predicts: Any, checked_runtime: Any
) -> None:
    """Labels are larger is better, so the last candidate is preferred."""
    seen: list[np.ndarray] = []

    class Watching(MeanPrediction):
        accepts = ("objective", "score")
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            scores = super().score(prediction, reference, rng)
            seen.append(scores)
            return scores

    _run(_stating(predicts, objective="objective"), Watching(), checked_runtime)
    assert seen
    assert all((np.diff(scores) > 0).all() for scores in seen)


def test_one_declared_kind_leaves_the_kind_another_quantity_states(
    checked_runtime: Any,
) -> None:
    kinds: list[dict[str, str | None]] = []

    class Watching(_Labels):
        accepts = ("score",)
        requires_uncertainty = False

        def score(self, prediction, reference=None, rng=None):
            kinds.append({n: c.kind for n, c in prediction.quantities.items()})
            return super().score(prediction, reference, rng)

    manager = _stating("score", objective=None, g="constraint", rank=None)
    _run(manager, Watching(), checked_runtime)
    assert kinds[0] == {"objective": "score", "g": "constraint", "rank": "score"}


@pytest.mark.parametrize("predicts", ["score", {"rank": "score"}])
def test_predictions_without_objectives_are_not_fed_back(predicts: Any) -> None:
    root, _ = _optimizer(_stating(predicts), _Labels(), feedback=Predicted())
    with pytest.raises(ConfigurationError, match="Predicted feeds"):
        root.create_runtime(seed=0)


def test_a_predict_assigned_later_needs_both_attributes() -> None:
    own: Any = type("Own", (Global,), {})
    manager = own(SklearnGPR())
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
        (Global(SklearnGPR()), ["objective_count_mismatch"]),
    ):
        root, _ = _optimizer(manager, weighted)
        found = [d.code for d in root.diagnose() if d.severity is Severity.ERROR]
        assert found == expected


def test_a_quantity_refuses_an_unknown_kind() -> None:
    with pytest.raises(ValidationError, match="kind is 'labels'; use one of"):
        PredictedQuantity(np.zeros((1, 1)), kind="labels")


def test_a_declaration_of_objectives_does_not_overwrite_a_marked_quantity(
    checked_runtime: Any,
) -> None:
    for marked, stated in (
        ("score", "objective"),
        ("constraint", "objective"),
        ("score", {"objective": "objective"}),
    ):
        manager = _stating(stated, objective=marked)
        with pytest.raises(
            ConfigurationError, match="predicts = 'training_set' if predict"
        ) as refusal:
            _run(manager, MeanPrediction(), checked_runtime)
        assert refusal.value.code == "prediction_kind_mismatch"
        assert "new surrogate.PredictedQuantity" in str(refusal.value)


def test_training_set_is_the_first_suggested_declaration() -> None:
    def predict(self: Any, candidates_x: Any, archive: Any, **options: Any) -> Any:
        return SurrogatePrediction({})

    with pytest.raises(ConfigurationError) as refusal:
        type("Missing", (SurrogateManager,), {"predict": predict})
    message = str(refusal.value)
    assert message.index("predicts = 'training_set'") < message.index(
        "predicts = 'objective'"
    )
    assert "{'objective': 'objective'}" in message


class _Rank(PointwiseAcquisition):
    accepts = ("score",)
    requires_uncertainty = False

    def compute_reference(self, archive, rng=None):
        return None

    def score(self, prediction, reference=None, rng=None):
        return prediction.value[:, 0]


class _TwoPairs(PreSelection):
    def __init__(self, *args: Any, screen_manager: Any = None, screen: Any = None, **k):
        super().__init__(*args, **k)
        self.screen_manager = screen_manager
        self.screen = screen


def test_a_strategy_with_two_managers_and_acquisitions_is_checked_for_the_pair(
    checked_runtime: Any,
) -> None:
    main = _stating("objective", objective="objective")
    screen = _stating({"objective": "score"}, objective=None)
    strategy = _TwoPairs(
        6,
        2,
        surrogate_manager=main,
        acquisition=MeanPrediction(),
        screen_manager=screen,
        screen=_Rank(),
    )
    root, evaluated = _optimizer(None, None, strategy=strategy)
    _, diagnostics = preparation_diagnostics(root, optional_constraint_sphere_problem())
    assert [
        d.code for d in diagnostics if d.severity is Severity.ERROR and d.code in _CODES
    ] == []
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    assert len(evaluated) > 8


class _OwnStrategy(PreSelection):
    observed: ClassVar[list[dict[str, str | None]]] = []

    def propose(self, population, archive, *, limit, comparator=None):
        candidates = self.algorithm.ask(
            population, archive, n_offspring=6, comparator=comparator
        )
        options = dict(population=population, comparator=comparator)
        prediction = self.surrogate_manager.predict(
            candidates.genomes, archive, **options
        )
        type(self).observed.append(
            {
                name: getattr(quantity, "kind", None)
                for name, quantity in prediction.quantities.items()
            }
        )
        return super().propose(
            population,
            archive,
            limit=limit,
            comparator=comparator,
        )


def test_a_custom_strategy_gets_declared_kinds_at_the_predict_boundary(
    checked_runtime: Any,
) -> None:
    _OwnStrategy.observed = []
    strategy = _OwnStrategy(
        6,
        2,
        surrogate_manager=_stating("score", objective=None),
        acquisition=_Labels(),
    )
    root, evaluated = _optimizer(None, None, strategy=strategy)
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    assert len(evaluated) > 8
    assert _OwnStrategy.observed
    assert _OwnStrategy.observed[0] == {"objective": "score"}


def test_a_custom_strategy_refuses_an_unmarked_unknown_quantity(
    checked_runtime: Any,
) -> None:
    _OwnStrategy.observed = []
    strategy = _OwnStrategy(
        6,
        2,
        surrogate_manager=_stating("unknown", "unknown", objective=None),
        acquisition=_Labels(),
    )
    root, evaluated = _optimizer(None, None, strategy=strategy)
    with (
        checked_runtime(root, seed=0) as runtime,
        pytest.raises(
            ConfigurationError, match="does not state what it holds"
        ) as refusal,
    ):
        runtime.run()
    assert refusal.value.code == "missing_declaration"
    assert _OwnStrategy.observed == []
    assert len(evaluated) == 8


def _labels_on_quantity(quantity: str, uncertainty: Any = False) -> Any:
    class ReadQuantity(PointwiseAcquisition):
        accepts = ("score",)
        requires_uncertainty = uncertainty
        quantities = (quantity,)

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            name = self.quantities[0]
            selected = prediction.quantities.get(
                name, prediction.quantities.get(prediction._main)
            )
            return selected.value[:, 0]

    return ReadQuantity()


def test_a_quantity_that_cannot_be_verified_warns_and_refuses_a_missing_one(
    checked_runtime: Any,
) -> None:
    single = _stating("objective", objective="objective")
    assert _codes(single, _labels_on_quantity("rank")) == [WARN]
    root, evaluated = _optimizer(single, _labels_on_quantity("rank"))
    with (
        checked_runtime(root, seed=0) as runtime,
        pytest.raises(
            ConfigurationError, match="prediction quantity 'rank'"
        ) as refusal,
    ):
        runtime.run()
    assert refusal.value.code == "missing_acquisition_quantity"
    assert "the prediction has only ['objective']" in str(refusal.value)
    assert (
        "Write quantities = ('<name>',) in the acquisition function to read another one"
        in str(refusal.value)
    )
    assert len(evaluated) == 8

    declared = _stating(
        {"objective": "objective", "rank": "score"}, objective="objective"
    )
    assert _codes(declared, _labels_on_quantity("rank")) == []
    root, _ = _optimizer(declared, _labels_on_quantity("rank"))
    with (
        checked_runtime(root, seed=0) as runtime,
        pytest.raises(
            ConfigurationError, match="prediction quantity 'rank'"
        ) as refusal,
    ):
        runtime.run()
    assert refusal.value.code == "missing_acquisition_quantity"


def test_a_property_of_a_wrapper_names_unknown_in_the_message() -> None:
    class Cached(SurrogateManager):
        _child_roles: ClassVar[dict[str, str]] = {"inner": "surrogate_manager"}
        predicts: Any = property(lambda self: self.inner.predicts)
        provides_uncertainty = False

        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def fit(self, archive, **options: Any) -> None:
            self.inner.fit(archive, **options)

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            return self.inner.predict(candidates_x, archive, **options)

    found = [
        d
        for d in _diagnostics(Cached(Global(SklearnGPR())), MeanPrediction())
        if d.code == "unknown_declared_value"
    ]
    assert found
    assert "wraps another component states predicts = 'unknown'" in found[0].message


def test_a_wrapper_returning_predictions_unchanged_states_unknown(
    checked_runtime: Any,
) -> None:
    class Cached(SurrogateManager):
        _child_roles: ClassVar[dict[str, str]] = {"inner": "surrogate_manager"}
        predicts = "unknown"
        provides_uncertainty = "unknown"

        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def fit(self, archive, **options: Any) -> None:
            self.inner.fit(archive, **options)

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            return self.inner.predict(candidates_x, archive, **options)

    inner = _stating("score", objective=None)
    assert _run(Cached(inner), _Labels(), checked_runtime) > 8


def test_a_missing_quantity_of_an_uncertainty_mapping_is_not_inferred(
    checked_runtime: Any,
) -> None:
    manager = _stating({"a": "score", "b": "score"}, {"a": True}, a=None, b=None)
    manager.surrogate = SklearnGPR()
    acquisition = _labels_on_quantity("b", uncertainty=True)
    assert _codes(manager, acquisition) == [
        (Severity.WARNING, "cannot_verify_surrogate_uncertainty")
    ]


def test_a_pairwise_subclass_declaration_warns_and_refuses_a_missing_quantity(
    checked_runtime: Any,
) -> None:
    class Pairs(Pairwise):
        predicts = "score"
        provides_uncertainty = False

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            return super().predict(candidates_x, archive, **options)

    manager = Pairs(RecordingComparison())
    assert _codes(manager, MeanPrediction()) == [WARN]
    root, evaluated = _optimizer(manager, MeanPrediction())
    with (
        checked_runtime(root, seed=0) as runtime,
        pytest.raises(
            ConfigurationError, match="prediction quantity 'objective'"
        ) as refusal,
    ):
        runtime.run()
    assert refusal.value.code == "missing_acquisition_quantity"
    assert len(evaluated) == 8


def test_a_returned_quantity_missing_from_the_mapping_is_refused_after_predict(
    checked_runtime: Any,
) -> None:
    manager = _stating({"objective": "objective"}, objective=None, rank=None)
    root, evaluated = _optimizer(manager, MeanPrediction())
    with (
        checked_runtime(root, seed=0) as runtime,
        pytest.raises(ConfigurationError, match="'rank'") as refusal,
    ):
        runtime.run()
    message = str(refusal.value)
    assert refusal.value.code == "prediction_kind_mismatch"
    assert (
        "Add 'rank' with what it holds: 'objective', 'score', 'constraint'" in message
    )
    assert "predicts = {'objective': 'objective', 'rank'" not in message
    assert len(evaluated) == 8


def test_a_composite_subclass_with_its_own_evaluate_checks_whole_quantities(
    checked_runtime: Any,
) -> None:
    class Whole(_sl_acquisition.Composite):
        accepts = ("objective",)
        requires_uncertainty = False

        def evaluate(  # ty: ignore[incompatible-method-override]
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
        ):
            return AcquisitionResult(scores=prediction.value[:, 0].copy())

    class Logged(_sl_acquisition.Composite):
        accepts = ("objective",)
        requires_uncertainty = False

        def evaluate(  # ty: ignore[incompatible-method-override]
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
        ):
            return super().evaluate(candidates_x, prediction, archive, rng)

    whole_manager = _stating("unknown", "unknown", objective="score")
    root, evaluated = _optimizer(
        whole_manager,
        Whole({"objective": MeanPrediction()}, product_combine),
    )
    with (
        checked_runtime(root, seed=0) as runtime,
        pytest.raises(
            ConfigurationError, match="Whole reads only objective values"
        ) as refusal,
    ):
        runtime.run()
    assert refusal.value.code == "prediction_kind_mismatch"
    assert len(evaluated) == 8

    labels = _stating("score", False, objective="score")
    constraint = _stating("constraint", False, objective="constraint")
    manager = _sl_surrogate_manager.Composite({"objective": labels, "g": constraint})
    acquisition = Logged(
        {"objective": MeanPrediction(), "g": MeanPrediction()}, product_combine
    )
    root, evaluated = _optimizer(manager, acquisition)
    with pytest.raises(
        ConfigurationError, match="Logged reads only objective values"
    ) as refusal:
        root.create_runtime(seed=0)
    assert refusal.value.code == "prediction_kind_mismatch"
    assert evaluated == []


def test_a_declaration_refuses_a_different_marked_kind(
    checked_runtime: Any,
) -> None:
    class ConstraintReader(PointwiseAcquisition):
        accepts = ("constraint",)
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            return prediction.value[:, 0]

    for declares, marked, acquisition, held in (
        ("score", "constraint", MeanPrediction(), "constraint values"),
        ("constraint", "score", ConstraintReader(), "labels or ranks"),
    ):
        manager = _stating(declares, True, objective=marked)
        root, evaluated = _optimizer(manager, acquisition)
        with (
            checked_runtime(root, seed=0) as runtime,
            pytest.raises(ConfigurationError, match=held) as refusal,
        ):
            runtime.run()
        assert refusal.value.code == "prediction_kind_mismatch"
        assert len(evaluated) == 8


def test_a_strategy_ignores_a_spare_manager_in_its_diagnostics(
    checked_runtime: Any,
) -> None:
    class TwoManagers(GenerationBased):
        def __init__(
            self,
            *args: Any,
            screen_manager: Any = None,
            screen: Any = None,
            **options: Any,
        ):
            super().__init__(*args, **options)
            self.screen_manager = screen_manager
            self.screen = screen

    strategy = TwoManagers(
        1,
        surrogate_manager=_stating("objective", objective="objective"),
        acquisition=MeanPrediction(),
        screen_manager=_stating("score", False, objective="score"),
        screen=MeanPrediction(),
    )
    root, evaluated = _optimizer(None, None, strategy=strategy)
    _, diagnostics = preparation_diagnostics(root, optional_constraint_sphere_problem())
    assert [
        d.code for d in diagnostics if d.severity is Severity.ERROR and d.code in _CODES
    ] == []
    with checked_runtime(root, seed=0) as runtime:
        runtime.run()
    assert len(evaluated) > 8


def test_a_wrapper_declaring_training_set_is_told_to_state_unknown() -> None:
    class Cached(SurrogateManager):
        _child_roles: ClassVar[dict[str, str]] = {"inner": "surrogate_manager"}
        predicts = "training_set"
        provides_uncertainty = False

        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def fit(self, archive, **options: Any) -> None:
            self.inner.fit(archive, **options)

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            return self.inner.predict(candidates_x, archive, **options)

    root, _ = _optimizer(Cached(Global(SklearnGPR())), MeanPrediction())
    with pytest.raises(ConfigurationError) as refusal:
        root.create_runtime(seed=0)
    assert "State 'unknown' if it returns the predictions of another manager" in str(
        refusal.value
    )


def test_the_innermost_manager_stops_at_a_missing_quantity() -> None:
    from importlib import import_module

    innermost_manager = import_module(
        "saealib.execution.preparation._flow"
    )._innermost_manager
    inner = _sl_surrogate_manager.Composite({"g": _stating("constraint")})
    outer = _sl_surrogate_manager.Composite({"objective": inner})
    assert innermost_manager(outer, "missing") is outer
    assert innermost_manager(outer, "objective") is inner


def test_an_unknown_non_objective_quantity_needs_a_mark(checked_runtime: Any) -> None:
    class Marks(SurrogateManager):
        predicts = "unknown"
        provides_uncertainty = False

        def fit(self, archive, **options: Any) -> None:
            return None

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            values = np.arange(float(len(candidates_x)))[:, None]
            return SurrogatePrediction({"rank": PredictedQuantity(values)})

    root, evaluated = _optimizer(Marks(), MeanPrediction())
    with (
        checked_runtime(root, seed=0) as runtime,
        pytest.raises(
            ConfigurationError, match="quantity 'rank' does not state"
        ) as refusal,
    ):
        runtime.run()
    assert refusal.value.code == "missing_declaration"
    assert len(evaluated) == 8


def test_a_custom_manager_reads_its_training_set_kind_and_records_it(
    checked_runtime: Any,
) -> None:
    class OwnSet(SurrogateManager):
        predicts = "training_set"
        provides_uncertainty = False

        def __init__(self, training_set: Any) -> None:
            self.training_set = training_set

        def fit(self, archive, **options: Any) -> None:
            return None

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            values = np.arange(float(len(candidates_x)))[:, None]
            return SurrogatePrediction({"objective": PredictedQuantity(values)})

    manager = OwnSet(ArchiveObjective())
    assert _run(manager, MeanPrediction(), checked_runtime) > 8


def test_an_archive_only_acquisition_runs_with_pairwise_predictions(
    checked_runtime: Any,
) -> None:
    manager = Pairwise(RecordingComparison())
    assert _run(manager, Novelty(), checked_runtime) > 8
