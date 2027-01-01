"""What an acquisition function states about the predictions it reads."""

from __future__ import annotations

from functools import cached_property
from typing import Any

import numpy as np
import pytest
from _support.component_fakes import RecordingComparison
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import (
    diagnostics_root,
    individual_strategy,
    rbf_surrogate_manager,
)
from _support.surrogate_fixtures import acquisition_call_arguments

import saealib.acquisition as _sl_acquisition
import saealib.surrogate.manager as _sl_surrogate_manager
from saealib import (
    AcquisitionResult,
    product_combine,
)
from saealib.acquisition import (
    AcquisitionFunction,
    ExpectedImprovement,
    MeanPrediction,
    Novelty,
    PointwiseAcquisition,
    ProbabilityOfFeasibility,
    WinRate,
)
from saealib.diagnostics import Severity
from saealib.exceptions import ConfigurationError
from saealib.execution.preparation import preparation_diagnostics
from saealib.surrogate import SklearnGPR
from saealib.surrogate.manager import (
    Global,
    Pairwise,
    SurrogateManager,
)
from saealib.surrogate.prediction import PredictedQuantity, SurrogatePrediction
from saealib.surrogate.training_set import (
    ArchiveObjective,
    ConstraintObjective,
    TopKBipartition,
)

_CODES = {
    "cannot_verify_acquisition_quantity",
    "cannot_verify_component_requirement",
    "cannot_verify_surrogate_uncertainty",
    "missing_acquisition_quantity",
    "missing_declaration",
    "prediction_kind_mismatch",
    "surrogate_uncertainty_mismatch",
    "unknown_declared_value",
}
_SETS = {
    "objective": ArchiveObjective,
    "score": TopKBipartition,
    "constraint": ConstraintObjective,
}


def _manager(kind: str) -> Global:
    return Global(SklearnGPR(), _SETS[kind]())


def _pairwise() -> Pairwise:
    return Pairwise(RecordingComparison())


def _score(self: Any, prediction: Any, reference: Any, rng: Any = None) -> Any:
    return prediction.value[:, 0]


def _no_reference(self: Any, archive: Any, rng: Any = None) -> None:
    return None


def _own(base: type = PointwiseAcquisition, **attributes: Any) -> Any:
    methods = {"score": _score, "compute_reference": _no_reference}
    return type("Own", (base,), {**methods, **attributes})


def _found(manager: Any, acquisition: Any) -> list[tuple[Severity, str, str]]:
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(
        individual_strategy(problem, manager=manager, acquisition=acquisition)
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return [
        (item.severity, item.code, item.message)
        for item in diagnostics
        if item.code in _CODES
    ]


def _codes(manager: Any, acquisition: Any) -> list[tuple[Severity, str]]:
    return [found[:2] for found in _found(manager, acquisition)]


MISMATCH = (Severity.ERROR, "prediction_kind_mismatch")
MISSING = (Severity.ERROR, "missing_acquisition_quantity")


@pytest.mark.parametrize("base", [PointwiseAcquisition, MeanPrediction])
@pytest.mark.parametrize(
    ("stated", "line"),
    [
        (
            {"requires_uncertainty": False},
            "    accepts = ('objective',)  # objective values",
        ),
        (
            {"accepts": ()},
            "    requires_uncertainty = False  # works without",
        ),
    ],
)
def test_a_class_that_scores_states_both_attributes(
    base: type, stated: dict[str, Any], line: str
) -> None:
    with pytest.raises(ConfigurationError, match="Own defines score") as refusal:
        _own(base, **stated)
    assert refusal.value.code == "missing_declaration"
    assert line in str(refusal.value)
    _own(base, **{"accepts": (), "requires_uncertainty": False, **stated})


def test_a_class_with_its_own_evaluate_states_both_attributes() -> None:
    with pytest.raises(
        ConfigurationError, match=r"Own defines evaluate\(\)"
    ) as refusal:
        type("Own", (AcquisitionFunction,), {"evaluate": WinRate.evaluate})
    message = str(refusal.value)
    assert "accepts = " in message
    assert "requires_uncertainty = " in message


def test_a_class_that_changes_only_the_reference_inherits_the_attributes() -> None:
    changed: Any = type(
        "Own", (ExpectedImprovement,), {"compute_reference": _no_reference}
    )
    assert changed().accepts == ("objective",)
    assert changed().requires_uncertainty is True


def test_a_score_and_a_declaration_of_two_classes_do_not_go_together() -> None:
    class Stating(MeanPrediction):
        accepts = ("constraint",)
        requires_uncertainty = False

    scoring = _own(MeanPrediction, accepts=("score",), requires_uncertainty=False)
    with pytest.raises(ConfigurationError, match="accepts from Stating"):
        type("Mixed", (Stating, scoring), {})


@pytest.mark.parametrize("held", ["objective", "score", "constraint"])
@pytest.mark.parametrize("reads", [(), ("objective",), ("score",), ("constraint",)])
def test_only_declared_kinds_reach_an_acquisition(
    held: str, reads: tuple[str, ...]
) -> None:
    acquisition = _own(accepts=reads, requires_uncertainty=False)()
    expected = [] if not reads or held in reads else [MISMATCH]
    assert _codes(_manager(held), acquisition) == expected


@pytest.mark.parametrize(
    ("kind", "bundled"),
    [
        ("score", "surrogate.training_set.TopKBipartition"),
        ("constraint", "surrogate.training_set.ConstraintObjective"),
    ],
)
def test_the_advice_names_a_training_set_of_the_kind_that_is_read(
    kind: str, bundled: str
) -> None:
    acquisition = _own(accepts=(kind,), requires_uncertainty=False)()
    ((_, _, message),) = _found(_manager("objective"), acquisition)
    assert "predicts objective values." in message
    assert f"train the surrogate on {bundled}" in message


def test_a_manager_that_does_not_tell_is_not_refused() -> None:
    class Quiet(SurrogateManager):
        pass

    acquisition = _own(accepts=("score",), requires_uncertainty=False)()
    assert _codes(Quiet(), acquisition) == []


def test_a_kind_is_not_refused_for_a_prediction_that_does_not_say_it() -> None:
    acquisition = _own(accepts=("score",), requires_uncertainty=False)()
    prediction = SurrogatePrediction.objective(np.array([[2.0], [1.0]]))
    archive: Any = None
    result = acquisition.evaluate(
        np.zeros((2, 1)), prediction, archive, prepared=None, **_arguments()
    )
    np.testing.assert_array_equal(result.scores, [2.0, 1.0])


def _arguments() -> dict[str, Any]:
    return {"rng": np.random.default_rng(0), **acquisition_call_arguments()}


@pytest.mark.parametrize(
    ("reads", "advice"),
    [
        (("objective", "score"), "and acquisition.WinRate."),
        (("score",), "Declare quantities = ('win_rate',)"),
    ],
)
def test_pairwise_predictions_have_no_objective_quantity(
    reads: tuple[str, ...], advice: str
) -> None:
    acquisition = _own(accepts=reads, requires_uncertainty=False)()
    ((severity, code, message),) = _found(_pairwise(), acquisition)
    assert (severity, code) == MISMATCH
    assert advice in message


def test_an_acquisition_names_the_quantity_it_reads() -> None:
    class Rate(AcquisitionFunction):
        accepts = ("score",)
        requires_uncertainty = False
        quantities = ("win_rate",)

        def evaluate(  # ty: ignore[incompatible-method-override]
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
        ):
            return AcquisitionResult(
                scores=prediction.quantities["win_rate"].value[:, 0]
            )

    for acquisition in (Rate(), WinRate()):
        assert _codes(_pairwise(), acquisition) == []
        assert _codes(_manager("objective"), acquisition) == [
            (Severity.WARNING, "cannot_verify_acquisition_quantity")
        ]
        named = _sl_surrogate_manager.Composite({"win_rate": _manager("score")})
        assert _codes(named, acquisition) == []
        labels = _sl_surrogate_manager.Composite({"objective": _manager("score")})
        assert _codes(labels, acquisition) == [MISSING]
        constraint = _sl_surrogate_manager.Composite(
            {"win_rate": _manager("constraint")}
        )
        assert _codes(constraint, acquisition) == [MISMATCH]


def test_a_part_of_a_composite_reads_the_quantity_objective_only() -> None:
    composite = _sl_acquisition.Composite({"win_rate": WinRate()}, product_combine)
    assert _codes(_pairwise(), composite) == [MISSING]


def test_an_acquisition_that_reads_nothing_fits_pairwise_predictions() -> None:
    assert _codes(_pairwise(), Novelty()) == []


def test_a_kind_that_is_not_read_is_refused_when_it_is_scored() -> None:
    quantity = PredictedQuantity(np.zeros((2, 1)))
    quantity.kind = "constraint"
    prediction = SurrogatePrediction(quantities={"objective": quantity})
    acquisition = _own(accepts=("score",), requires_uncertainty=False)()
    archive: Any = None
    with pytest.raises(ConfigurationError, match="Own reads only labels") as refusal:
        acquisition.evaluate(
            np.zeros((2, 1)), prediction, archive, prepared=None, **_arguments()
        )
    assert refusal.value.code == "prediction_kind_mismatch"


def test_a_composite_reads_what_its_parts_read() -> None:
    composite = _sl_acquisition.Composite(
        {"objective": MeanPrediction(), "c": ProbabilityOfFeasibility()},
        product_combine,
    )
    assert composite.accepts == {
        "objective": ("objective", "score"),
        "c": ("objective", "constraint"),
    }
    assert composite.quantities == ("objective", "c")
    assert composite.requires_uncertainty is True
    single = _sl_acquisition.Composite({"objective": MeanPrediction()}, product_combine)
    assert single.accepts == {"objective": ("objective", "score")}
    assert single.quantities == ("objective",)
    assert single.requires_uncertainty is False


def test_a_composite_with_its_own_evaluate_is_checked_as_a_whole() -> None:
    class Whole(_sl_acquisition.Composite):
        accepts = ("objective",)
        requires_uncertainty = True

        def evaluate(  # ty: ignore[incompatible-method-override]
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
        ):
            return AcquisitionResult(scores=prediction.value[:, 0])

    whole = Whole({"objective": MeanPrediction()}, product_combine)
    assert _codes(_manager("score"), whole) == [MISMATCH]
    assert _codes(rbf_surrogate_manager(), whole) == [
        (Severity.ERROR, "surrogate_uncertainty_mismatch")
    ]


@pytest.mark.parametrize("where", ["objective", ("objectives",), "property"])
def test_an_unusable_value_the_class_definition_cannot_see_is_refused(
    where: Any,
) -> None:
    if where != "property":
        acquisition = _own(accepts=(), requires_uncertainty=False)()
        acquisition.accepts = where
    else:

        def broken(self: Any) -> Any:
            raise RuntimeError("no value")

        acquisition = _own(accepts=property(broken), requires_uncertainty=False)()
    assert _codes(_manager("objective"), acquisition) == [
        (Severity.ERROR, "unknown_declared_value")
    ]


def test_a_composite_subclass_with_its_own_evaluate_uses_its_parts(
    checked_runtime: Any,
) -> None:
    class Logged(_sl_acquisition.Composite):
        accepts = ("objective", "constraint")
        requires_uncertainty = True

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

    class OnlyG(_sl_acquisition.Composite):
        accepts = ("constraint",)
        requires_uncertainty = True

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

    from saealib import (
        Optimizer,
        Termination,
        max_gen,
    )
    from saealib.algorithm import GA
    from saealib.crossover import BLXAlpha
    from saealib.initializer import LHS
    from saealib.mutation import Uniform
    from saealib.parent_selection import Sequential
    from saealib.strategy import PreSelection
    from saealib.survivor_selection import Truncation

    manager = _sl_surrogate_manager.Composite(
        {"objective": rbf_surrogate_manager(), "g": _manager("constraint")}
    )
    problem = optional_constraint_sphere_problem(constrained=True)
    for acquisition in (
        Logged(
            {"objective": MeanPrediction(), "g": ProbabilityOfFeasibility()},
            product_combine,
        ),
        OnlyG({"g": ProbabilityOfFeasibility()}, product_combine),
    ):
        found = _found(manager, acquisition)
        assert [item for item in found if item[0] is Severity.ERROR] == []
        root = Optimizer(
            problem,
            algorithm=GA(
                BLXAlpha(1.0, 0.5),
                Uniform(prob_var=0.3),
                Sequential(),
                Truncation(),
            ),
            strategy=PreSelection(
                6, 2, surrogate_manager=manager, acquisition=acquisition
            ),
            initializer=LHS(n_init_archive=8, n_init_population=8),
            termination=Termination(max_gen(2)),
        )
        with checked_runtime(root, seed=0) as runtime:
            runtime.run()


def test_an_attribute_that_is_not_a_quantity_name_is_the_objective_quantity() -> None:
    class Named(PointwiseAcquisition):
        accepts = ("objective",)
        requires_uncertainty = False
        quantities = ("objective",)

        def __init__(self, quantity: Any):
            self.quantities = (
                (quantity,) if quantity in ("objective", "win_rate") else ("objective",)
            )

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            return prediction.value[:, 0]

    assert _codes(_manager("score"), Named(0)) == [MISMATCH]
    assert _codes(_manager("objective"), Named(0)) == []
    named = _sl_surrogate_manager.Composite({"objective": _manager("objective")})
    assert _codes(named, Named(0)) == []


def test_advice_names_the_quantity_to_read_when_the_kind_differs() -> None:
    class ConstraintReader(PointwiseAcquisition):
        accepts = ("constraint",)
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            return prediction.value[:, 0]

    manager = _sl_surrogate_manager.Composite(
        {"objective": _manager("objective"), "g": _manager("constraint")}
    )
    found = _found(manager, ConstraintReader())
    assert len(found) == 1
    message = found[0][2]
    assert (
        "If ConstraintReader reads another prediction quantity, write "
        "quantities = ('<name>',) in it." in message
    )


def test_a_bundled_acquisition_gets_no_quantity_advice() -> None:
    found = _found(_manager("constraint"), MeanPrediction())
    assert found
    message = found[0][2]
    assert "write quantities = ('<name>',)" not in message
    assert "reads another prediction quantity" not in message


def test_a_composite_missing_declaration_names_the_parent_property() -> None:
    with pytest.raises(ConfigurationError) as refusal:
        type(
            "Mine",
            (_sl_acquisition.Composite,),
            {"evaluate": _sl_acquisition.Composite.evaluate},
        )
    message = str(refusal.value)
    assert "acquisition.Composite.accepts" in message
    assert (
        "requires_uncertainty = acquisition.Composite.requires_uncertainty" in message
    )


def test_an_acquisition_that_reads_nothing_has_no_quantity_warning() -> None:
    class Pairs(Pairwise):
        predicts = "score"
        provides_uncertainty = False

        def predict(self, candidates_x: Any, archive: Any, **options: Any) -> Any:
            return super().predict(candidates_x, archive, **options)

    assert _codes(Pairs(RecordingComparison()), Novelty()) == []


def test_a_missing_declaration_shows_the_parent_value_to_copy() -> None:
    with pytest.raises(ConfigurationError) as refusal:
        type(
            "LoggedEI",
            (ExpectedImprovement,),
            {"evaluate": ExpectedImprovement.evaluate},
        )
    message = str(refusal.value)
    assert "copy the parent's line: accepts = ('objective',)" in message
    assert "requires_uncertainty = True" in message


def test_a_computed_parent_value_is_not_shown_as_a_parent_line() -> None:
    class Base(PointwiseAcquisition):
        requires_uncertainty = False

        @cached_property
        def accepts(self) -> tuple[str, ...]:  # ty: ignore[incompatible-mutable-override]
            return ("objective",)

        def compute_reference(self, archive: Any, rng: Any = None) -> Any:
            return None

        def score(self, prediction: Any, reference: Any = None, rng: Any = None) -> Any:
            return prediction.value[:, 0]

    with pytest.raises(ConfigurationError, match="Child defines score") as refusal:

        class Child(Base):
            def score(
                self, prediction: Any, reference: Any = None, rng: Any = None
            ) -> Any:
                return super().score(prediction, reference, rng)

    message = str(refusal.value)
    assert "copy the parent's line: accepts" not in message
    assert "copy the parent's line: requires_uncertainty = False" in message
