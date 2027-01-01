"""Preparation checks and target shortcuts for single surrogate managers."""

from __future__ import annotations

from typing import Any, ClassVar, cast

import numpy as np
import pytest
from _support.problems import (
    multi_objective_sphere_problem,
    optional_constraint_sphere_problem,
)
from _support.strategy_builders import (
    baseline_ga,
    diagnostics_root,
    individual_strategy,
)

from saealib import (
    IndividualBasedStrategy,
    LHSInitializer,
    Optimizer,
    ValidationError,
    max_fe,
    product_combine,
)
from saealib.acquisition import (
    CompositeAcquisition,
    MeanPrediction,
    PointwiseAcquisition,
)
from saealib.diagnostics import Severity
from saealib.execution.preparation import preparation_diagnostics
from saealib.surrogate import (
    PerObjectiveSurrogate,
    RBFSurrogate,
    RegressionSurrogate,
    SklearnGPRSurrogate,
    SurrogatePrediction,
)
from saealib.surrogate.fit_scope import (
    PerCandidate,
    Shared,
)
from saealib.surrogate.manager import (
    CompositeSurrogateManager,
    GlobalSurrogateManager,
    LocalSurrogateManager,
    SingleSurrogateManager,
    SurrogateManager,
)
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.rows import (
    AllRows,
    NearestRows,
    PopulationRows,
)
from saealib.surrogate.training_set import (
    ArchiveObjectiveSet,
    Data,
)


class PlainModel(RegressionSurrogate):
    def __init__(self, check: Any = None) -> None:
        self.check = check

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(value=np.zeros((rows, 1)))

    def check_fit(self, data: Any) -> Any:
        if callable(self.check):
            return self.check(data)
        return self.check


def _codes(manager: Any, problem: Any, acquisition: Any = None) -> list[Any]:
    root = diagnostics_root(
        individual_strategy(
            problem,
            manager=manager,
            acquisition=acquisition or MeanPrediction(),
        )
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR
        and item.code
        in {
            "check_fit_error",
            "check_fit_refused",
            "empty_targets",
            "invalid_check_fit_answer",
            "missing_acquisition_channel",
            "rows_need_candidates",
            "surrogate_uncertainty_mismatch",
            "unsupported_surrogate_targets",
        }
    ]


def _unknown_message(manager: Any, problem: Any, acquisition: Any = None) -> list[str]:
    root = diagnostics_root(
        individual_strategy(
            problem,
            manager=manager,
            acquisition=acquisition or MeanPrediction(),
        )
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return [
        item.message
        for item in diagnostics
        if item.code == "surrogate_uncertainty_mismatch"
    ]


def _acquisition(names: tuple[str, ...], requirement: Any) -> PointwiseAcquisition:
    class Reader(PointwiseAcquisition):
        channels = names
        accepts = cast(
            Any,
            {
                name: (
                    ("constraint",) if name == "constraint" else ("objective", "score")
                )
                for name in names
            },
        )
        requires_uncertainty = requirement

        def compute_reference(self, archive: Any, rng: Any = None) -> Any:
            return None

        def score(
            self, prediction: Any, reference: Any = None, rng: Any = None
        ) -> np.ndarray:
            return prediction.value[:, 0]

    return Reader()


def test_global_and_local_targets_set_rows_and_scope() -> None:
    model = RBFSurrogate(GaussianKernel())
    global_manager = GlobalSurrogateManager(model, targets=["f", "g"])
    assert global_manager.targets == ["f", "g"]
    assert isinstance(global_manager.rows, AllRows)
    assert isinstance(global_manager.fit_scope, Shared)
    assert global_manager.predicts == {
        "objective": "objective",
        "constraint": "constraint",
    }

    local_manager = LocalSurrogateManager(RBFSurrogate(GaussianKernel()), targets=["f"])
    assert isinstance(local_manager.rows, NearestRows)
    assert local_manager.rows.k == 50
    assert isinstance(local_manager.fit_scope, PerCandidate)
    assert local_manager.predicts == {"objective": "objective"}
    nearby = LocalSurrogateManager(
        RBFSurrogate(GaussianKernel()), targets=["f"], n_neighbors=7
    )
    assert nearby.rows.k == 7


def test_targets_and_training_set_together_are_refused() -> None:
    for factory in (GlobalSurrogateManager, LocalSurrogateManager):
        with pytest.raises(ValidationError, match="targets and training_set"):
            factory(
                RBFSurrogate(GaussianKernel()),
                training_set=ArchiveObjectiveSet(),
                targets=["f"],
            )


@pytest.mark.parametrize("kind", ["global", "local"])
def test_targeted_managers_run_through_a_strategy(
    checked_runtime: Any, kind: str
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    if kind == "global":
        manager = GlobalSurrogateManager(
            RBFSurrogate(GaussianKernel()), targets=["f", "g"]
        )
    else:
        manager = LocalSurrogateManager(
            RBFSurrogate(GaussianKernel()), targets=["f", "g"], n_neighbors=3
        )
    optimizer = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(
            0.1, algorithm=baseline_ga(problem), surrogate_manager=manager
        ),
        initializer=LHSInitializer(8, 8),
        termination=max_fe(20),
    )
    with checked_runtime(optimizer, seed=2) as runtime:
        result = runtime.run()
    assert len(result.archive) > 8
    assert np.isfinite(result.archive.get_array("f")).all()


def test_check_fit_answers_are_checked_before_learning() -> None:
    problem = optional_constraint_sphere_problem()
    reason = PlainModel(lambda data: "needs more rows")
    found = _codes(GlobalSurrogateManager(reason, targets=["f"]), problem)
    assert [(d.code, d.message) for d in found] == [
        (
            "check_fit_refused",
            "PlainModel cannot fit f[0]: needs more rows",
        )
    ]

    invalid = PlainModel(False)
    found = _codes(GlobalSurrogateManager(invalid, targets=["f"]), problem)
    assert len(found) == 1
    assert found[0].code == "invalid_check_fit_answer"
    assert "expected True, a non-empty reason string, or None" in found[0].message

    empty = PlainModel("")
    found = _codes(GlobalSurrogateManager(empty, targets=["f"]), problem)
    assert [d.code for d in found] == ["invalid_check_fit_answer"]

    def raised(data: Any) -> Any:
        del data
        raise RuntimeError("cannot inspect")

    found = _codes(GlobalSurrogateManager(PlainModel(raised), targets=["f"]), problem)
    assert len(found) == 1
    assert found[0].code == "check_fit_error"
    assert "RuntimeError: cannot inspect" in found[0].message

    unknown = PlainModel(None)
    assert _codes(GlobalSurrogateManager(unknown, targets=["f"]), problem) == []
    assert (
        _codes(GlobalSurrogateManager(PlainModel(True), targets=["f"]), problem) == []
    )


def test_bundled_check_fit_refuses_a_child_count_mismatch() -> None:
    problem = multi_objective_sphere_problem(2)
    manager = PerObjectiveSurrogate([RBFSurrogate(GaussianKernel())])
    found = _codes(GlobalSurrogateManager(manager, targets=["f"]), problem)
    assert len(found) == 1
    assert found[0].code == "check_fit_refused"
    assert "expects 1 target columns, got 2" in found[0].message


def test_targets_that_expand_to_no_columns_are_refused() -> None:
    problem = optional_constraint_sphere_problem()
    found = _codes(
        GlobalSurrogateManager(RBFSurrogate(GaussianKernel()), targets=["g"]),
        problem,
        _acquisition(("constraint",), False),
    )
    assert len(found) == 1
    assert found[0].code == "empty_targets"
    assert "select no columns" in found[0].message


def test_targeted_manager_inside_composite_is_refused() -> None:
    problem = optional_constraint_sphere_problem()
    targeted = CompositeSurrogateManager(
        {
            "objective": SingleSurrogateManager(
                RBFSurrogate(GaussianKernel()), targets=["f"]
            )
        }
    )
    found = _codes(targeted, problem)
    assert len(found) == 1
    assert found[0].code == "unsupported_surrogate_targets"
    assert "not supported" in found[0].message
    assert "CompositeSurrogateManager" in found[0].message

    training_set_manager = CompositeSurrogateManager(
        {"objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))}
    )
    assert _codes(training_set_manager, problem) == []


def test_reads_targets_refuses_a_missing_prediction_channel() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    acquisition = _acquisition(("objective", "constraint"), False)
    missing = _codes(
        SingleSurrogateManager(RBFSurrogate(GaussianKernel()), targets=["f"]),
        problem,
        acquisition,
    )
    assert [(d.code, "constraint" in d.message) for d in missing] == [
        ("missing_acquisition_channel", True)
    ]

    both = _codes(
        GlobalSurrogateManager(RBFSurrogate(GaussianKernel()), targets=["f", "g"]),
        problem,
        acquisition,
    )
    assert both == []


@pytest.mark.parametrize(
    ("targets", "required", "expected"),
    [
        (("objective", "constraint"), ("objective",), ["objective"]),
        (("objective", "constraint"), ("constraint",), ["constraint"]),
        (("objective", "constraint"), True, ["objective", "constraint"]),
        (("objective", "constraint"), False, []),
    ],
)
def test_uncertainty_name_lists_check_the_named_channel(
    targets: tuple[str, ...], required: Any, expected: list[str]
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    acquisition = _acquisition(targets, required)
    messages = _unknown_message(
        GlobalSurrogateManager(RBFSurrogate(GaussianKernel()), targets=["f", "g"]),
        problem,
        acquisition,
    )
    assert len(messages) == len(expected)
    for channel in expected:
        assert any(f"prediction channel {channel!r}" in item for item in messages)


def test_gpr_satisfies_named_uncertainty_requirement() -> None:
    pytest.importorskip("sklearn")
    problem = optional_constraint_sphere_problem(constrained=True)
    acquisition = _acquisition(("objective", "constraint"), ("objective",))
    manager = GlobalSurrogateManager(SklearnGPRSurrogate(), targets=["f", "g"])
    assert _unknown_message(manager, problem, acquisition) == []


def test_composite_acquisition_keeps_named_uncertainty() -> None:
    one = _acquisition(("objective",), ("objective",))
    two = _acquisition(("constraint",), ("constraint",))
    composite = CompositeAcquisition(
        {"objective": one, "constraint": two}, product_combine
    )
    assert composite.requires_uncertainty == ("objective", "constraint")


def test_check_fit_receives_names_from_the_target_declaration() -> None:
    seen: list[tuple[str, Any]] = []

    def record(data: Any) -> bool:
        seen.extend((target.name, target.levels) for target in data.targets)
        return True

    problem = multi_objective_sphere_problem(2)
    manager = GlobalSurrogateManager(PlainModel(record), targets=["f"])
    found = _codes(manager, problem)
    assert found == []
    assert seen == [("f[0]", None), ("f[1]", None)]

    seen.clear()
    constrained = optional_constraint_sphere_problem(constrained=True)
    manager = GlobalSurrogateManager(PlainModel(record), targets=["g"])
    acquisition = _acquisition(("constraint",), False)
    found = _codes(manager, constrained, acquisition)
    assert found == []
    assert seen == [("g[0]", None)]


def test_a_zero_column_channel_is_refused_when_an_acquisition_reads_it() -> None:
    problem = optional_constraint_sphere_problem()
    manager = GlobalSurrogateManager(RBFSurrogate(GaussianKernel()), targets=["f", "g"])
    found = _codes(manager, problem, _acquisition(("objective", "constraint"), False))
    assert [(d.code, "constraint" in d.message) for d in found] == [
        ("missing_acquisition_channel", True)
    ]
    assert _codes(manager, problem) == []


def test_a_custom_manager_with_a_targets_attribute_is_not_the_new_path() -> None:
    class Existing(SurrogateManager):
        predicts = "objective"
        provides_uncertainty = False
        targets: ClassVar[list[str]] = ["f"]

        def fit(self, archive: Any, **options: Any) -> None:
            return None

        def predict(self, candidates_x: Any, archive: Any, **options: Any):
            return SurrogatePrediction.objective(value=np.zeros((len(candidates_x), 1)))

    problem = optional_constraint_sphere_problem()
    manager = CompositeSurrogateManager({"objective": Existing()})
    diagnostics = _codes(manager, problem)
    assert diagnostics == []
    single = Existing()
    diagnostics = _codes(single, problem)
    assert diagnostics == []


def test_row_selector_and_fit_scope_combinations_are_checked() -> None:
    problem = optional_constraint_sphere_problem()
    missing_center = SingleSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        targets=["f"],
        rows=NearestRows(3),
        fit_scope=Shared(),
    )
    found = _codes(missing_center, problem)
    assert [(d.severity, d.code) for d in found] == [
        (Severity.ERROR, "rows_need_candidates")
    ]
    assert "needs candidates" in found[0].message

    redundant = SingleSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        targets=["f"],
        rows=AllRows(),
        fit_scope=PerCandidate(),
    )
    root = diagnostics_root(individual_strategy(problem, manager=redundant))
    _, diagnostics = preparation_diagnostics(root, problem)
    warnings = [item for item in diagnostics if item.code == "all_rows_with_candidate"]
    assert len(warnings) == 1
    assert warnings[0].severity is Severity.WARNING
    assert "selects every row" in warnings[0].message


def test_population_sources_report_why_the_population_is_missing() -> None:
    with pytest.raises(ValidationError, match="PopulationRows needs a population"):
        PopulationRows().source(Data(population=None))
    with pytest.raises(ValidationError, match="NearestRows needs the population"):
        NearestRows(1, around="population").select(
            Data(
                x=np.zeros((2, 2)),
                distances=lambda points: np.zeros((len(points), 2)),
                candidates=None,
                population_x=None,
            )
        )
