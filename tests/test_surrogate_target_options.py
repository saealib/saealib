"""Behavior checks for target options, accuracy checks, and feature width."""

from __future__ import annotations

import pickle
from typing import Any, ClassVar

import numpy as np
import pytest
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import diagnostics_root, individual_strategy
from _support.surrogate_integration import mixed_problem
from _support.transform_probes import ProbeSurrogate, probe_optimizer

from saealib import ValidationError
from saealib.acquisition import MeanPrediction
from saealib.diagnostics import Severity
from saealib.execution.preparation import preparation_diagnostics
from saealib.surrogate import (
    RBF,
    PerObjective,
    PostFitSurrogate,
    RegressionSurrogate,
    Surrogate,
    SurrogatePrediction,
)
from saealib.surrogate.accuracy_evaluator import LOO
from saealib.surrogate.manager import (
    Global,
    Local,
    Single,
)
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.surrogate.rows import (
    AllRows,
    Nearest,
)
from saealib.surrogate.training_set import (
    ArchiveObjective,
    ConstraintObjective,
    Data,
    KNNObjective,
)
from saealib.transform import StandardScaling


def _errors(manager: Any, problem: Any, **options: Any) -> list[Any]:
    root = diagnostics_root(
        individual_strategy(
            problem,
            manager=manager,
            acquisition=MeanPrediction(),
            **options,
        )
    )
    _, diagnostics = preparation_diagnostics(root, problem)
    return [
        item
        for item in diagnostics
        if item.severity is Severity.ERROR and item.code.startswith("check_fit")
    ]


def test_accuracy_check_fit_refuses_a_model_that_cannot_fit_f_alone() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    children = [RBF(Gaussian()), RBF(Gaussian())]
    refused = _errors(
        Global(
            PerObjective(children),
            targets=["f", "g"],
            accuracy_evaluator=LOO(),
        ),
        problem,
    )
    assert len(refused) == 1
    assert refused[0].code == "check_fit_refused"
    assert "cannot fit f[0]: expects 2 target columns, got 1" in refused[0].message
    assert (
        _errors(
            Global(
                PerObjective(children),
                targets=["f", "g"],
            ),
            problem,
        )
        == []
    )


def test_local_manager_uses_n_neighbors_without_training_set() -> None:
    model = RBF(Gaussian())
    nearby = Local(model, n_neighbors=7)
    assert isinstance(nearby.training_set, KNNObjective)
    assert nearby.training_set.n_neighbors == 7
    default = Local(RBF(Gaussian()))
    assert default.training_set.n_neighbors == 50
    with pytest.raises(ValidationError) as raised:
        Local(
            RBF(Gaussian()),
            training_set=KNNObjective(10),
            n_neighbors=7,
        )
    assert str(raised.value) == (
        "surrogate.manager.Local cannot use n_neighbors and training_set together"
    )


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (
            lambda: Global(
                RBF(Gaussian()),
                training_set=ArchiveObjective(),
                targets=["f"],
            ),
            "surrogate.manager.Global",
        ),
        (
            lambda: Local(
                RBF(Gaussian()),
                training_set=KNNObjective(10),
                targets=["f"],
            ),
            "surrogate.manager.Local",
        ),
    ],
    ids=["global", "local"],
)
def test_targeted_managers_refuse_training_set_with_public_name(
    factory: Any, expected: str
) -> None:
    with pytest.raises(ValidationError) as raised:
        factory()
    assert str(raised.value) == (
        f"{expected} cannot use targets and training_set together"
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Single(RBF(Gaussian()), targets=["f", "g"]),
        lambda: Global(RBF(Gaussian()), targets=["f", "g"]),
        lambda: Local(RBF(Gaussian()), targets=["f"], n_neighbors=3),
    ],
    ids=["single", "global", "local"],
)
def test_targeted_managers_pickle(factory: Any) -> None:
    manager = factory()
    restored = pickle.loads(pickle.dumps(manager))
    assert type(restored) is type(manager)
    assert restored.targets == manager.targets
    assert restored.predicts == manager.predicts


class PlainModel(RegressionSurrogate):
    def __init__(self, seen: list[Any]) -> None:
        self.seen = seen

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(value=np.zeros((rows, 1)))

    def check_fit(self, data: Any) -> bool:
        self.seen.append(data.n_features)
        return True


class EmptyRejectingEncoder:
    default_transform: ClassVar = {}

    def encode(self, genomes: Any) -> np.ndarray:
        if len(genomes) == 0:
            raise ValueError("empty batch")
        return np.zeros((len(genomes), 2))


def test_check_fit_receives_none_when_feature_width_is_unknown() -> None:
    problem = mixed_problem()
    seen: list[Any] = []
    manager = Global(PlainModel(seen), targets=["f"])
    errors = _errors(manager, problem, feature_encoder=EmptyRejectingEncoder())
    assert errors == []
    assert seen == [None]


def test_invalid_targets_use_the_actual_manager_class_name() -> None:
    model = RBF(Gaussian())
    for factory, expected in (
        (Global, "Global"),
        (Local, "Local"),
        (Single, "Single"),
    ):
        with pytest.raises(ValidationError, match=expected) as error:
            factory(model, targets=[])
        assert "Single" not in str(error.value) or (expected == "Single")


def test_check_fit_docstring_mentions_unknown_feature_width() -> None:
    doc = Surrogate.check_fit.__doc__
    assert doc is not None
    assert "``n_features`` is the encoded width, or ``None`` when unknown;" in doc


@pytest.mark.parametrize(("rows", "listed"), [(AllRows(), False), (Nearest(2), True)])
def test_transform_selected_lists_only_row_selectors_that_use_distances(
    rows: Any, listed: bool
) -> None:
    manager = Single(ProbeSurrogate(), targets=["f"], rows=rows, fit_scope="candidate")
    optimizer = probe_optimizer(manager=manager)
    optimizer.with_transform(x=StandardScaling())
    messages = [
        item.message
        for item in optimizer.diagnose()
        if item.code == "transform_selected"
    ]
    assert len(messages) == 1
    line = "strategy.surrogate_manager.rows: x = StandardScaling()"
    assert (line in messages[0]) is listed


def test_a_row_selector_that_selects_all_never_reads_a_transform() -> None:
    manager = Local(
        ProbeSurrogate(),
        ConstraintObjective(),
        LOO(),
    )
    setattr(manager, "rows", AllRows())
    optimizer = probe_optimizer(manager=manager)
    optimizer.with_transform(x=StandardScaling())
    messages = [
        item.message
        for item in optimizer.diagnose()
        if item.code == "transform_selected"
    ]
    assert len(messages) == 1
    assert "strategy.surrogate_manager.rows" not in messages[0]


class _NamedTarget:
    def __init__(self, name: str) -> None:
        self.name = name
        self.levels = None


class _AnswerModel(RegressionSurrogate):
    def __init__(self, answer: Any) -> None:
        self.answer = answer

    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(np.zeros((rows, 1)))

    def check_fit(self, data: Any) -> Any:
        if callable(self.answer):
            return self.answer(data)
        return self.answer


def test_post_fit_check_fit_returns_the_inner_answer() -> None:
    seen: list[tuple[Any, list[str]]] = []

    def record(data: Data) -> str:
        seen.append((data.n_features, [target.name for target in data.targets]))
        return "inner reason"

    wrapped = PostFitSurrogate(_AnswerModel(record))
    data = Data(n_features=7, targets=(_NamedTarget("f[0]"),))
    assert wrapped.check_fit(data) == "inner reason"
    assert seen == [(7, ["f[0]"])]
    assert PostFitSurrogate(_AnswerModel(True)).check_fit(data) is True
    assert PostFitSurrogate(_AnswerModel(None)).check_fit(data) is None


def test_per_objective_check_fit_passes_each_child_one_column() -> None:
    seen: list[list[tuple[Any, list[str]]]] = [[], []]

    def recorder(index: int, answer: Any) -> Any:
        def record(data: Data) -> Any:
            seen[index].append(
                (data.n_features, [target.name for target in data.targets])
            )
            return answer

        return _AnswerModel(record)

    data = Data(
        n_features=6,
        targets=(_NamedTarget("f[0]"), _NamedTarget("f[1]")),
    )
    all_true = PerObjective([recorder(0, True), recorder(1, True)])
    assert all_true.check_fit(data) is True
    assert seen == [[(6, ["f[0]"])], [(6, ["f[1]"])]]

    first_refused = PerObjective(
        [_AnswerModel("first reason"), _AnswerModel("second reason")]
    )
    assert first_refused.check_fit(data) == "first reason"
    unknown_then_refused = PerObjective(
        [_AnswerModel(None), _AnswerModel("second reason")]
    )
    assert unknown_then_refused.check_fit(data) == "second reason"
    with_unknown = PerObjective([_AnswerModel(True), _AnswerModel(None)])
    assert with_unknown.check_fit(data) is None


def test_per_objective_fit_override_keeps_returning_unknown() -> None:
    class Overriding(PerObjective):
        def fit(self, train_x: Any, train_y: Any) -> None:
            return super().fit(train_x, train_y)

    data = Data(
        n_features=4,
        targets=(_NamedTarget("f[0]"), _NamedTarget("f[1]")),
    )
    model = Overriding([_AnswerModel("refused"), _AnswerModel(True)])
    assert model.check_fit(data) is None
    accepted = Overriding([_AnswerModel(True), _AnswerModel(True)])
    assert accepted.check_fit(data) is None
    mismatch = Overriding([_AnswerModel(True)])
    assert mismatch.check_fit(data) is None
