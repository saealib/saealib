"""The check before a run and the calls of a run agree on what a component reads."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fakes import ScalingEncoder, archive_from_rows
from _support.transform_probes import (
    ProbeSurrogate,
    probe_optimizer,
    probe_problem,
)

from saealib import (
    ConfigurationError,
    KNNObjectiveSet,
    Optimizer,
    Problem,
    SklearnGPRSurrogate,
)
from saealib.acquisition import MeanPrediction
from saealib.surrogate import (
    PerObjectiveSurrogate,
    PostFitSurrogate,
    SurrogatePrediction,
)
from saealib.surrogate.manager import (
    GlobalSurrogateManager,
    LocalSurrogateManager,
)
from saealib.surrogate.training_set import (
    ArchiveObjectiveSet,
    LevelBasedSet,
)
from saealib.transform import (
    BoundsScaling,
    LogTransform,
    RangeScaling,
    StandardScaling,
)


def _found(optimizer: Any, code: str) -> list[str]:
    return [d.message for d in optimizer.diagnose() if d.code == code]


def _spreads(checked_runtime: Any, optimizer: Any) -> list[float]:
    """Return the spread of the first targets of each child."""
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        children = run.optimizer.strategy.surrogate_manager.surrogate.surrogates
        return [float(np.ptp(child.fitted[0][1])) for child in children]


@pytest.mark.parametrize("wrapped", [False, True])
def test_a_child_for_one_objective_is_scaled_by_it_through_any_wrapper(
    wrapped: bool, checked_runtime: Any
) -> None:
    children = [ProbeSurrogate().with_transform(f=RangeScaling()) for _ in range(2)]
    held = [PostFitSurrogate(child) if wrapped else child for child in children]
    manager = LocalSurrogateManager(PerObjectiveSurrogate(held), KNNObjectiveSet(3))
    optimizer = probe_optimizer(manager=manager, problem=probe_problem(2))
    with checked_runtime(optimizer, seed=0) as run:
        run.run()
        value = run.optimizer.strategy.acquisition.seen[0]["value"]
        f = np.array(run.optimizer.observation.archive.f)[:12]
    np.testing.assert_allclose(value[0], (f.min(axis=0) + f.max(axis=0)) / 2.0)
    np.testing.assert_array_equal(value, np.broadcast_to(value[0], value.shape))


@pytest.mark.parametrize("column", [0, 1])
def test_columns_named_above_are_objectives_of_the_problem(
    column: int, checked_runtime: Any
) -> None:
    surrogate = PerObjectiveSurrogate([ProbeSurrogate(), ProbeSurrogate()])
    optimizer = probe_optimizer(surrogate, problem=probe_problem(2))
    optimizer.with_transform(f=RangeScaling(columns=[column]))
    spreads = _spreads(checked_runtime, optimizer)
    assert spreads[column] == pytest.approx(1.0)
    assert spreads[1 - column] > 2.0


class _Direct(GlobalSurrogateManager):
    """Fit and ask the child of each objective without its parent."""

    predicts = "objective"
    provides_uncertainty = True

    def predict(self, candidates_x, archive, *, refit=True, **options):
        children = self.surrogate.surrogates
        for column, child in enumerate(children):
            child.fit(archive.x, archive.f[:, column])
        found = [child.predict(candidates_x) for child in children]
        return SurrogatePrediction.objective(
            np.column_stack([p.value for p in found]),
            np.column_stack([p.std for p in found]),
        )


def test_the_place_of_a_component_counts_and_not_its_caller(
    checked_runtime: Any,
) -> None:
    surrogate = PerObjectiveSurrogate([ProbeSurrogate(), ProbeSurrogate()])
    optimizer = probe_optimizer(manager=_Direct(surrogate), problem=probe_problem(2))
    optimizer.with_transform(f=RangeScaling(columns=[1]))
    first, second = _spreads(checked_runtime, optimizer)
    assert first > 2.0 and second == pytest.approx(1.0)


def test_columns_named_on_a_child_are_its_own(checked_runtime: Any) -> None:
    children = [ProbeSurrogate(), ProbeSurrogate()]
    children[1].with_transform(f=RangeScaling(columns=[0]))
    optimizer = probe_optimizer(
        PerObjectiveSurrogate(children), problem=probe_problem(2)
    )
    first, second = _spreads(checked_runtime, optimizer)
    assert first > 2.0 and second == pytest.approx(1.0)


@pytest.mark.parametrize("place", ["optimizer", "child"])
def test_an_objective_that_is_not_read_is_refused_before_the_run(place: str) -> None:
    children = [ProbeSurrogate(), ProbeSurrogate()]
    optimizer = probe_optimizer(
        PerObjectiveSurrogate(children), problem=probe_problem(2)
    )
    held, column = (optimizer, 2) if place == "optimizer" else (children[1], 1)
    held.with_transform(f=RangeScaling(columns=[column]))
    with pytest.raises(ConfigurationError, match=r"at strategy\..*does not fit"):
        optimizer.create_runtime(seed=0)


def test_a_training_set_without_distances_reads_no_transform() -> None:
    training_set = ArchiveObjectiveSet().with_transform(x=LogTransform())
    optimizer = probe_optimizer(
        manager=GlobalSurrogateManager(ProbeSurrogate(), training_set)
    )
    assert not _found(optimizer, "transform_not_applicable")
    ((message),) = _found(optimizer, "transform_without_effect")
    assert "ArchiveObjectiveSet has no effect" in message
    (shown,) = _found(optimizer, "transform_selected")
    assert "training_set" not in shown


def test_no_warning_for_a_default_that_labels_would_not_use() -> None:
    manager = GlobalSurrogateManager(SklearnGPRSurrogate(), LevelBasedSet())
    optimizer = probe_optimizer(manager=manager, acquisition=MeanPrediction())
    optimizer.with_transform(f=None)
    assert not _found(optimizer, "transform_default_switched_off")


class _PositionalPredict(GlobalSurrogateManager):
    predicts = "objective"
    provides_uncertainty = True

    def predict(
        self,
        candidates_x: Any,
        archive: Any,
        feature_encoder: Any = None,
        refit: bool = True,
        population: Any = None,
        comparator: Any = None,
    ) -> SurrogatePrediction:
        assert feature_encoder is not None
        features = np.asarray(feature_encoder.encode(archive.genomes), dtype=float)
        self.surrogate.fit(features, archive.f)
        return self.surrogate.predict(candidates_x)


def test_a_positional_override_reads_arguments_at_its_own_places(
    checked_runtime: Any,
) -> None:
    encoder = ScalingEncoder([3.0, 1.0])
    archive = archive_from_rows(
        np.array([[10.0, 0.0], [14.0, 0.0]]),
        f=np.array([[0.0], [1.0]]),
    )
    manager = _PositionalPredict(ProbeSurrogate(), ArchiveObjectiveSet())
    candidates = np.array([[30.0, 0.0]])
    optimizer = probe_optimizer(manager=manager)
    with checked_runtime(optimizer, seed=0) as run:
        held = run.optimizer.strategy.surrogate_manager
        held.predict(candidates, archive, encoder)
        asked = held.surrogate.asked
    np.testing.assert_array_equal(asked[0], candidates)


class _EncodedFit(GlobalSurrogateManager):
    predicts = "objective"
    provides_uncertainty = True

    def _fit_encoded(self, candidates_x, archive, encoder):
        features = np.asarray(encoder.encode(archive.genomes), dtype=float)
        self.surrogate.fit(features, archive.f)
        return self.surrogate.predict(candidates_x)


class _ProgressByPosition(_EncodedFit):
    predicts = "objective"
    provides_uncertainty = True

    def predict(
        self,
        candidates_x: Any,
        archive: Any,
        refit: bool = True,
        population: Any = None,
        comparator: Any = None,
        **kw: Any,
    ) -> SurrogatePrediction:
        return self._fit_encoded(candidates_x, archive, kw["feature_encoder"])


class _ExtraByPosition(_EncodedFit):
    predicts = "objective"
    provides_uncertainty = True

    def predict(
        self, candidates_x: Any, archive: Any, *extra: Any, **kw: Any
    ) -> SurrogatePrediction:
        return self._fit_encoded(candidates_x, archive, kw["feature_encoder"])


@pytest.mark.parametrize(
    "manager", [_ProgressByPosition, _ExtraByPosition], ids=["progress", "extra"]
)
def test_an_encoder_after_positional_arguments_is_read_from_its_keyword(
    manager: Any, checked_runtime: Any
) -> None:
    encoder = ScalingEncoder([3.0, 1.0])
    archive = archive_from_rows(
        np.array([[10.0, 0.0], [14.0, 0.0]]),
        f=np.array([[0.0], [1.0]]),
    )
    candidates = np.array([[30.0, 0.0]])
    optimizer = probe_optimizer(
        manager=manager(ProbeSurrogate(), ArchiveObjectiveSet())
    )
    with checked_runtime(optimizer, seed=0) as run:
        held = run.optimizer.strategy.surrogate_manager
        held.predict(
            candidates,
            archive,
            True,
            None,
            None,
            feature_encoder=encoder,
        )
        fitted = held.surrogate.fitted[0][0]
    np.testing.assert_array_equal(fitted, archive.x * np.array([3.0, 1.0]))


@pytest.mark.parametrize("lb_mode", ["raises", "none"])
@pytest.mark.parametrize("factory", ["default", "probe"])
def test_unreadable_bounds_do_not_break_diagnosis(lb_mode: str, factory: str) -> None:
    problem = probe_problem()

    def lb(self: Any) -> Any:
        if lb_mode == "raises":
            raise RuntimeError("no lower bounds")
        return None

    problem.__class__ = type("OwnProblem", (type(problem),), {"lb": property(lb)})
    optimizer = (
        Optimizer(problem) if factory == "default" else probe_optimizer(problem=problem)
    )
    diagnostics = optimizer.diagnose()
    assert not [
        d
        for d in diagnostics
        if d.code in ("transform_not_applicable", "transform_not_applicable")
    ]

    for step in (BoundsScaling(), LogTransform()):
        checked = probe_optimizer(problem=problem)
        surrogate = checked.strategy.surrogate_manager.surrogate
        surrogate.with_transform(x=step)
        errors = [d for d in checked.diagnose() if d.code == "transform_not_applicable"]
        assert errors and "bounds" in errors[0].message
    for step in (RangeScaling(), StandardScaling()):
        checked = probe_optimizer(problem=problem)
        surrogate = checked.strategy.surrogate_manager.surrogate
        surrogate.with_transform(x=step)
        assert not [
            d for d in checked.diagnose() if d.code == "transform_not_applicable"
        ]


def test_bounds_shorter_than_the_problem_dimension_are_not_used(
    checked_runtime: Any,
) -> None:
    problem = probe_problem()
    problem.__class__ = type(
        "NarrowBoundsProblem",
        (type(problem),),
        {
            "lb": property(lambda self: np.array([10.0])),
            "ub": property(lambda self: np.array([14.0])),
        },
    )
    optimizer = probe_optimizer(problem=problem)
    assert not [d for d in optimizer.diagnose() if d.code == "transform_not_applicable"]
    archive = archive_from_rows(
        np.array([[10.0, 0.0], [14.0, 0.0]]),
        f=np.array([[0.0], [1.0]]),
    )
    with checked_runtime(optimizer, seed=0) as run:
        held = run.optimizer.strategy.surrogate_manager
        held.fit(archive)
        fitted = held.surrogate.fitted[0][0]
    np.testing.assert_array_equal(fitted, archive.x)

    checked = probe_optimizer(problem=problem)
    checked.strategy.surrogate_manager.surrogate.with_transform(x=BoundsScaling())
    errors = [d for d in checked.diagnose() if d.code == "transform_not_applicable"]
    assert errors and "bounds" in errors[0].message


def test_a_scalar_bound_is_used_for_every_variable(checked_runtime: Any) -> None:
    problem = Problem(
        func=lambda x: np.array([0.0]),
        dim=2,
        n_obj=1,
        direction=-np.ones(1),
        lb=10.0,
        ub=20.0,
    )
    archive = archive_from_rows(
        np.array([[10.0, 10.0], [20.0, 20.0]]),
        f=np.array([[0.0], [1.0]]),
    )
    optimizer = probe_optimizer(problem=problem)
    with checked_runtime(optimizer, seed=0) as run:
        held = run.optimizer.strategy.surrogate_manager
        held.fit(archive)
        fitted = held.surrogate.fitted[0][0]
    np.testing.assert_array_equal(fitted, [[0.0, 0.0], [1.0, 1.0]])
