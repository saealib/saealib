"""
Tests for the callback module.

Tests cover:
- CallbackManager: register, dispatch, unregister, replace
- Event hierarchy: base class and subclass field definitions
- Built-in handlers: logging_generation, logging_generation_hv
- PostEvaluationEvent dispatch from IndividualBased
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from saealib.callback import (
    CallbackManager,
    Event,
    GenerationEndEvent,
    GenerationStartEvent,
    PostAskEvent,
    PostCrossoverEvent,
    PostEvaluationEvent,
    PostMutationEvent,
    PostSurrogateFitEvent,
    RunEndEvent,
    RunStartEvent,
    SurrogateEndEvent,
    SurrogateStartEvent,
    logging_generation,
    logging_generation_hv,
)
from saealib.comparator import SingleObjective
from saealib.exceptions import ValidationError
from saealib.population import Archive, ParetoArchive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.surrogate import RBF
from saealib.surrogate.rbf_kernel import Gaussian

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

DIM = 2
N_OBJ = 1
_ATTRS_1OBJ = [
    PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
    PopulationAttribute(name="f", dtype=np.float64, shape=(N_OBJ,)),
    PopulationAttribute(name="g", dtype=np.float64, shape=(0,)),
    PopulationAttribute(name="cv", dtype=np.float64, shape=()),
]


def _make_problem() -> Problem:
    return Problem(
        func=lambda x: np.array([np.sum(x**2)]),
        dim=DIM,
        n_obj=N_OBJ,
        direction=np.array([-1.0]),
        lb=[-5.0] * DIM,
        ub=[5.0] * DIM,
    )


def _make_archive(n: int = 20, rng_seed: int = 42) -> Archive:
    arc = Archive(_ATTRS_1OBJ, init_capacity=n + 10)
    rng = np.random.default_rng(rng_seed)
    for _ in range(n):
        x = rng.uniform(-2.0, 2.0, size=DIM)
        f = np.array([np.sum(x**2)])
        arc.add(x=x, f=f)
    return arc


def _make_population(n: int = 5, rng_seed: int = 7) -> Population:
    pop = Population(_ATTRS_1OBJ, init_capacity=n + 5)
    rng = np.random.default_rng(rng_seed)
    xs = rng.uniform(-2.0, 2.0, size=(n, DIM))
    fs = np.array([[np.sum(x**2)] for x in xs])
    pop.extend({"x": xs, "f": fs})
    return pop


def _make_pareto_archive() -> ParetoArchive:
    return ParetoArchive(_ATTRS_1OBJ, init_capacity=30, direction=np.array([-1.0]))


class _MockProvider:
    """Minimal provider that records dispatched events."""

    def __init__(self) -> None:
        self.cbmanager = CallbackManager()
        self.dispatched: list[Event] = []

    def dispatch(self, event: Event) -> None:
        self.cbmanager.dispatch(event)
        self.dispatched.append(event)


def _make_ctx(
    archive: Archive | None = None, population: Population | None = None
) -> SimpleNamespace:
    problem = _make_problem()
    arc = archive if archive is not None else _make_archive()
    pop = population if population is not None else _make_population()
    return SimpleNamespace(
        problem=problem,
        n_obj=problem.n_obj,
        comparator=SingleObjective(),
        population=pop,
        archive=arc,
        pareto_archive=_make_pareto_archive(),
        fe=10,
        gen=1,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cbmanager() -> CallbackManager:
    return CallbackManager()


# ===========================================================================
# CallbackManager Tests
# ===========================================================================
class TestCallbackManager:
    """Tests for CallbackManager: register, dispatch, unregister, replace."""

    def test_register_stores_handler(self, cbmanager: CallbackManager) -> None:
        handler = MagicMock()
        cbmanager.register(RunStartEvent, handler)
        assert handler in cbmanager.handlers[RunStartEvent]

    def test_dispatch_calls_handler(self, cbmanager: CallbackManager) -> None:
        handler = MagicMock()
        cbmanager.register(RunStartEvent, handler)
        ctx = _make_ctx()
        event = RunStartEvent(ctx=ctx)
        cbmanager.dispatch(event)
        handler.assert_called_once_with(event)

    def test_dispatch_passes_exact_event_object(
        self, cbmanager: CallbackManager
    ) -> None:
        received = []
        cbmanager.register(RunStartEvent, received.append)
        ctx = _make_ctx()
        event = RunStartEvent(ctx=ctx)
        cbmanager.dispatch(event)
        assert received[0] is event

    def test_dispatch_calls_multiple_handlers_in_order(
        self, cbmanager: CallbackManager
    ) -> None:
        order: list[int] = []
        cbmanager.register(RunStartEvent, lambda _: order.append(1))
        cbmanager.register(RunStartEvent, lambda _: order.append(2))
        cbmanager.register(RunStartEvent, lambda _: order.append(3))
        ctx = _make_ctx()
        cbmanager.dispatch(RunStartEvent(ctx=ctx))
        assert order == [1, 2, 3]

    def test_dispatch_stops_at_the_first_handler_failure(
        self, cbmanager: CallbackManager
    ) -> None:
        error = RuntimeError("handler refused")
        order: list[str] = []

        def fail(_: RunStartEvent) -> None:
            order.append("fail")
            raise error

        cbmanager.register(RunStartEvent, fail)
        cbmanager.register(RunStartEvent, lambda _: order.append("later"))
        ctx = _make_ctx()
        with pytest.raises(RuntimeError) as info:
            cbmanager.dispatch(RunStartEvent(ctx=ctx))
        assert info.value is error
        assert order == ["fail"]

    def test_dispatch_ignores_other_event_types(
        self, cbmanager: CallbackManager
    ) -> None:
        handler = MagicMock()
        cbmanager.register(RunEndEvent, handler)
        ctx = _make_ctx()
        cbmanager.dispatch(RunStartEvent(ctx=ctx))
        handler.assert_not_called()

    def test_dispatch_with_no_handlers_does_not_raise(
        self, cbmanager: CallbackManager
    ) -> None:
        ctx = _make_ctx()
        cbmanager.dispatch(RunStartEvent(ctx=ctx))  # should not raise

    def test_unregister_removes_handler(self, cbmanager: CallbackManager) -> None:
        handler = MagicMock()
        cbmanager.register(RunStartEvent, handler)
        cbmanager.unregister(RunStartEvent, handler)
        ctx = _make_ctx()
        cbmanager.dispatch(RunStartEvent(ctx=ctx))
        handler.assert_not_called()

    def test_unregister_unknown_raises_value_error(
        self, cbmanager: CallbackManager
    ) -> None:
        handler = MagicMock()
        with pytest.raises(ValueError):
            cbmanager.unregister(RunStartEvent, handler)

    def test_replace_swaps_handler(self, cbmanager: CallbackManager) -> None:
        old = MagicMock()
        new = MagicMock()
        cbmanager.register(RunStartEvent, old)
        cbmanager.replace(RunStartEvent, old, new)
        ctx = _make_ctx()
        cbmanager.dispatch(RunStartEvent(ctx=ctx))
        old.assert_not_called()
        new.assert_called_once()

    def test_replace_preserves_position(self, cbmanager: CallbackManager) -> None:
        order: list[str] = []

        def h1(_: RunStartEvent) -> None:
            order.append("h1")

        def h2(_: RunStartEvent) -> None:
            order.append("h2")

        def h3(_: RunStartEvent) -> None:
            order.append("h3")

        cbmanager.register(RunStartEvent, h1)
        cbmanager.register(RunStartEvent, h2)
        cbmanager.register(RunStartEvent, h3)

        def new(_: RunStartEvent) -> None:
            order.append("new")

        cbmanager.replace(RunStartEvent, h2, new)
        ctx = _make_ctx()
        cbmanager.dispatch(RunStartEvent(ctx=ctx))
        assert order == ["h1", "new", "h3"]

    def test_replace_unknown_old_raises_value_error(
        self, cbmanager: CallbackManager
    ) -> None:
        old = MagicMock()
        new = MagicMock()
        with pytest.raises(ValueError):
            cbmanager.replace(RunStartEvent, old, new)

    def test_register_same_handler_twice(self, cbmanager: CallbackManager) -> None:
        """Registering the same function twice results in two calls."""
        counter = [0]

        def handler(_: RunStartEvent) -> None:
            counter[0] += 1

        cbmanager.register(RunStartEvent, handler)
        cbmanager.register(RunStartEvent, handler)
        ctx = _make_ctx()
        cbmanager.dispatch(RunStartEvent(ctx=ctx))
        assert counter[0] == 2


# ===========================================================================
# Event class structure Tests
# ===========================================================================
class TestEventClasses:
    """Tests that event dataclasses expose the expected fields."""

    def test_event_has_ctx(self) -> None:
        ctx = _make_ctx()
        e = RunStartEvent(ctx=ctx)
        assert e.ctx is ctx

    @pytest.mark.parametrize(
        "cls",
        [
            RunStartEvent,
            RunEndEvent,
            GenerationStartEvent,
            GenerationEndEvent,
        ],
    )
    def test_lifecycle_events_are_event_subclasses(self, cls) -> None:
        ctx = _make_ctx()
        e = cls(ctx=ctx)
        assert isinstance(e, Event)

    def test_post_crossover_event_has_candidates(self) -> None:
        ctx = _make_ctx()
        cand = np.zeros((3, DIM))
        e = PostCrossoverEvent(ctx=ctx, candidates=cand)
        np.testing.assert_array_equal(e.candidates, cand)

    def test_post_mutation_event_has_candidates(self) -> None:
        ctx = _make_ctx()
        cand = np.ones((4, DIM))
        e = PostMutationEvent(ctx=ctx, candidates=cand)
        np.testing.assert_array_equal(e.candidates, cand)

    def test_post_ask_event_has_candidates(self) -> None:
        ctx = _make_ctx()
        cand = np.eye(DIM)
        e = PostAskEvent(ctx=ctx, candidates=cand)
        np.testing.assert_array_equal(e.candidates, cand)

    def test_surrogate_start_event_has_offspring(self) -> None:
        ctx = _make_ctx()
        pop = _make_population(3)
        e = SurrogateStartEvent(ctx=ctx, offspring=pop)
        assert e.offspring is pop

    def test_surrogate_end_event_has_offspring(self) -> None:
        ctx = _make_ctx()
        pop = _make_population(3)
        e = SurrogateEndEvent(ctx=ctx, offspring=pop)
        assert e.offspring is pop

    def test_post_surrogate_fit_event_fields(self) -> None:
        ctx = _make_ctx()
        surrogate = RBF(Gaussian())
        train_x = np.zeros((10, DIM))
        train_f = np.zeros((10, N_OBJ))
        e = PostSurrogateFitEvent(
            ctx=ctx,
            surrogate=surrogate,
            train_x=train_x,
            train_f=train_f,
        )
        assert e.surrogate is surrogate
        np.testing.assert_array_equal(e.train_x, train_x)
        np.testing.assert_array_equal(e.train_f, train_f)

    def test_post_surrogate_fit_event_defaults_none(self) -> None:
        ctx = _make_ctx()
        e = PostSurrogateFitEvent(ctx=ctx)
        assert e.surrogate is None
        assert e.train_x is None
        assert e.train_f is None

    def test_post_evaluation_event_has_offspring(self) -> None:
        ctx = _make_ctx()
        pop = _make_population(2)
        e = PostEvaluationEvent(ctx=ctx, offspring=pop)
        assert e.offspring is pop

    def test_post_evaluation_event_default_offspring_none(self) -> None:
        ctx = _make_ctx()
        e = PostEvaluationEvent(ctx=ctx)
        assert e.offspring is None


# ===========================================================================
# Built-in handler Tests
# ===========================================================================
class TestLoggingGenerationHandler:
    """Tests for logging_generation and logging_generation_hv."""

    def _make_1obj_ctx(self) -> SimpleNamespace:
        arc = _make_archive(20)
        return _make_ctx(archive=arc)

    def _make_2obj_ctx(self) -> SimpleNamespace:
        attrs = [
            PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
            PopulationAttribute(name="f", dtype=np.float64, shape=(2,)),
            PopulationAttribute(name="g", dtype=np.float64, shape=(0,)),
            PopulationAttribute(name="cv", dtype=np.float64, shape=()),
        ]
        arc = Archive(attrs, init_capacity=30)
        rng = np.random.default_rng(0)
        for _ in range(20):
            x = rng.uniform(0.0, 2.0, size=DIM)
            f = np.array([np.sum(x**2), np.sum((x - 2.0) ** 2)])
            arc.add(x=x, f=f)
        problem = Problem(
            func=lambda x: np.array([np.sum(x**2), np.sum((x - 2.0) ** 2)]),
            dim=DIM,
            n_obj=2,
            direction=np.array([-1.0, -1.0]),
            lb=[-5.0] * DIM,
            ub=[5.0] * DIM,
        )
        pop = Population(attrs, init_capacity=5)
        pareto_arc = ParetoArchive(
            attrs, init_capacity=30, direction=np.array([-1.0, -1.0])
        )
        return SimpleNamespace(
            problem=problem,
            n_obj=2,
            comparator=object(),
            population=pop,
            archive=arc,
            pareto_archive=pareto_arc,
            fe=10,
            gen=1,
        )

    def test_logging_generation_single_obj_does_not_raise(self, caplog) -> None:
        ctx = self._make_1obj_ctx()
        event = GenerationStartEvent(ctx=ctx)
        with caplog.at_level(logging.INFO, logger="saealib.callback"):
            logging_generation(event)
        assert "Generation" in caplog.text

    def test_logging_generation_single_obj_logs_best_f(self, caplog) -> None:
        ctx = self._make_1obj_ctx()
        event = GenerationStartEvent(ctx=ctx)
        with caplog.at_level(logging.INFO, logger="saealib.callback"):
            logging_generation(event)
        assert "Best f" in caplog.text

    def test_logging_generation_uses_public_module_logger(self, caplog) -> None:
        ctx = self._make_1obj_ctx()
        event = GenerationStartEvent(ctx=ctx)
        with caplog.at_level(logging.INFO, logger="saealib.callback"):
            logging_generation(event)
        records = [r for r in caplog.records if "Generation" in r.getMessage()]
        assert records
        assert {record.name for record in records} == {"saealib.callback"}

    def test_logging_generation_multi_obj_does_not_raise(self, caplog) -> None:
        ctx = self._make_2obj_ctx()
        event = GenerationStartEvent(ctx=ctx)
        with caplog.at_level(logging.INFO, logger="saealib.callback"):
            logging_generation(event)
        assert "Front1" in caplog.text

    def test_logging_generation_skips_multiobjective_sort_when_info_disabled(
        self, caplog, monkeypatch
    ) -> None:
        sort_spy = MagicMock()
        monkeypatch.setattr("saealib.callback._handlers._best_front_rows", sort_spy)
        event = GenerationStartEvent(ctx=self._make_2obj_ctx())
        with caplog.at_level(logging.WARNING, logger="saealib.callback"):
            logging_generation(event)
        sort_spy.assert_not_called()

    def test_logging_generation_hv_skips_hypervolume_when_info_disabled(
        self, caplog, monkeypatch
    ) -> None:
        hypervolume_spy = MagicMock()
        monkeypatch.setattr("saealib.callback._handlers.hypervolume", hypervolume_spy)
        handler = logging_generation_hv(np.array([10.0, 10.0]))
        event = GenerationStartEvent(ctx=self._make_2obj_ctx())
        with caplog.at_level(logging.WARNING, logger="saealib.callback"):
            handler(event)
        hypervolume_spy.assert_not_called()

    def test_logging_generation_hv_returns_callable(self) -> None:
        ref = np.array([10.0, 10.0])
        handler = logging_generation_hv(ref)
        assert callable(handler)

    def test_logging_generation_hv_does_not_raise(self, caplog) -> None:
        ctx = self._make_2obj_ctx()
        ref = np.array([10.0, 10.0])
        handler = logging_generation_hv(ref)
        event = GenerationStartEvent(ctx=ctx)
        with caplog.at_level(logging.INFO, logger="saealib.callback"):
            handler(event)
        assert "Generation" in caplog.text
        assert "HV" in caplog.text

    def test_logging_generation_registered_and_dispatched(self) -> None:
        """logging_generation fires correctly via CallbackManager."""
        cbm = CallbackManager()
        cbm.register(GenerationStartEvent, logging_generation)
        ctx = self._make_1obj_ctx()
        prov = _MockProvider()
        prov.cbmanager = cbm
        event = GenerationStartEvent(ctx=ctx)
        cbm.dispatch(event)  # should not raise


# ===========================================================================
# PostEvaluationEvent dispatch Tests
# ===========================================================================


# ---------------------------------------------------------------------------


def test_logging_generation_front_uses_problem_direction_and_feasibility(
    caplog,
) -> None:
    from saealib import InequalityConstraint

    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(2,)),
        PopulationAttribute(name="g", dtype=np.float64, shape=(0,)),
        PopulationAttribute(name="cv", dtype=np.float64, shape=()),
    ]
    arc = Archive(attrs, init_capacity=10)
    rows = (
        ([0.0, 0.0], [1.0, 1.0], [], 0.0),
        ([1.0, 1.0], [10.0, 9.0], [], 0.0),
        ([2.0, 2.0], [9.0, 10.0], [], 0.0),
    )
    for x, f, g, cv in rows:
        arc.add(x=np.asarray(x), f=np.asarray(f), g=np.asarray(g), cv=cv)
    maximizing = SimpleNamespace(
        problem=Problem(
            lambda x: np.array([x[0], x[1]]),
            dim=DIM,
            n_obj=2,
            direction=np.array([1.0, 1.0]),
            lb=[-5.0] * DIM,
            ub=[5.0] * DIM,
        ),
        n_obj=2,
        comparator=object(),
        population=Population(attrs, init_capacity=5),
        archive=arc,
        pareto_archive=_make_pareto_archive(),
        fe=3,
        gen=1,
    )
    with caplog.at_level(logging.INFO, logger="saealib.callback"):
        logging_generation(GenerationStartEvent(ctx=maximizing))
    assert "Front1 size: 2" in caplog.text

    constraint = InequalityConstraint(lambda x: float(x[0] - 0.5))
    constrained_archive = Archive(
        [
            PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
            PopulationAttribute(name="f", dtype=np.float64, shape=(2,)),
            PopulationAttribute(name="g", dtype=np.float64, shape=(1,)),
            PopulationAttribute(name="cv", dtype=np.float64, shape=()),
        ],
        init_capacity=5,
    )
    constrained_archive.add(
        x=np.zeros(DIM), f=np.array([0.0, 0.0]), g=np.array([1.0]), cv=1.0
    )
    constrained_archive.add(
        x=np.ones(DIM), f=np.array([5.0, 5.0]), g=np.array([0.0]), cv=0.0
    )
    constrained = SimpleNamespace(
        problem=Problem(
            lambda x: np.array([np.sum(x**2), np.sum((x - 2.0) ** 2)]),
            dim=DIM,
            n_obj=2,
            direction=np.array([-1.0, -1.0]),
            lb=[-5.0] * DIM,
            ub=[5.0] * DIM,
            constraints=[constraint],
        ),
        n_obj=2,
        comparator=object(),
        population=Population(attrs, init_capacity=5),
        archive=constrained_archive,
        pareto_archive=_make_pareto_archive(),
        fe=3,
        gen=1,
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="saealib.callback"):
        logging_generation(GenerationStartEvent(ctx=constrained))
    assert "Front1 size: 1" in caplog.text
    assert "f[0]=[5, 5]" in caplog.text
    assert "f[1]=[5, 5]" in caplog.text


def test_logging_handlers_skip_archives_with_no_in_bounds_rows(
    caplog, monkeypatch
) -> None:
    import saealib.population._population as population_module
    from saealib.callback import logging_generation as log_generation
    from saealib.callback import logging_generation_hv as log_hv

    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(2,)),
        PopulationAttribute(name="g", dtype=np.float64, shape=(0,)),
        PopulationAttribute(name="cv", dtype=np.float64, shape=()),
    ]
    arc = Archive(attrs, init_capacity=4)
    arc.add(
        x=np.zeros(DIM),
        f=np.array([1.0, 1.0]),
        g=np.empty(0),
        cv=0.0,
    )
    problem = Problem(
        lambda x: np.array([x[0], x[1]]),
        dim=DIM,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-5.0] * DIM,
        ub=[5.0] * DIM,
    )
    ctx = SimpleNamespace(
        problem=problem,
        n_obj=2,
        comparator=object(),
        population=Population(attrs, init_capacity=4),
        archive=arc,
        pareto_archive=_make_pareto_archive(),
        fe=1,
        gen=1,
    )
    monkeypatch.setattr(
        population_module,
        "_in_bounds_rows",
        lambda archive: np.zeros(len(archive), bool),
    )
    with caplog.at_level(logging.INFO, logger="saealib.callback"):
        log_generation(GenerationStartEvent(ctx=ctx))
    assert "n/a" in caplog.text
    caplog.clear()
    handler = log_hv(np.array([2.0, 2.0]))
    with caplog.at_level(logging.INFO, logger="saealib.callback"):
        handler(GenerationStartEvent(ctx=ctx))
    assert caplog.text == ""


def test_logging_generation_hv_converts_maximisation_front_and_reference(
    caplog, monkeypatch
) -> None:
    from saealib.callback import logging_generation_hv as log_hv

    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(2,)),
        PopulationAttribute(name="g", dtype=np.float64, shape=(0,)),
        PopulationAttribute(name="cv", dtype=np.float64, shape=()),
    ]
    arc = Archive(attrs, init_capacity=4)
    for x, f in (([0.0, 0.0], [0.0, 1.0]), ([1.0, 0.0], [1.0, 0.0])):
        arc.add(
            x=np.asarray(x),
            f=np.asarray(f),
            g=np.empty(0),
            cv=0.0,
        )
    problem = Problem(
        lambda x: np.array([x[0], x[1]]),
        dim=DIM,
        n_obj=2,
        direction=np.array([1.0, 1.0]),
        lb=[-5.0] * DIM,
        ub=[5.0] * DIM,
    )
    ctx = SimpleNamespace(
        problem=problem,
        n_obj=2,
        comparator=object(),
        population=Population(attrs, init_capacity=4),
        archive=arc,
        pareto_archive=_make_pareto_archive(),
        fe=2,
        gen=1,
    )
    seen: list[tuple[np.ndarray, np.ndarray]] = []

    def fake_hypervolume(front, reference):
        seen.append((np.array(front, copy=True), np.array(reference, copy=True)))
        return 0.75

    monkeypatch.setattr("saealib.callback._handlers.hypervolume", fake_hypervolume)
    handler = log_hv(np.array([-1.0, -1.0]))
    with caplog.at_level(logging.INFO, logger="saealib.callback"):
        handler(GenerationStartEvent(ctx=ctx))
    assert len(seen) == 1
    front, reference = seen[0]
    np.testing.assert_array_equal(front, [[0.0, -1.0], [-1.0, 0.0]])
    np.testing.assert_array_equal(reference, [1.0, 1.0])
    assert "HV: 0.75" in caplog.text


def _two_objective_ctx() -> SimpleNamespace:
    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(DIM,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(2,)),
        PopulationAttribute(name="g", dtype=np.float64, shape=(0,)),
        PopulationAttribute(name="cv", dtype=np.float64, shape=()),
    ]
    arc = Archive(attrs, init_capacity=4)
    arc.add(
        x=np.zeros(DIM),
        f=np.array([1.0, 2.0]),
        g=np.empty(0),
        cv=0.0,
    )
    problem = Problem(
        lambda x: np.array([x[0], x[1]]),
        dim=DIM,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-5.0] * DIM,
        ub=[5.0] * DIM,
    )
    return SimpleNamespace(
        problem=problem,
        n_obj=2,
        comparator=object(),
        population=Population(attrs, init_capacity=4),
        archive=arc,
        pareto_archive=_make_pareto_archive(),
        fe=1,
        gen=1,
    )


@pytest.mark.parametrize("kind", ("generation", "hv"))
def test_logging_handlers_do_not_hide_selection_errors(
    caplog, monkeypatch, kind: str
) -> None:
    from saealib.callback import logging_generation as log_generation
    from saealib.callback import logging_generation_hv as log_hv

    ctx = _two_objective_ctx()

    def fail(*args, **kwargs):
        del args, kwargs
        raise ValidationError("selection failed")

    monkeypatch.setattr(
        "saealib.callback._handlers._default_front_indices",
        fail,
    )
    handler = (
        log_generation
        if kind == "generation"
        else log_hv(np.array([2.0, 2.0], dtype=float))
    )
    with (
        caplog.at_level(logging.INFO, logger="saealib.callback"),
        pytest.raises(ValidationError, match="selection failed"),
    ):
        handler(GenerationStartEvent(ctx=ctx))


def test_logging_generation_does_not_hide_single_objective_selection_errors(
    caplog, monkeypatch
) -> None:
    ctx = _make_ctx()

    def fail(*args, **kwargs):
        del args, kwargs
        raise ValidationError("selection failed")

    monkeypatch.setattr("saealib.callback._handlers._selection_indices", fail)
    with (
        caplog.at_level(logging.INFO, logger="saealib.callback"),
        pytest.raises(ValidationError, match="selection failed"),
    ):
        logging_generation(GenerationStartEvent(ctx=ctx))


@pytest.mark.parametrize(
    "reference",
    (
        np.array(1.0),
        np.array([1.0]),
        np.array([1.0, 2.0, 3.0]),
        np.array([[1.0, 2.0]]),
    ),
)
def test_logging_generation_hv_refuses_a_reference_point_of_another_shape(
    caplog, reference: np.ndarray
) -> None:
    from saealib.callback import logging_generation_hv as log_hv

    ctx = _two_objective_ctx()
    handler = log_hv(reference)
    with (
        caplog.at_level(logging.INFO, logger="saealib.callback"),
        pytest.raises(ValidationError) as raised,
    ):
        handler(GenerationStartEvent(ctx=ctx))
    message = str(raised.value)
    assert str(reference.shape) in message
    assert "(2,)" in message


@pytest.mark.parametrize(
    "reference",
    [200.0, np.array(200.0)],
    ids=["scalar", "zero-dimensional-array"],
)
def test_logging_generation_hv_accepts_one_objective_scalar_reference(
    caplog, reference
) -> None:
    from saealib.callback import logging_generation_hv as log_hv

    ctx = _make_ctx(archive=_make_archive())
    handler = log_hv(reference)
    with caplog.at_level(logging.INFO, logger="saealib.callback"):
        handler(GenerationStartEvent(ctx=ctx))
    assert "HV:" in caplog.text


def test_logging_generation_hv_does_nothing_when_info_logging_is_disabled(
    caplog, monkeypatch
) -> None:
    from saealib.callback import logging_generation_hv as log_hv

    ctx = _two_objective_ctx()
    spy = MagicMock()
    monkeypatch.setattr("saealib.callback._handlers.hypervolume", spy)
    handler = log_hv(np.array([1.0, 2.0, 3.0]))
    with caplog.at_level(logging.WARNING, logger="saealib.callback"):
        handler(GenerationStartEvent(ctx=ctx))
    spy.assert_not_called()
