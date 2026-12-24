"""Creation, inspection, and the public surface of a prepared runtime."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict, deque
from typing import Any

import numpy as np
import pytest
from _support.component_doubles import SHARED_DEFAULT, _DefaultMode
from _support.run_copies import run_copy

from saealib import (
    IndividualBasedStrategy,
    RandomInitializer,
    Runtime,
    max_gen,
)
from saealib.callback import GenerationStartEvent, logging_generation
from saealib.component import Component
from saealib.component.config import _CONSTRUCTION_KEY
from saealib.component.parameters import runtime_parameters
from saealib.diagnostics import Severity
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ConfigurationError
from saealib.execution import Runtime as ExecutionRuntime
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import (
    Optimizer,
    Proposal,
)
from saealib.execution.islands import Islands
from saealib.problem import Problem


def _problem(func: Any = None, dim: int = 2) -> Problem:
    objective = (
        (lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)))
        if func is None
        else func
    )
    return Problem(
        func=objective,
        dim=dim,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0] * dim,
        ub=[5.0] * dim,
    )


def _configured(problem: Problem, **options: Any) -> Optimizer:
    defaults: dict[str, Any] = {
        "strategy": IndividualBasedStrategy(0.4),
        "initializer": RandomInitializer(4, 2),
        "termination": max_gen(2),
    }
    defaults.update(options)
    return Optimizer(problem, **defaults)


def _snapshot(states: list[Any]) -> list[tuple[Any, ...]]:
    return [
        (
            state.fe,
            state.gen,
            len(state.archive),
            state.archive.get_array("f")[: len(state.archive)].tolist(),
        )
        for state in states
    ]


class _RefusesCopy(RandomInitializer):
    def __deepcopy__(self, memo: Any) -> Any:
        del memo
        raise RuntimeError("cannot copy this component")


class _UncopyableEvaluator(SerialEvaluator):
    def __deepcopy__(self, memo: Any) -> Any:
        del memo
        raise RuntimeError("cannot copy this evaluator")


class _ProblemArgumentHolder(Component):
    def __init__(self, other: Any) -> None:
        del other
        self.label = "holder"


@runtime_parameters("n")
class _ModeDefaultHolder(Component):
    def __init__(self, n: int = 0, marker: Any = _DefaultMode.DEFAULT) -> None:
        self.n = n
        self.marker = marker
        self.is_default = marker is _DefaultMode.DEFAULT


@runtime_parameters("n")
class _ReduceDefaultHolder(Component):
    def __init__(self, n: int = 0, marker: Any = SHARED_DEFAULT) -> None:
        self.n = n
        self.marker = marker
        self.is_default = marker is SHARED_DEFAULT


class _StrategyLessRoot(Optimizer):
    _required_children = ()

    def __init__(self, child: Optimizer, problem: Problem) -> None:
        super().__init__(strategy=None, initializer=None, termination=max_gen(5))
        self.child = child
        self._requested_problem = problem

    def initialize(self, population, archive, pareto_archive, *, progress, limit):
        del archive, pareto_archive, progress, limit
        return Proposal(candidates=population.empty_like())

    def propose(self, population, archive, pareto_archive, *, progress, limit):
        del archive, pareto_archive, progress, limit
        self.child.step_once()
        return Proposal(candidates=population.empty_like())

    def apply_results(
        self, results, population, archive, pareto_archive, *, progress
    ) -> None:
        del results, population, archive, pareto_archive, progress

    def should_stop(self, observation: Any) -> bool:
        del observation
        return self.child.observation.finish_reason is not None


def test_two_runs_with_the_same_seed_agree_and_leave_the_optimizer_unchanged() -> None:
    problem = _problem()
    strategy = IndividualBasedStrategy(0.4)
    initializer = RandomInitializer(4, 2)
    termination = max_gen(2)
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=initializer,
        termination=termination,
    )

    before = dict(vars(strategy))

    def observations() -> list[tuple[Any, ...]]:
        with optimizer.create_runtime(seed=7) as runtime:
            return _snapshot(list(runtime.iterate()))

    first = observations()
    second = observations()

    after = vars(strategy)
    assert after.keys() == before.keys()
    assert all(after[name] is before[name] for name in before)
    assert first == second
    assert optimizer.strategy is strategy
    assert optimizer.initializer is initializer
    assert optimizer.termination is termination
    assert optimizer.comparator is None
    with pytest.raises(ConfigurationError) as refused:
        optimizer.pending.x = 1
    assert refused.value.code == "component_unbound"


def test_create_runtime_evaluates_nothing_before_the_first_step() -> None:
    calls: list[int] = []

    def objective(x: Any) -> float:
        calls.append(1)
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    optimizer = _configured(_problem(objective))
    with optimizer.create_runtime(seed=3) as runtime:
        assert calls == []
        runtime.step()
        assert calls


def test_public_runtime_exposes_only_the_documented_operations() -> None:
    assert Runtime is ExecutionRuntime
    optimizer = _configured(_problem())
    with optimizer.create_runtime(seed=1) as runtime:
        assert {name for name in dir(runtime) if not name.startswith("_")} == {
            "add_controller",
            "callbacks",
            "close",
            "histories",
            "iterate",
            "optimizer",
            "request",
            "result",
            "run",
            "step",
        }
        for name in ("trace", "namespace", "failed_trial_results"):
            assert not hasattr(runtime, name)
        with pytest.raises(AttributeError):
            setattr(runtime, "new_attribute", 1)


def test_generation_logging_starts_registered_and_is_removable_through_callbacks() -> (
    None
):
    optimizer = _configured(_problem())
    runtime = optimizer.create_runtime(seed=1)
    try:
        assert logging_generation in runtime.callbacks.handlers[GenerationStartEvent]
        runtime.callbacks.unregister(GenerationStartEvent, logging_generation)
        assert (
            logging_generation not in runtime.callbacks.handlers[GenerationStartEvent]
        )
    finally:
        runtime.close()


def test_a_missing_problem_is_refused_and_reported_by_inspection() -> None:
    optimizer = Optimizer(strategy=IndividualBasedStrategy(0.1))

    with pytest.raises(ConfigurationError, match="problem"):
        optimizer.create_runtime()

    errors = optimizer.validate()
    assert any("problem" in issue for issue in errors)
    diagnostics = [
        item for item in optimizer.diagnose() if item.severity is Severity.ERROR
    ]
    assert diagnostics
    assert "problem" in diagnostics[0].message
    assert str(diagnostics[0].path) == ""
    with pytest.raises(ConfigurationError, match="problem"):
        optimizer.describe()


def test_an_omitted_evaluator_runs_evaluation_on_the_calling_thread() -> None:
    threads: list[int] = []
    caller = threading.get_ident()

    def objective(x: Any) -> float:
        threads.append(threading.get_ident())
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    optimizer = _configured(_problem(objective))
    with optimizer.create_runtime(seed=1) as runtime:
        runtime.run()
    assert threads
    assert set(threads) == {caller}


def test_history_channels_default_to_outermost_summary_and_empty_records_nothing() -> (
    None
):
    optimizer = _configured(_problem())

    with optimizer.create_runtime(seed=1) as runtime:
        runtime.run()
        history = runtime._runtime.optimization.history
        assert history is not None
        assert history.enabled == frozenset({"summary"})
        values = history.get("summary", "fe")
        assert isinstance(values, np.ndarray)
        assert values.size > 0

    with optimizer.create_runtime(seed=1, history_channels=()) as runtime:
        runtime.run()
        history = runtime._runtime.optimization.history
        assert history is None
        assert runtime.histories == ()


def test_runtime_optimizer_assignment_names_both_remedies_and_pending_write_works() -> (
    None
):
    optimizer = _configured(_problem())
    with optimizer.create_runtime(seed=1) as runtime:
        with pytest.raises(ConfigurationError) as refused:
            runtime.optimizer.strategy = IndividualBasedStrategy(0.2)
        message = str(refused.value)
        assert "runtime.optimizer.pending.strategy = ..." in message
        assert "runtime.request(ReplaceComponent(" in message

        replacement = max_gen(1)
        runtime.optimizer.pending.termination = replacement
        runtime.step()
        assert runtime.optimizer.termination is run_copy(runtime, replacement)

    assert optimizer.strategy is not None
    assert optimizer.strategy.algorithm is None


def test_inspection_methods_report_filled_defaults_without_changing_the_optimizer() -> (
    None
):
    optimizer = Optimizer(_problem(dim=3))

    errors = optimizer.validate()
    diagnostics = optimizer.diagnose()
    rows = optimizer.describe()

    assert errors == []
    selected = {
        str(item.path)
        for item in diagnostics
        if item.severity is Severity.INFO and item.code == "component_binding_selected"
    }
    expected = {
        "comparator",
        "initializer",
        "strategy",
        "strategy.algorithm",
        "strategy.surrogate_manager",
        "strategy.acquisition",
        "strategy.evaluation_planner",
        "strategy.feedback_builder",
        "termination",
    }
    assert selected == expected
    assert expected <= {row["position"] for row in rows}
    assert all({"position", "class", "parent"} <= set(row) for row in rows)

    assert optimizer.strategy is None
    assert optimizer.initializer is None
    assert optimizer.termination is None
    assert optimizer.comparator is None
    assert tuple(getattr(optimizer, "_default_component_provenance", ())) == ()


def test_an_uncopyable_component_is_refused_with_its_position_and_reason() -> None:
    initializer = _RefusesCopy(4, 2)
    optimizer = _configured(_problem(), initializer=initializer)

    with pytest.raises(ConfigurationError) as refused:
        optimizer.create_runtime(seed=1)
    message = str(refused.value)
    assert "initializer" in message
    assert "cannot copy this component" in message

    errors = optimizer.validate()
    assert any(
        "initializer" in issue and "cannot copy this component" in issue
        for issue in errors
    )
    diagnostics = [
        item for item in optimizer.diagnose() if item.severity is Severity.ERROR
    ]
    assert diagnostics
    assert str(diagnostics[0].path) == "initializer"
    with pytest.raises(ConfigurationError, match="cannot copy this component"):
        optimizer.describe()
    assert optimizer.initializer is initializer


def test_validate_and_diagnose_report_a_refused_fill_at_its_position() -> None:
    problem = _problem()
    inner = Optimizer(
        problem,
        strategy=IndividualBasedStrategy(0.4),
        initializer=RandomInitializer(4, 2),
    )
    outer = Islands([inner])
    outer._requested_problem = problem

    errors = outer.validate()
    assert any("islands[0]" in issue and "termination" in issue for issue in errors)
    diagnostics = [item for item in outer.diagnose() if item.severity is Severity.ERROR]
    assert diagnostics
    assert str(diagnostics[0].path) == "islands[0]"
    with pytest.raises(ConfigurationError):
        outer.describe()


def test_reachable_problems_are_shared_through_keys_deques_and_records() -> None:
    key_problem = _problem()
    deque_problem = _problem()
    record_problem = _problem()
    optimizer = _configured(_problem())
    setattr(optimizer, "by_key", {key_problem: "value"})
    setattr(optimizer, "in_deque", deque([deque_problem]))
    setattr(optimizer, "holder", _ProblemArgumentHolder(record_problem))

    with optimizer.create_runtime(seed=1) as runtime:
        assert next(iter(getattr(runtime.optimizer, "by_key"))) is key_problem
        assert getattr(runtime.optimizer, "in_deque")[0] is deque_problem
        record = vars(getattr(runtime.optimizer, "holder"))[_CONSTRUCTION_KEY]
        assert record.arguments[0].value is record_problem


def test_reachable_problems_are_shared_through_container_subclasses_and_storage() -> (
    None
):
    class MappingStore(dict):
        __slots__ = ("__dict__", "slot_problem")

    class ListStore(list):
        pass

    class SetStore(set):
        pass

    ordered_problem = _problem()
    mapping_problem = _problem()
    attribute_problem = _problem()
    slot_problem = _problem()
    list_problem = _problem()
    set_problem = _problem()
    optimizer = _configured(_problem())
    mapping = MappingStore(entry=mapping_problem)
    setattr(mapping, "attribute_problem", attribute_problem)
    setattr(mapping, "slot_problem", slot_problem)
    setattr(optimizer, "ordered", OrderedDict([("entry", ordered_problem)]))
    setattr(optimizer, "mapping", mapping)
    setattr(optimizer, "items", ListStore([list_problem]))
    setattr(optimizer, "members", SetStore([set_problem]))

    with optimizer.create_runtime(seed=1) as runtime:
        copied = runtime.optimizer
        assert getattr(copied, "ordered")["entry"] is ordered_problem
        copied_mapping = getattr(copied, "mapping")
        assert copied_mapping["entry"] is mapping_problem
        assert getattr(copied_mapping, "attribute_problem") is attribute_problem
        assert getattr(copied_mapping, "slot_problem") is slot_problem
        assert getattr(copied, "items")[0] is list_problem
        assert next(iter(getattr(copied, "members"))) is set_problem


def test_an_uncopyable_component_in_a_container_is_refused_with_its_position() -> None:
    optimizer = _configured(_problem())
    setattr(optimizer, "extras", deque([_RefusesCopy(4, 2)]))

    with pytest.raises(ConfigurationError) as refused:
        optimizer.create_runtime(seed=1)
    message = str(refused.value)
    assert "extras[0]" in message
    assert "cannot copy this component" in message


def test_container_subclass_uncopyable_keeps_attribute_position() -> None:
    class MappingStore(dict):
        pass

    optimizer = _configured(_problem())
    refused = _RefusesCopy(4, 2)
    store = MappingStore(entry=refused)
    setattr(store, "attribute_problem", refused)
    setattr(optimizer, "mapping", store)

    with pytest.raises(ConfigurationError) as raised:
        optimizer.create_runtime(seed=1)
    assert "mapping.attribute_problem" in str(raised.value)


def test_generation_logging_without_a_comparator_logs_a_root_without_a_strategy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    problem = _problem()
    child = _configured(problem)
    root = _StrategyLessRoot(child, problem)

    with (
        caplog.at_level(logging.INFO, logger="saealib.callback.handlers"),
        root.create_runtime(seed=1) as runtime,
    ):
        runtime.run()

    records = [
        record
        for record in caplog.records
        if record.name == "saealib.callback.handlers"
    ]
    assert any(
        "Generation" in record.getMessage() and "fe:" in record.getMessage()
        for record in records
    )


def test_generation_logging_without_a_comparator_logs_islands(
    caplog: pytest.LogCaptureFixture,
) -> None:
    problem = _problem()
    first = _configured(problem.derive())
    second = _configured(problem.derive())
    root = Islands([first, second])
    root._requested_problem = problem

    with (
        caplog.at_level(logging.INFO, logger="saealib.callback.handlers"),
        root.create_runtime(seed=1) as runtime,
    ):
        runtime.run()

    records = [
        record
        for record in caplog.records
        if record.name == "saealib.callback.handlers"
    ]
    assert any(
        "Generation" in record.getMessage() and "fe:" in record.getMessage()
        for record in records
    )


def test_leaving_a_with_block_closes_the_run() -> None:
    optimizer = _configured(_problem())
    with optimizer.create_runtime(seed=1) as runtime:
        assert runtime.step() is not None
    with pytest.raises(ConfigurationError) as refused:
        runtime.step()
    assert refused.value.code == "runtime_closed"


def test_an_evaluator_held_as_an_attribute_is_shared_by_runtime_and_inspection() -> (
    None
):
    evaluator = _UncopyableEvaluator()
    optimizer = _configured(_problem())
    setattr(optimizer, "evaluator_attr", evaluator)

    assert optimizer.validate(evaluator=evaluator) == []
    assert not [
        item
        for item in optimizer.diagnose(evaluator=evaluator)
        if item.severity is Severity.ERROR
    ]
    with optimizer.create_runtime(seed=1, evaluator=evaluator) as runtime:
        assert getattr(runtime.optimizer, "evaluator_attr") is evaluator
        assert runtime._runtime.evaluator is evaluator


def test_assignment_refusal_advice_runs_for_the_root_and_a_descendant() -> None:
    optimizer = _configured(_problem())
    with optimizer.create_runtime(seed=1) as runtime:
        with pytest.raises(ConfigurationError) as refused:
            runtime.optimizer.termination = max_gen(1)
        message = str(refused.value)
        assert "runtime.optimizer.pending.termination = ..." in message
        assert "runtime.request(ReplaceComponent('termination', ...))" in message
        assert "SetParameter(''" not in message
        assert "ReplaceComponent(''" not in message
        assert "ReplaceComponent(Position.root()" not in message

    root_replacement = max_gen(1)
    with optimizer.create_runtime(seed=1) as runtime:
        runtime.optimizer.pending.termination = root_replacement
        runtime.step()
        root_replacement = run_copy(runtime, root_replacement)
        assert runtime.optimizer.termination is root_replacement
    with optimizer.create_runtime(seed=1) as runtime:
        runtime.request(ReplaceComponent("termination", root_replacement))
        runtime.step()
        root_replacement = run_copy(runtime, root_replacement)
        assert runtime.optimizer.termination is root_replacement

    with optimizer.create_runtime(seed=1) as runtime:
        with pytest.raises(ConfigurationError) as refused_seed:
            runtime.optimizer.seed = 5
        seed_message = str(refused_seed.value)
        assert "Position.root()" in seed_message
        assert "SetParameter(''" not in seed_message
        assert "ReplaceComponent(''" not in seed_message
        assert "ReplaceComponent(Position.root()" not in seed_message

    with optimizer.create_runtime(seed=1) as runtime:
        with pytest.raises(ConfigurationError) as refused_descendant:
            runtime.optimizer.termination.value = 99
        descendant_message = str(refused_descendant.value)
        assert (
            "runtime.request(SetParameter('termination', 'value', ...))"
            in descendant_message
        )
        assert "ReplaceComponent('termination.value'" not in descendant_message
    with optimizer.create_runtime(seed=1) as runtime:
        runtime.request(SetParameter("termination", "value", 1))
        runtime.step()
        assert runtime.optimizer.termination.value == 1


@pytest.mark.parametrize(
    "holder_type, default",
    [
        (_ModeDefaultHolder, _DefaultMode.DEFAULT),
        (_ReduceDefaultHolder, SHARED_DEFAULT),
    ],
)
def test_runtime_copy_and_rebuilds_keep_an_enum_or_reduce_default(
    holder_type: type[Component], default: Any
) -> None:
    optimizer = _configured(_problem(), termination=max_gen(4))
    holder = holder_type()
    setattr(optimizer, "holder", holder)

    with optimizer.create_runtime(seed=1) as runtime:
        for value in (0, 1, 2):
            if value:
                runtime.request(SetParameter("holder", "n", value))
            runtime.step()
            current = getattr(runtime.optimizer, "holder")
            assert current.n == value
            assert current.marker is default
            assert current.is_default is True


def test_a_fitted_estimator_default_is_not_shared_by_the_run() -> None:
    from sklearn.linear_model import LinearRegression

    class _EstimatorHolder(Component):
        def __init__(self, model: Any = LinearRegression()) -> None:
            self.model = model

    holder = _EstimatorHolder()
    x = np.arange(8.0).reshape(-1, 1)
    y = x**2
    holder.model.fit(x, y)
    before = holder.model.predict(x[-1:]).copy()
    optimizer = _configured(_problem())
    setattr(optimizer, "holder", holder)

    with optimizer.create_runtime(seed=1) as runtime:
        copied = getattr(runtime.optimizer, "holder")
        assert copied.model is not holder.model
        copied.model.fit(x, y * 3.0)
        np.testing.assert_array_equal(holder.model.predict(x[-1:]), before)
