"""Acceptance checks for component authoring and rollback."""

from __future__ import annotations

import contextlib
import sys
import tracemalloc
import types
import warnings
from collections import Counter, OrderedDict, defaultdict, deque
from typing import Any, ClassVar, cast

import numpy as np
import pytest
from _support.composite_optimizers import RelayOptimizer, replace_observed_row
from _support.problems import branch_sphere_problem, sphere_problem_bounded_by_five
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import GA_OPERATOR_FIELDS, baseline_ga
from _support.strategy_nodes import CallbackStrategy

from saealib import (
    Diagnostic,
    Optimizer,
    Problem,
    ReplaceComponent,
    SetParameter,
    Severity,
    max_fe,
    max_gen,
    maximize,
    minimize,
    standalone,
)
from saealib.acquisition import (
    Composite,
    CORSDistance,
    MeanPrediction,
    PointwiseAcquisition,
)
from saealib.algorithm import GA, PSO
from saealib.comparator import SingleObjective
from saealib.component import (
    Component,
    register_role,
    roles_of,
)
from saealib.component.roles import ParameterSpec, Role, RoleMethod
from saealib.core import Position, RoleCallEvent
from saealib.crossover import SBX
from saealib.exceptions import ConfigurationError
from saealib.execution.preparation import preparation_diagnostics, validate_preparation
from saealib.execution.step_status import StepStatus
from saealib.initializer import (
    LHS,
    Random,
)
from saealib.mutation import Polynomial
from saealib.parent_selection import (
    Sequential,
    Tournament,
)
from saealib.population import Population, PopulationAttribute
from saealib.strategy import (
    Direct,
    GenerationBased,
    IndividualBased,
    OptimizationStrategy,
    PreSelection,
    Proposal,
)
from saealib.surrogate import (
    RBF,
    PredictedQuantity,
    RegressionSurrogate,
    SurrogatePrediction,
)
from saealib.surrogate.manager import Global
from saealib.surrogate.rbf_kernel import Gaussian
from saealib.survivor_selection import Truncation


def _problem() -> Problem:
    return Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )


class _Box:
    def __init__(self, value: int = 0) -> None:
        self.value = value


class _CountingBox:
    copies = 0

    def __init__(self, value: int = 0) -> None:
        self.value = value

    def __deepcopy__(self, memo: Any) -> _CountingBox:
        del memo
        type(self).copies += 1
        return type(self)(self.value)


class _BadBox:
    def __init__(self) -> None:
        self.value = 0

    def __deepcopy__(self, memo: Any) -> _BadBox:
        del memo
        raise TypeError("this attribute cannot be copied")


class _MyList(list):
    pass


class _SnapStrategy(OptimizationStrategy):
    reads = ()

    def __init__(self, box: _Box) -> None:
        self.box = box
        self.boxes = [_Box()]
        self.values = _MyList([1])
        self.mapping = OrderedDict(a=1)
        self.queue = deque([1])
        self.array = np.array([1.0])
        self.alias = self.values
        self.array_alias = self.array

    def propose(
        self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
    ) -> Proposal:
        del population, archive, comparator
        self.box.value += 1
        self.boxes[0].value += 1
        self.values.append(2)
        self.mapping["a"] = 2
        self.queue.append(2)
        self.array[0] = 3.0
        raise RuntimeError("snapshot failed")

    def apply_results(
        self, results: Any, population: Any, archive: Any, *, comparator: Any = None
    ) -> Any:
        del results, archive, comparator
        return population


class _NestedChild(Component):
    reads = ()

    def __init__(self) -> None:
        self.box = _Box()
        self.items = _MyList()


class _NestedStrategy(OptimizationStrategy):
    reads = ()

    def __init__(self) -> None:
        self.child = _NestedChild()

    def propose(
        self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
    ) -> Proposal:
        del population, archive, limit, comparator
        self.child.box.value += 1
        self.child.items.append(1)
        raise RuntimeError("nested failed")

    def apply_results(
        self, results: Any, population: Any, archive: Any, *, comparator: Any = None
    ) -> Any:
        del results, archive, comparator
        return population


def test_failed_boundary_restores_objects_slots_collections_and_aliases() -> None:
    strategy = _SnapStrategy(_Box())
    with (
        pytest.raises(RuntimeError, match="snapshot failed"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.box.value == 0
    assert strategy.boxes[0].value == 0
    assert list(strategy.values) == [1]
    assert strategy.values is strategy.alias
    assert strategy.mapping == {"a": 1}
    assert list(strategy.queue) == [1]
    assert strategy.array.tolist() == [1.0]
    assert strategy.array is strategy.array_alias


def test_failed_outer_boundary_restores_nested_component_state() -> None:
    strategy = _NestedStrategy()
    child = strategy.child
    with (
        pytest.raises(RuntimeError, match="nested failed"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert child.box.value == 0
    assert list(child.items) == []


def test_a_pure_call_does_not_copy_an_ordinary_attribute() -> None:
    class Pure(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.box = _CountingBox(1)

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Proposal:
            del population, archive, limit, comparator
            assert self.box.value == 1
            return Proposal(candidates=cast(Population, object()))

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    _CountingBox.copies = 0
    strategy = Pure()
    with standalone(strategy, problem=_problem()):
        strategy.propose(None, None, limit=None)
    assert _CountingBox.copies == 0


def test_an_uncopyable_attribute_is_named_when_a_failed_call_changes_it() -> None:
    class Bad(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.bad = _BadBox()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Proposal:
            del population, archive, limit, comparator
            self.bad.value += 1
            raise RuntimeError("boom")

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = Bad()
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert raised.value.code == "uncopyable_attribute"
    assert "bad" in str(raised.value)
    assert strategy.bad.value == 0


def test_a_noncopyable_attribute_is_checked_only_when_a_failed_call_restores_it() -> (
    None
):
    import threading

    class Delayed(OptimizationStrategy):
        reads = ()
        phase = 0

        def __init__(self) -> None:
            self.value = 0

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            phase = type(self).phase
            type(self).phase += 1
            if phase == 0:
                self.lock = threading.Lock()
                self.value = 1
                return Proposal(candidates=cast(Population, object()))
            if phase == 1:
                self.value = 2
                raise RuntimeError("first failure")
            self.lock = threading.Lock()
            raise RuntimeError("second failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = Delayed()
    with standalone(strategy, problem=_problem()):
        strategy.propose(None, None, limit=None)
        lock = strategy.lock
        with pytest.raises(RuntimeError, match="first failure"):
            strategy.propose(None, None, limit=None)
        assert strategy.value == 1
        assert strategy.lock is lock
        with pytest.raises(ConfigurationError) as raised:
            strategy.propose(None, None, limit=None)
        assert raised.value.code == "uncopyable_attribute"
        assert "lock" in str(raised.value)
        assert strategy.lock is lock


def test_progress_reads_are_enforced_inside_component_methods() -> None:
    class Undeclared(OptimizationStrategy):
        reads = ()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Proposal:
            del population, archive, limit, comparator
            self.last = self.progress.step
            return Proposal(candidates=cast(Population, object()))

        def apply_results(
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> Any:
            del results, archive, comparator
            return population

    strategy = Undeclared()
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert raised.value.code == "undeclared_access"
    declared = type(
        "Declared",
        (Undeclared,),
        {
            "reads": (
                "progress.step",
                "progress.fe",
                "progress.gen",
                "progress.decision_count",
                "progress.max_fe",
                "progress.ratio",
            ),
            "propose": lambda self, population, archive, *, limit, comparator=None: (
                (
                    self.progress.step,
                    self.progress.fe,
                    self.progress.gen,
                    self.progress.decision_count,
                    self.progress.max_fe,
                    self.progress.ratio,
                ),
                Proposal(candidates=cast(Population, object())),
            )[1],
        },
    )()
    with standalone(
        declared, problem=_problem(), step=1, fe=2, gen=1, decision_count=1, max_fe=10
    ):
        declared.propose(None, None, limit=None)


def test_dynamic_declaration_property_reads_self_problem_at_a_commit_point(
    checked_runtime: Any,
) -> None:
    class DynamicMutation(Polynomial):
        requires_uncertainty = False

        @property
        def reads(self) -> tuple[str, ...]:
            return ("progress.max_fe",) if self.problem.dim == 2 else ()

    problem = _problem()
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            algorithm=GA(
                SBX(prob=0.9, eta=15),
                Polynomial(eta=20),
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=Random(4, 4),
        termination=max_fe(10),
    )
    with checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.algorithm.mutation", DynamicMutation(eta=20))
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert type(runtime.optimizer.strategy.algorithm.mutation) is DynamicMutation


def test_rebuild_warning_names_reset_attributes_and_retained_state(
    checked_runtime: Any,
) -> None:
    problem = _problem()
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            algorithm=GA(
                SBX(prob=0.9, eta=15),
                Polynomial(eta=20),
                Tournament(2),
                Truncation(),
            )
        ),
        initializer=Random(4, 4),
        termination=max_gen(2),
        shared={"kept": 5},
    )
    with checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime:
        runtime.step()
        with pytest.warns(RuntimeWarning, match="rebuilt it and reset") as caught:
            runtime.request(SetParameter("strategy", "n_offspring", 2))
        runtime.step()
    message = str(caught[0].message)
    for name in ("n_offspring", "shared.kept", "archives.main", "archives.pareto"):
        assert name in message


def test_optional_role_parameters_are_dropped_for_positional_callers() -> None:
    class Fitter(Component):
        def fit(self, data: Any, mode: Any = None, scale: Any = None) -> Any:
            return data, mode, scale

    role = Role(
        name="fitter",
        methods=(
            RoleMethod(
                name="fit",
                parameters=(
                    ParameterSpec("data"),
                    ParameterSpec("mode", default=None),
                    ParameterSpec("scale", default=None),
                ),
                returns="data",
            ),
        ),
    )
    register_role(Fitter, role)

    class Override(Fitter):
        def fit(  # ty: ignore[incompatible-method-override]
            self, data: Any, scale: Any = None
        ) -> Any:
            return data, scale

    assert roles_of(Override) == (role,)
    assert Override().fit(3, "mode", "scale") == (3, "scale")
    assert Override().fit(3, mode="mode", scale="scale") == (3, "scale")
    assert Override().fit(3, scale="scale") == (3, "scale")


def test_unknown_role_arguments_are_refused() -> None:
    class Fitter(Component):
        def fit(self, data: Any, mode: Any = None) -> Any:
            return data, mode

    role = Role(
        name="fitter",
        methods=(
            RoleMethod(
                name="fit",
                parameters=(
                    ParameterSpec("data"),
                    ParameterSpec("mode", default=None),
                ),
                returns="data",
            ),
        ),
    )
    register_role(Fitter, role)

    with pytest.raises(ConfigurationError) as raised:

        class Extra(Fitter):
            def fit(self, data: Any, mode: Any = None, typo: Any = None) -> Any:
                return data, mode, typo

    assert raised.value.code == "role_signature_mismatch"


def test_optional_role_argument_is_visible_to_role_call_events(
    checked_runtime: Any,
) -> None:
    seen: list[RoleCallEvent] = []

    class NoComparator(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.marker = 0

        def propose(  # ty: ignore[incompatible-method-override]
            self, population: Any, archive: Any, *, limit: Any
        ) -> Proposal:
            del archive, limit
            return Proposal(candidates=population.empty_like())

        def apply_results(  # ty: ignore[incompatible-method-override]
            self, results: Any, population: Any, archive: Any
        ) -> Any:
            del results, archive
            return population

    problem = sphere_problem_bounded_by_five()
    optimizer = Optimizer(
        problem,
        strategy=NoComparator(),
        initializer=LHS(2, 2),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime:
        runtime.callbacks.register(RoleCallEvent, seen.append)
        runtime.run()
    propose = [
        event
        for event in seen
        if event.role == "strategy"
        and event.method == "propose"
        and event.phase == "before"
    ]
    assert propose
    assert "comparator" in propose[0].inputs


def test_accepts_and_quantities_validation_cover_class_and_instance_values() -> None:
    class BaseAcq(PointwiseAcquisition):
        accepts = ("objective",)
        requires_uncertainty = False

        def compute_reference(self, archive: Any, rng: Any = None) -> Any:
            return None

        def score(self, prediction: Any, reference: Any = None, rng: Any = None) -> Any:
            return prediction.value[:, 0]

    class Good(PointwiseAcquisition):
        quantities = ("objective",)
        accepts = cast(Any, {"objective": ("objective",)})

        requires_uncertainty = False

        def compute_reference(self, archive: Any, rng: Any = None) -> Any:
            return None

        def score(self, prediction: Any, reference: Any = None, rng: Any = None) -> Any:
            return prediction.value[:, 0]

    with pytest.raises(ConfigurationError):

        class EmptyTupleRequirement(PointwiseAcquisition):
            accepts = ()
            requires_uncertainty = ("objective",)

            compute_reference = _method("compute_reference")
            score = _method("score")

    with pytest.raises(ConfigurationError):

        class InheritedMappingMismatch(Good):
            quantities = ("objective", "constraint")

    with pytest.raises(ConfigurationError):

        class UnknownRequirementQuantity(BaseAcq):
            requires_uncertainty = cast(Any, {"typo": True})

    with pytest.raises(ConfigurationError):
        setattr(Good, "quantities", "objective")

    with pytest.raises(ConfigurationError):
        Good().quantities = ()

    with pytest.raises(ConfigurationError):

        class InstanceAssignedChannel(BaseAcq):
            def __init__(self) -> None:
                self.channel = "value"

        InstanceAssignedChannel()

    class MappingAcq(PointwiseAcquisition):
        quantities = ("objective", "constraint")
        accepts = cast(
            Any,
            {
                "objective": ("objective",),
                "constraint": ("constraint",),
            },
        )
        requires_uncertainty = cast(
            Any,
            {
                "objective": True,
                "constraint": False,
            },
        )

        compute_reference = _method("compute_reference")
        score = _method("score")

    composite = Composite({"constraint": MappingAcq()}, lambda scores: scores[0])
    assert composite.requires_uncertainty is True


def _method(name: str) -> Any:
    if name == "compute_reference":
        return lambda self, archive, rng=None: None
    return lambda self, prediction, reference=None, rng=None: prediction.value[:, 0]


def test_population_change_declarations_are_validated_at_preparation() -> None:
    problem = _problem()

    class BadAccept(PSO):
        accepts_population_change = "no"

    class BadHook(PSO):
        def on_population_change(self, population: Any) -> None:
            del population

    for algorithm in (BadAccept(), BadHook()):
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=Random(2, 2),
            termination=max_gen(1),
        )
        _, diagnostics = preparation_diagnostics(optimizer, problem)
        codes = [
            item.code
            for item in diagnostics
            if item.code == "invalid_population_change_declaration"
        ]
        assert codes
        assert validate_preparation(optimizer, problem)


def test_tell_and_apply_results_must_return_the_next_population(
    checked_runtime: Any,
) -> None:
    problem = _problem()
    attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,), default=0.0),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]
    population = Population(attrs, init_capacity=4)
    population.extend(
        {
            "x": np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [-0.5, -0.5]]),
            "f": np.array([[0.0], [0.5], [2.0], [0.5]]),
            "g": np.empty((4, 0)),
            "cv": np.zeros(4),
        }
    )
    offspring = population.empty_like(capacity=4)
    offspring.extend(
        {
            "x": np.array([[0.2, 0.2], [0.4, 0.4], [0.6, 0.6], [0.8, 0.8]]),
            "f": np.array([[0.1], [0.2], [0.3], [0.4]]),
            "g": np.empty((4, 0)),
            "cv": np.zeros(4),
        }
    )
    assigner = CallbackStrategy()
    with standalone(assigner, problem=problem):
        assigner.propose(population, None, limit=None)
        assigner.propose(offspring, None, limit=None)
    algorithm = GA(
        SBX(prob=0.9, eta=15),
        Polynomial(eta=20),
        Sequential(),
        Truncation(),
    )
    before = population.extract(slice(None))
    comparator = SingleObjective()
    with standalone(algorithm, problem=problem):
        next_population = algorithm.tell(
            population, offspring, None, comparator=comparator
        )
    assert isinstance(next_population, Population)
    assert len(next_population) == len(population)
    for name in population.schema:
        np.testing.assert_array_equal(
            population.get_array(name)[: len(population)],
            before.get_array(name)[: len(population)],
        )

    class ReturnsNone(OptimizationStrategy):
        reads = ()

        def propose(
            self, population: Any, archive: Any, *, limit: Any, comparator: Any = None
        ) -> Proposal:
            del archive, limit, comparator
            candidates = population.empty_like(capacity=1)
            candidates.extend({"x": np.zeros((1, 2))})
            return Proposal(candidates=candidates)

        def apply_results(  # ty: ignore[incompatible-method-override]
            self, results: Any, population: Any, archive: Any, *, comparator: Any = None
        ) -> None:
            del results, population, archive, comparator
            return None

    optimizer = Optimizer(
        problem,
        strategy=ReturnsNone(),
        initializer=Random(2, 2),
        termination=max_gen(2),
    )
    with (
        pytest.raises(ConfigurationError) as raised,
        checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime,
    ):
        runtime.step()
        runtime.step()
    assert raised.value.code == "population_not_returned"


def test_population_change_hook_runs_and_missing_hook_warns_with_attr_name(
    checked_runtime: Any,
) -> None:
    problem = branch_sphere_problem()
    base = baseline_ga(problem)
    fields = {name: getattr(base, name) for name in GA_OPERATOR_FIELDS}

    class HookGA(GA):
        def __init__(self) -> None:
            super().__init__(**fields)
            self.changes: list[tuple[int, int]] = []
            self.seen = 0

        def ask(
            self, population: Any, archive: Any, *, n_offspring: Any, comparator: Any
        ) -> Any:
            self.seen += 1
            return super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

        def on_population_change(
            self, population: Any, removed: Any, added: Any
        ) -> None:
            del population
            self.changes.append((len(removed), len(added)))

    class WarningGA(GA):
        def __init__(self) -> None:
            super().__init__(**fields)
            self.accepts_population_change = True

        def ask(
            self, population: Any, archive: Any, *, n_offspring: Any, comparator: Any
        ) -> Any:
            self.seen = getattr(self, "seen", 0) + 1
            return super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

    def run(algorithm: GA) -> tuple[Any, list[warnings.WarningMessage]]:
        child = Optimizer(
            problem.derive(),
            strategy=Direct(1, algorithm=algorithm),
            initializer=Random(2, 2),
            termination=max_gen(4),
        )

        def action(target: Optimizer, step: int) -> None:
            if step != 3:
                return
            replace_observed_row(target, x=[0.55, 0.66], f=[4.0])

        root = RelayOptimizer(child, action=action, problem=problem)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with checked_runtime(
                root, seed=1, evaluator=ScriptedEvaluator()
            ) as runtime:
                for _ in range(4):
                    runtime.step()
                algorithms = [runtime.optimizer.child.strategy.algorithm]
        return algorithms[0], caught

    hook = HookGA()
    ran, _ = run(hook)
    assert ran.changes == [(1, 1)]
    warned, caught = run(WarningGA())
    assert warned.seen == 2
    messages = [str(item.message) for item in caught]
    assert any("keeps running state 'seen'" in message for message in messages)


@pytest.mark.parametrize(
    ("mode", "warns"),
    (
        ("different_content", True),
        ("same_content", False),
        ("same_object", False),
    ),
)
def test_population_change_compares_readonly_arrays_by_content_and_identity(
    checked_runtime: Any, mode: str, warns: bool
) -> None:
    class SharedArray:
        __slots__ = ("values",)

        def __init__(self, values: np.ndarray) -> None:
            self.values = values

        def __deepcopy__(self, memo: Any) -> SharedArray:
            del memo
            return self

    problem = branch_sphere_problem()
    base = baseline_ga(problem)
    fields = {name: getattr(base, name) for name in GA_OPERATOR_FIELDS}
    backing = np.array([0.0, 1.0])
    initial_values = backing.view()
    initial_values.setflags(write=False)
    target_values = np.array([2.0, 3.0] if mode == "different_content" else [0.0, 1.0])
    target_values.setflags(write=False)
    initial = SharedArray(initial_values)
    target = initial if mode == "same_object" else SharedArray(target_values)

    class SwappingGA(GA):
        def __init__(self) -> None:
            super().__init__(**fields)
            self.running = initial

        def ask(
            self, population: Any, archive: Any, *, n_offspring: Any, comparator: Any
        ) -> Any:
            if self.running is initial:
                self.running = target
            return super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=SwappingGA()),
        initializer=Random(2, 2),
        termination=max_gen(4),
    )

    def action(target_optimizer: Optimizer, step: int) -> None:
        if step != 3:
            return
        replace_observed_row(target_optimizer, x=[0.55, 0.66], f=[4.0])

    root = RelayOptimizer(child, action=action, problem=problem)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
            if mode == "same_object":
                backing[0] = 9.0
            for _ in range(4):
                runtime.step()
    messages = [str(item.message) for item in caught]
    warned = any("keeps running state 'running'" in message for message in messages)
    assert warned is warns


def _array_swap_change_warning(
    checked_runtime: Any, initial: np.ndarray, target: np.ndarray
) -> list[str]:
    problem = branch_sphere_problem()
    base = baseline_ga(problem)
    fields = {name: getattr(base, name) for name in GA_OPERATOR_FIELDS}
    swapped = [False]

    class SwappingGA(GA):
        def __init__(self) -> None:
            super().__init__(**fields)
            self.running = initial

        def ask(
            self, population: Any, archive: Any, *, n_offspring: Any, comparator: Any
        ) -> Any:
            if not swapped[0]:
                swapped[0] = True
                self.running = target
            return super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=SwappingGA()),
        initializer=Random(2, 2),
        termination=max_gen(4),
    )

    def action(target_optimizer: Optimizer, step: int) -> None:
        if step != 3:
            return
        replace_observed_row(target_optimizer, x=[0.55, 0.66], f=[4.0])

    root = RelayOptimizer(child, action=action, problem=problem)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
            for _ in range(4):
                runtime.step()
    return [str(item.message) for item in caught]


@pytest.mark.parametrize(
    ("mode", "warns"),
    (("different_content", True), ("same_content", False)),
)
def test_population_change_compares_writable_arrays_by_content(
    checked_runtime: Any, mode: str, warns: bool
) -> None:
    initial = np.array([0.0, 1.0])
    target = np.array([2.0, 3.0] if mode == "different_content" else [0.0, 1.0])
    messages = _array_swap_change_warning(checked_runtime, initial, target)
    warned = any("keeps running state 'running'" in message for message in messages)
    assert warned is warns


@pytest.mark.parametrize("writable", (True, False))
def test_population_change_warns_for_datetime64_array_state(
    checked_runtime: Any, writable: bool
) -> None:
    initial = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[ns]")
    target = np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[ns]")
    if not writable:
        initial.setflags(write=False)
        target.setflags(write=False)
    messages = _array_swap_change_warning(checked_runtime, initial, target)
    matching = [
        message for message in messages if "keeps running state 'running'" in message
    ]
    assert len(matching) == 1


def test_finished_run_rejects_repeated_ids_and_refreshes_returned_bounds(
    checked_runtime: Any,
) -> None:
    problem = _problem()

    class Duplicate(OptimizationStrategy):
        reads = ()

        def propose(self, population, archive, *, limit, comparator=None):
            del archive, limit, comparator
            candidates = population.empty_like(capacity=1)
            candidates.extend({"x": np.zeros((1, 2))})
            return Proposal(candidates=candidates)

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population.extract([0, 0])

    optimizer = Optimizer(
        problem,
        strategy=Duplicate(),
        initializer=Random(2, 2),
        termination=max_gen(1),
    )
    with (
        pytest.raises(ConfigurationError) as raised,
        checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime,
    ):
        runtime.step()
        runtime.step()
    assert raised.value.code == "duplicate_population_ids"

    class StaleBounds(OptimizationStrategy):
        reads = ()

        def propose(self, population, archive, *, limit, comparator=None):
            del archive, limit, comparator
            candidates = population.empty_like(capacity=1)
            candidates.extend({"x": np.zeros((1, 2))})
            return Proposal(candidates=candidates)

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            next_population = population.extract(
                np.arange(len(population), dtype=np.intp)
            )
            flags = next_population.get_array("in_bounds").copy()
            flags[:] = False
            next_population.update_array("in_bounds", flags)
            return next_population

    optimizer = Optimizer(
        problem,
        strategy=StaleBounds(),
        initializer=Random(2, 2),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=1, on_rejection="stop") as runtime:
        runtime.step()
        runtime.step()
        assert bool(runtime.result().population.get_array("in_bounds").all())


def test_secondary_declared_quantity_is_checked_and_missing_quantity_refused() -> None:
    class TwoQuantities(PointwiseAcquisition):
        quantities = ("objective", "value")
        accepts = cast(
            Any,
            {
                "objective": ("objective",),
                "value": ("objective",),
            },
        )
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            return None

        def score(self, prediction, reference=None, rng=None):
            return prediction.quantities["value"].value[:, 0]

    prediction = SurrogatePrediction(
        {
            "objective": PredictedQuantity(np.array([[1.0], [2.0]]), kind="objective"),
            "value": PredictedQuantity(np.array([[99.0], [98.0]]), kind="score"),
        }
    )
    archive = _ArchiveStub()
    acquisition = TwoQuantities()
    with (
        standalone(acquisition, decision_count=0),
        pytest.raises(ConfigurationError) as raised,
    ):
        acquisition.evaluate(np.zeros((2, 1)), prediction, archive)
    assert raised.value.code == "prediction_kind_mismatch"
    missing = SurrogatePrediction.objective(np.array([[1.0], [2.0]]))
    acquisition = TwoQuantities()
    with (
        standalone(acquisition, decision_count=0),
        pytest.raises(ConfigurationError) as raised,
    ):
        acquisition.evaluate(np.zeros((2, 1)), missing, archive)
    assert raised.value.code == "missing_acquisition_quantity"


class _ArchiveStub:
    def get_array(self, name: str) -> np.ndarray:
        return np.zeros((1, 1))


class _CountingArray(np.ndarray):
    copies = 0

    def copy(self, *args: Any, **kwargs: Any) -> Any:
        type(self).copies += 1
        return super().copy(*args, **kwargs)


def test_snapshot_restores_order_generator_new_state_and_skips_pure_array_copy() -> (
    None
):
    class Leak(OptimizationStrategy):
        reads = ()

        def __init__(self, fail: bool = True) -> None:
            self.fail = fail
            self.mapping = OrderedDict(a=1, b=2)
            self.box = _Box()
            self.generator = np.random.default_rng(42)
            self.array = np.asarray([1.0, 2.0]).view(_CountingArray)

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            if not self.fail:
                return Proposal(candidates=cast(Population, object()))
            self.mapping.move_to_end("a")
            setattr(self.box, "extra", 3)
            self.generator.random()
            raise RuntimeError("leak")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = Leak()
    with (
        pytest.raises(RuntimeError, match="leak"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert list(strategy.mapping) == ["a", "b"]
    assert not hasattr(strategy.box, "extra")
    expected = np.random.default_rng(42).random()
    assert strategy.generator.random() == expected

    _CountingArray.copies = 0
    pure = Leak(fail=False)
    pure.array = np.asarray([1.0, 2.0]).view(_CountingArray)
    with standalone(pure, problem=_problem()):
        pure.propose(None, None, limit=None)
    assert _CountingArray.copies == 0


def test_caught_nested_role_failure_restores_only_the_inner_call() -> None:
    class Child(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.x = 0
            self.calls = 0

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.x += 1
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("child failed")
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    class Parent(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.child = Child()

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.child.propose(None, None, limit=None)
            with pytest.raises(RuntimeError, match="child failed"):
                self.child.propose(None, None, limit=None)
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    parent = Parent()
    with standalone(parent, problem=_problem()):
        parent.propose(None, None, limit=None)
    assert parent.child.x == 1
    assert parent.child.calls == 1


def test_progress_reads_through_helpers_are_enforced() -> None:
    def read_fe(progress: Any) -> int:
        return progress.fe

    class Helper(OptimizationStrategy):
        reads = ()

        def propose(self, population, archive, *, limit, comparator=None):
            self.value = read_fe(self.progress)
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = Helper()
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(strategy, problem=_problem(), fe=9),
    ):
        strategy.propose(None, None, limit=None)
    assert raised.value.code == "undeclared_access"


def test_missing_write_and_broken_dynamic_declaration_are_reported() -> None:
    class WriteOnly(OptimizationStrategy):
        reads = ("shared.x",)
        writes = ()

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            if False:
                self.shared["x"] = 1
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=WriteOnly(),
        initializer=Random(1, 1),
        termination=max_gen(1),
        shared={"x": 0},
    )
    _, diagnostics = preparation_diagnostics(optimizer, _problem())
    messages = [
        item.message
        for item in diagnostics
        if item.code == "missing_access_declaration"
    ]
    assert any("assigns 'shared.x'" in message for message in messages)

    class BrokenReads(OptimizationStrategy):
        @property
        def reads(self):
            raise AttributeError("missing problem")

        def propose(self, population, archive, *, limit, comparator=None):
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=BrokenReads(),
        initializer=Random(1, 1),
        termination=max_gen(1),
    )
    _, diagnostics = preparation_diagnostics(optimizer, _problem())
    assert any(
        item.code == "unknown_declared_value" and "cannot be read" in item.message
        for item in diagnostics
    )


def test_standalone_refuses_missing_return_and_changed_input() -> None:
    attrs = [
        PopulationAttribute("id", np.int64, (), default=0),
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,), default=0.0),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]

    def population() -> Population:
        result = Population(attrs, init_capacity=1)
        result.extend(
            {
                "x": np.zeros((1, 2)),
                "f": np.zeros((1, 1)),
                "g": np.empty((1, 0)),
                "cv": np.zeros(1),
            }
        )
        return result

    class ReturnsNone(OptimizationStrategy):
        reads = ()

        def propose(self, population, archive, *, limit, comparator=None):
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return None

    class ClearsInput(OptimizationStrategy):
        reads = ()

        def propose(self, population, archive, *, limit, comparator=None):
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            population.clear()
            return population

    strategy = ReturnsNone()
    with (
        standalone(strategy, problem=_problem()),
        pytest.raises(ConfigurationError) as raised,
    ):
        strategy.apply_results(None, population(), None)
    assert raised.value.code == "population_not_returned"
    assert "returned None instead" in str(raised.value)

    input_population = population()
    strategy = ClearsInput()
    with standalone(strategy, problem=_problem()):
        next_population = strategy.apply_results(None, input_population, None)
    assert len(input_population) == 1
    assert isinstance(next_population, Population)
    assert len(next_population) == 0


def test_a_lock_assigned_during_a_successful_call_is_kept() -> None:
    import threading

    class AddsLock(OptimizationStrategy):
        reads = ()

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.lock = threading.Lock()
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = AddsLock()
    with standalone(strategy, problem=_problem()):
        strategy.propose(None, None, limit=None)
    assert isinstance(strategy.lock, type(threading.Lock()))


def test_a_failed_standalone_call_restores_a_changed_input_population() -> None:
    attrs = [
        PopulationAttribute("id", np.int64, (), default=0),
        PopulationAttribute("x", np.float64, (2,)),
    ]
    population = Population(attrs, init_capacity=1)
    population.extend({"x": np.zeros((1, 2))})

    class MutatesThenFails(OptimizationStrategy):
        reads = ()

        def propose(self, population, archive, *, limit, comparator=None):
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            population.clear()
            raise RuntimeError("failed after mutation")

    strategy = MutatesThenFails()
    with (
        standalone(strategy, problem=_problem()),
        pytest.raises(RuntimeError, match="failed after mutation"),
    ):
        strategy.apply_results(None, population, None)
    assert len(population) == 1


def test_a_dynamic_declaration_property_is_evaluated_once_per_component() -> None:
    class Dynamic(OptimizationStrategy):
        calls = 0

        def __init__(self) -> None:
            self.marker = 0

        @property
        def reads(self):
            type(self).calls += 1
            return ("progress.step",) if self.problem.dim == 2 else ()

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.step_seen = self.progress.step
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = Dynamic()
    problem = _problem()
    for _ in range(3):
        with standalone(strategy, problem=problem):
            strategy.propose(None, None, limit=None)
    assert Dynamic.calls == 1


def test_island_migration_refuses_accepts_population_change_false_before_run(
    checked_runtime: Any,
) -> None:
    class Closed(PSO):
        accepts_population_change = False

    base = _problem()
    islands = [
        Optimizer(
            base.derive(),
            strategy=Direct(algorithm=Closed()),
            initializer=Random(2, 2),
            termination=max_gen(1),
        )
        for _ in range(2)
    ]
    from saealib import Islands

    root = Islands(islands, migration_interval=1, problem=base)
    with (
        pytest.raises(ConfigurationError) as raised,
        checked_runtime(root, seed=1),
    ):
        pass
    assert raised.value.code == "optimization_takes_no_rows"


def test_pure_predict_and_score_do_not_snapshot_or_copy_component_state() -> None:
    class CountingList(list):
        iterations = 0

        def __iter__(self):
            type(self).iterations += 1
            return super().__iter__()

    class PureSurrogate(RegressionSurrogate):
        provides_uncertainty = False
        default_transform: ClassVar = {"x": None}

        def __init__(self) -> None:
            self.box = _CountingBox(1)
            self.items = CountingList([1, 2])

        def fit(self, train_x, train_y) -> None:
            raise AssertionError("fit is not part of this check")

        def predict(self, test_x):
            assert self.box.value == 1
            assert list.copy(self.items) == [1, 2]
            return SurrogatePrediction.objective(np.zeros((len(test_x), 1)))

    class PureAcquisition(PointwiseAcquisition):
        accepts = ("objective",)
        requires_uncertainty = False

        def __init__(self) -> None:
            self.box = _CountingBox(1)
            self.items = CountingList([1, 2])

        def compute_reference(self, archive, rng=None):
            del archive, rng
            return None

        def score(self, prediction, reference=None, rng=None):
            del reference, rng
            assert self.box.value == 1
            assert list.copy(self.items) == [1, 2]
            return prediction.value[:, 0]

    surrogate = PureSurrogate()
    _CountingBox.copies = 0
    CountingList.iterations = 0
    with standalone(surrogate, problem=_problem()):
        prediction = surrogate.predict(np.zeros((2, 2)))
    assert prediction.value.shape == (2, 1)
    assert _CountingBox.copies == 0
    assert CountingList.iterations == 0

    acquisition = PureAcquisition()
    _CountingBox.copies = 0
    CountingList.iterations = 0
    with standalone(acquisition, problem=_problem(), decision_count=0):
        scores = acquisition.evaluate(
            np.zeros((2, 2)),
            SurrogatePrediction.objective(np.array([[1.0], [2.0]])),
            _ArchiveStub(),
        )
    np.testing.assert_array_equal(scores.scores, [1.0, 2.0])
    assert _CountingBox.copies == 0


def test_failed_call_rolls_back_self_copying_namespace_and_array_attributes() -> None:
    import array
    import types

    class SelfCopy:
        def __init__(self) -> None:
            self.value = 0

        def __deepcopy__(self, memo):
            del memo
            return self

    class Mutates(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.identity = SelfCopy()
            self.space = types.SimpleNamespace(value=0)
            self.values = array.array("d", [1.0, 2.0])

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.identity.value += 1
            self.space.value += 1
            self.values[0] = 9.0
            raise RuntimeError("uncopyable state failed")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = Mutates()
    identity = strategy.identity
    space = strategy.space
    values = strategy.values
    with (
        pytest.raises(RuntimeError, match="uncopyable state failed"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.identity is identity
    assert identity.value == 0
    assert strategy.space is space
    assert space.value == 0
    assert strategy.values is values
    assert list(values) == [1.0, 2.0]


def test_a_lock_assigned_before_a_failure_is_named_and_removed() -> None:
    import threading

    class AddsLockThenFails(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.changed = 0

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.lock = threading.Lock()
            self.changed = 1
            raise RuntimeError("failed after lock")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = AddsLockThenFails()
    with (
        pytest.raises(ConfigurationError) as raised,
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert raised.value.code == "uncopyable_attribute"
    assert "lock" in str(raised.value)
    assert not hasattr(strategy, "lock")
    assert strategy.changed == 0


def test_caught_nested_uncopyable_failure_is_named_and_restored() -> None:
    class BadChild(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.bad = _BadBox()

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.bad.value += 1
            raise RuntimeError("child failed")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    class Parent(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.child = BadChild()
            self.caught = None

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            try:
                self.child.propose(None, None, limit=None)
            except ConfigurationError as error:
                self.caught = error
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = Parent()
    with standalone(strategy, problem=_problem()):
        strategy.propose(None, None, limit=None)
    assert strategy.caught is not None
    assert strategy.caught.code == "uncopyable_attribute"
    assert "bad" in str(strategy.caught)
    assert strategy.child.bad.value == 0


def test_nested_boundaries_reuse_unchanged_state_backups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child_values = np.arange(200_000, dtype=np.float64)
    parent_values = np.arange(100_000, dtype=np.float64)
    sizes: list[int] = []
    copied: list[int] = []
    tracked: dict[int, np.ndarray] = {}
    original_array = np.array

    def tracking_array(value: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("copy") is True and tracked.get(id(value)) is value:
            copied.append(int(value.nbytes))
        return original_array(value, *args, **kwargs)

    monkeypatch.setattr(np, "array", tracking_array)

    class Child(OptimizationStrategy):
        reads = ()

        def __init__(self, values: np.ndarray, fail: bool = False) -> None:
            self.fail = fail
            self.values = values

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            sizes.append(sum(copied))
            if self.fail:
                raise RuntimeError("child failed")
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    class Parent(OptimizationStrategy):
        reads = ()

        def __init__(self, child: Any, values: np.ndarray) -> None:
            self.child = child
            self.values = values

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            sizes.append(sum(copied))
            self.child.propose(None, None, limit=None)
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = Parent(Child(child_values), parent_values)
    tracked.update({id(child_values): child_values, id(parent_values): parent_values})
    with standalone(strategy, problem=_problem()):
        strategy.propose(None, None, limit=None)
    outer_size, nested_size = sizes
    total_bytes = child_values.nbytes + parent_values.nbytes
    assert outer_size >= total_bytes // 2
    assert nested_size - outer_size < child_values.nbytes // 2

    sizes.clear()
    copied.clear()

    class ChangingParent(Parent):
        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            sizes.append(sum(copied))
            self.child.values[0] = 5.0
            self.child.fail = True
            with pytest.raises(RuntimeError, match="child failed"):
                self.child.propose(None, None, limit=None)
            assert self.child.values[0] == 5.0
            return Proposal(candidates=cast(Population, object()))

    changed = ChangingParent(Child(child_values.copy()), parent_values.copy())
    tracked.clear()
    tracked.update(
        {
            id(changed.child.values): changed.child.values,
            id(changed.values): changed.values,
        }
    )
    with standalone(changed, problem=_problem()):
        changed.propose(None, None, limit=None)
    changed_outer, changed_nested = sizes
    assert changed_nested - changed_outer >= child_values.nbytes // 2
    assert changed.child.values[0] == 5.0


def test_one_boundary_probes_a_shared_attribute_object_once() -> None:
    class Aliased(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            box = _CountingBox(1)
            self.box = box
            self.alias = box
            self.changed = 0

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.box.value += 1
            self.changed += 1
            raise RuntimeError("probe failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = Aliased()
    _CountingBox.copies = 0
    with (
        pytest.raises(RuntimeError, match="probe failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert strategy.changed == 0
    assert strategy.box.value == 1
    assert _CountingBox.copies == 1


def test_shared_containers_are_walked_once_per_snapshot_not_per_holder() -> None:
    class Counted:
        inspections = 0

        def __init__(self, value: int) -> None:
            self.value = value

        def __getattribute__(self, name: str) -> Any:
            if name == "__dict__":
                type(self).inspections += 1
            return object.__getattribute__(self, name)

    table = [Counted(index) for index in range(20)]
    state: dict[str, Any] = {"table": table}
    for holder in range(5):
        state[f"holder{holder}"] = table
    strategy = CallbackStrategy(state=state)
    Counted.inspections = 0
    with standalone(strategy, problem=_problem()):
        strategy.propose(None, None, limit=None)
    assert Counted.inspections <= 2 * len(table)


def test_boundaries_skip_generator_probes_and_readonly_array_copies() -> None:
    frozen_values = np.arange(200_000, dtype=np.float64)
    frozen_values.setflags(write=False)
    sizes: list[int] = []
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:

        class Reader(OptimizationStrategy):
            reads = ()

            def __init__(self, frozen: np.ndarray, *, fail: bool = False) -> None:
                self.generator = np.random.default_rng(42)
                self.frozen = frozen
                self.box = _CountingBox(1)
                self.fail = fail

            def propose(self, population, archive, *, limit, comparator=None):
                del population, archive, limit, comparator
                sizes.append(tracemalloc.get_traced_memory()[0])
                assert self.box.value == 1
                if self.fail:
                    raise RuntimeError("readonly failure")
                return Proposal(candidates=cast(Population, object()))

            def apply_results(self, results, population, archive, *, comparator=None):
                return population

        for fail in (False, True):
            sizes.clear()
            strategy = Reader(frozen_values, fail=fail)
            _CountingBox.copies = 0
            before = tracemalloc.get_traced_memory()[0]
            with standalone(strategy, problem=_problem()):
                if fail:
                    with pytest.raises(RuntimeError, match="readonly failure"):
                        strategy.propose(None, None, limit=None)
                else:
                    strategy.propose(None, None, limit=None)
            (during,) = sizes
            assert during - before < frozen_values.nbytes // 2
            assert _CountingBox.copies == 0
    finally:
        if not was_tracing:
            tracemalloc.stop()


def _simple_ga(cls: type = GA) -> GA:
    return cls(
        SBX(prob=0.9, eta=15),
        Polynomial(eta=20),
        Tournament(2),
        Truncation(),
    )


def test_prepared_runtime_keeps_readonly_arrays_readonly(checked_runtime: Any) -> None:
    frozen = np.arange(200_000, dtype=np.float64)
    frozen.setflags(write=False)
    algorithm = _simple_ga()
    algorithm.frozen = frozen
    algorithm.frozen_pair = (frozen, frozen)
    optimizer = Optimizer(
        _problem(),
        strategy=Direct(algorithm=algorithm),
        initializer=LHS(4, 4),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        copied = runtime.optimizer.strategy.algorithm.frozen
        assert copied is not frozen
        assert copied.flags.writeable is False
        assert runtime.optimizer.strategy.algorithm.frozen_pair[0] is copied
    assert frozen.flags.writeable is False


@pytest.mark.parametrize(
    "kind", ("gb", "ib", "ps", "optimizer", "acquisition", "write")
)
def test_builtin_access_declarations_remain_with_subclass_additions(
    kind: str, checked_runtime: Any
) -> None:
    problem = _problem()
    shared = {"k": 0} if kind == "write" else None
    if kind == "gb":

        class Derived(GenerationBased):
            reads = ("progress.fe",)

        strategy = Derived(0, algorithm=_simple_ga())
        optimizer = Optimizer(
            problem,
            strategy=strategy,
            initializer=Random(2, 2),
            termination=max_gen(2),
        )
    elif kind == "ib":

        class Derived(IndividualBased):
            reads = ("progress.fe",)

        strategy = Derived(
            0.5,
            algorithm=_simple_ga(),
            surrogate_manager=Global(RBF(Gaussian())),
            acquisition=MeanPrediction(),
        )
        optimizer = Optimizer(
            problem,
            strategy=strategy,
            initializer=Random(2, 2),
            termination=max_gen(2),
        )
    elif kind == "ps":

        class Derived(PreSelection):
            reads = ("progress.fe",)

        strategy = Derived(
            2,
            1,
            algorithm=_simple_ga(),
            surrogate_manager=Global(RBF(Gaussian())),
            acquisition=MeanPrediction(),
        )
        optimizer = Optimizer(
            problem,
            strategy=strategy,
            initializer=Random(2, 2),
            termination=max_gen(2),
        )
    elif kind == "optimizer":

        class DerivedOptimizer(Optimizer):
            reads = ("progress.fe",)

        optimizer = DerivedOptimizer(
            problem,
            strategy=Direct(algorithm=_simple_ga()),
            initializer=Random(2, 2),
            termination=max_gen(2),
        )
    elif kind == "acquisition":

        class DerivedAcquisition(CORSDistance):
            reads = ("progress.fe",)

        optimizer = Optimizer(
            problem,
            strategy=IndividualBased(
                0.5,
                algorithm=_simple_ga(),
                surrogate_manager=Global(RBF(Gaussian())),
                acquisition=DerivedAcquisition(),
            ),
            initializer=Random(2, 2),
            termination=max_gen(2),
        )
    else:

        class Writing(IndividualBased):
            writes = ("shared.k",)

            def apply_results(self, results, population, archive, *, comparator=None):
                self.shared["k"] = self.shared["k"] + 1
                return super().apply_results(
                    results, population, archive, comparator=comparator
                )

        optimizer = Optimizer(
            problem,
            strategy=Writing(
                0.5,
                algorithm=_simple_ga(),
                surrogate_manager=Global(RBF(Gaussian())),
                acquisition=MeanPrediction(),
            ),
            initializer=Random(2, 2),
            termination=max_gen(2),
            shared=shared,
        )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.run()


@pytest.mark.parametrize("gen_ctrl", (0, 2))
def test_generation_based_apply_results_uses_the_given_population(
    gen_ctrl: int, checked_runtime: Any
) -> None:
    seen: list[list[int]] = []

    class RecordingGA(GA):
        def tell(self, population, offspring, feedback, *, comparator):
            seen.append(np.asarray(population.get_array("id")).tolist())
            return super().tell(population, offspring, feedback, comparator=comparator)

    class Reducing(GenerationBased):
        def apply_results(self, results, population, archive, *, comparator=None):
            keep = population.extract(np.arange(3))
            self.given = np.asarray(keep.get_array("id")).tolist()
            return super().apply_results(results, keep, archive, comparator=comparator)

    parts: dict[str, Any] = {}
    if gen_ctrl > 0:
        parts = {
            "surrogate_manager": Global(RBF(Gaussian())),
            "acquisition": MeanPrediction(),
        }
    optimizer = Optimizer(
        _problem(),
        strategy=Reducing(gen_ctrl, algorithm=_simple_ga(cls=RecordingGA), **parts),
        initializer=LHS(6, 6),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.run()
        given = runtime.optimizer.strategy.given
    assert len(given) == 3
    assert seen[-1] == given


def test_failed_call_restores_a_held_population() -> None:
    attrs = [
        PopulationAttribute("id", np.int64, (), default=-1),
        PopulationAttribute("x", np.float64, (2,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("g", np.float64, (0,), default=0.0),
        PopulationAttribute("cv", np.float64, (), default=0.0),
    ]

    def row(value: float) -> Population:
        population = Population(attrs, init_capacity=1)
        population.extend(
            {
                "x": np.array([[value, value]]),
                "f": np.array([[value]]),
                "g": np.empty((1, 0)),
                "cv": np.zeros(1),
            }
        )
        return population

    memory = row(1.0)
    extra = row(4.0)

    class HoldsPopulation(OptimizationStrategy):
        reads = ()

        def __init__(self, held: Population, other: Population) -> None:
            self.held = held
            self.other = other

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.held.extend(self.other)
            self.held.update_array("f", self.held.get_array("f")[:2] + 1.0)
            raise RuntimeError("population failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = HoldsPopulation(memory, extra)
    with (
        pytest.raises(RuntimeError, match="population failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert len(strategy.held) == 1
    assert float(strategy.held.get_array("f")[0, 0]) == 1.0
    assert len(strategy.other) == 1


@pytest.mark.parametrize("module_name", ("iot_state", "typesafe", "torchlike_helper"))
def test_failed_call_restores_objects_from_lookalike_module_names(
    module_name: str,
) -> None:
    module = types.ModuleType(module_name)
    exec("class Memo:\n    def __init__(self): self.value = 0", module.__dict__)
    sys.modules[module_name] = module
    try:

        class HoldsMemo(OptimizationStrategy):
            reads = ()

            def __init__(self, memo: Any) -> None:
                self.memo = memo

            def propose(self, population, archive, *, limit, comparator=None):
                del population, archive, limit, comparator
                self.memo.value += 1
                raise RuntimeError("memo failure")

            def apply_results(self, results, population, archive, *, comparator=None):
                return population

        strategy = HoldsMemo(module.Memo())
        with (
            pytest.raises(RuntimeError, match="memo failure"),
            standalone(strategy, problem=_problem()),
        ):
            strategy.propose(None, None, limit=None)
        assert strategy.memo.value == 0
    finally:
        sys.modules.pop(module_name, None)


def test_failed_call_warns_for_excluded_estimator_and_leaves_it_fitted() -> None:
    from sklearn.linear_model import LinearRegression

    initial_x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    initial_y = np.array([0.0, 1.0, 2.0, 3.0])
    failed_x = initial_x
    failed_y = np.array([0.0, -1.0, -2.0, -3.0])
    expected_coef = LinearRegression().fit(failed_x, failed_y).coef_

    class HoldsEstimator(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.model = LinearRegression().fit(initial_x, initial_y)
            self.untouched = LinearRegression().fit(initial_x, initial_y)
            self.changed = 0

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.changed = 1
            self.model.fit(failed_x, failed_y)
            raise RuntimeError("estimator failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = HoldsEstimator()
    initial_coef = strategy.model.coef_.copy()
    with (
        pytest.warns(
            RuntimeWarning,
            match=r"HoldsEstimator\.model \(sklearn\.linear_model",
        ) as caught,
        pytest.raises(RuntimeError, match="estimator failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "HoldsEstimator.model (sklearn.linear_model" in message
    assert "HoldsEstimator.untouched (sklearn.linear_model" in message
    assert "was not restored and may have changed" in message
    assert strategy.changed == 0
    assert hasattr(strategy.model, "coef_")
    np.testing.assert_allclose(strategy.model.coef_, expected_coef)
    assert np.any(strategy.model.coef_ != initial_coef)


def test_calls_do_not_read_excluded_models_before_or_after_a_failure() -> None:
    reads: list[str] = []

    class Payload:
        __slots__ = ("weights",)

        def __init__(self) -> None:
            self.weights = 1

        def __getattribute__(self, name: str) -> Any:
            if name == "weights":
                reads.append(name)
            return object.__getattribute__(self, name)

    class UnreadableModel:
        __slots__ = ("payload",)

        def __init__(self) -> None:
            self.payload = Payload()

    module = types.ModuleType("sklearn.unreadable_model")
    UnreadableModel.__module__ = "sklearn.unreadable_model"
    module.__dict__["UnreadableModel"] = UnreadableModel
    sys.modules["sklearn.unreadable_model"] = module
    try:

        class HoldsModel(OptimizationStrategy):
            reads = ()

            def __init__(self) -> None:
                self.model = UnreadableModel()
                self.fail = False
                self.changed = 0

            def propose(self, population, archive, *, limit, comparator=None):
                del population, archive, limit, comparator
                self.changed = 1
                if self.fail:
                    raise RuntimeError("model failure")
                return Proposal(candidates=cast(Population, object()))

            def apply_results(self, results, population, archive, *, comparator=None):
                del results, archive, comparator
                return population

        strategy = HoldsModel()
        with standalone(strategy, problem=_problem()):
            strategy.propose(None, None, limit=None)
        assert reads == []
        assert strategy.changed == 1

        strategy.fail = True
        with (
            pytest.warns(
                RuntimeWarning,
                match=(
                    r"HoldsModel\.model \(sklearn\.unreadable_model\) "
                    "was not restored and may have changed"
                ),
            ) as caught,
            pytest.raises(RuntimeError, match="model failure"),
            standalone(strategy, problem=_problem()),
        ):
            strategy.propose(None, None, limit=None)
        assert reads == []
        assert len(caught) == 1
    finally:
        sys.modules.pop("sklearn.unreadable_model", None)


def test_nested_failed_call_warns_once_for_changed_excluded_state() -> None:
    from sklearn.linear_model import LinearRegression

    initial_x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    initial_y = np.array([0.0, 1.0, 2.0, 3.0])
    failed_y = np.array([0.0, -1.0, -2.0, -3.0])

    class Child(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.model = LinearRegression().fit(initial_x, initial_y)

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.model.fit(initial_x, failed_y)
            raise RuntimeError("inner failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    class Parent(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.child = Child()

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.child.propose(None, None, limit=None)

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    parent = Parent()
    with (
        pytest.warns(
            RuntimeWarning,
            match=r"Child\.model \(sklearn\.linear_model",
        ) as caught,
        pytest.raises(RuntimeError, match="inner failure"),
        standalone(parent, problem=_problem()),
    ):
        parent.propose(None, None, limit=None)
    assert len(caught) == 1


def test_warning_as_error_preserves_the_original_failure() -> None:
    from sklearn.linear_model import LinearRegression

    initial_x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    initial_y = np.array([0.0, 1.0, 2.0, 3.0])
    failed_y = np.array([0.0, -1.0, -2.0, -3.0])

    class HoldsEstimator(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.model = LinearRegression().fit(initial_x, initial_y)

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.model.fit(initial_x, failed_y)
            raise RuntimeError("estimator failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = HoldsEstimator()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with (
            pytest.raises(RuntimeError, match="estimator failure"),
            standalone(strategy, problem=_problem()),
        ):
            strategy.propose(None, None, limit=None)
    assert hasattr(strategy.model, "coef_")


def test_caught_nested_failure_restores_shared_values() -> None:
    class Child(OptimizationStrategy):
        reads = ()
        writes = ("shared.k",)

        def __init__(self) -> None:
            self.x = 0

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.x += 1
            self.shared["k"] = self.shared["k"] + 1
            raise RuntimeError("inner failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    class Parent(OptimizationStrategy):
        reads = ("shared.k",)

        def __init__(self) -> None:
            self.child = Child()
            self.observed: int | None = None

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            with contextlib.suppress(RuntimeError):
                self.child.propose(None, None, limit=None)
            self.observed = self.shared["k"]
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            return population

    strategy = Parent()
    with standalone(strategy, problem=_problem(), shared={"k": 0}):
        strategy.propose(None, None, limit=None)
    assert strategy.observed == 0
    assert strategy.child.x == 0


def test_create_runtime_warns_missing_access_declaration_before_fe(
    checked_runtime: Any,
) -> None:
    class Undeclared(Direct):
        reads = ()

        def helper(self) -> int:
            return self.progress.gen

    undeclared = Optimizer(
        _problem(),
        strategy=Undeclared(algorithm=_simple_ga()),
        initializer=Random(2, 2),
        termination=max_gen(2),
    )
    with (
        pytest.warns(RuntimeWarning, match="missing_access_declaration") as caught,
        checked_runtime(undeclared, seed=1) as runtime,
    ):
        assert runtime.optimizer.observation.fe == 0
    assert "progress.gen" in str(caught[0].message)


def test_create_runtime_warns_check_problem_warning_before_fe(
    checked_runtime: Any,
) -> None:
    class Advising(Direct):
        def check_problem(self, problem, population_size):
            return (
                *super().check_problem(problem, population_size),
                Diagnostic(
                    severity=Severity.WARNING,
                    code="configuration_advice",
                    message="consider another setting",
                    path=Position.root(),
                ),
            )

    advised = Optimizer(
        _problem(),
        strategy=Advising(algorithm=_simple_ga()),
        initializer=Random(2, 2),
        termination=max_gen(2),
    )
    with (
        pytest.warns(RuntimeWarning, match="configuration_advice") as caught,
        checked_runtime(advised, seed=1) as runtime,
    ):
        runtime.step()
    assert "consider another setting" in str(caught[0].message)


def test_failed_call_restores_dict_subclasses_contents_and_order() -> None:
    class UpdatedDict(dict):
        def update(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            dict.clear(self)
            dict.update(self, {"wrong": 1})

    class HoldsMappings(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.counter = Counter({"crossover": 2, "mutation": 1})
            self.ordered = OrderedDict([("b", 1), ("a", 2)])
            self.defaults = defaultdict(int, [("x", 3), ("y", 4)])
            self.custom = UpdatedDict([("k", 1), ("j", 2)])

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.counter["crossover"] += 1
            self.counter["new"] = 1
            self.ordered.move_to_end("b")
            self.defaults["z"] += 2
            self.custom["extra"] = 3
            self.custom.update({"ignored": 1})
            raise RuntimeError("mapping failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsMappings()
    with (
        pytest.raises(RuntimeError, match="mapping failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert list(strategy.counter.items()) == [("crossover", 2), ("mutation", 1)]
    assert list(strategy.ordered.items()) == [("b", 1), ("a", 2)]
    assert list(strategy.defaults.items()) == [("x", 3), ("y", 4)]
    assert strategy.defaults.default_factory is int
    assert list(strategy.custom.items()) == [("k", 1), ("j", 2)]


def test_failed_call_restores_dict_subclass_that_refuses_clear() -> None:
    class NoClearDict(dict):
        def clear(self) -> None:
            raise RuntimeError("clear refused")

    class HoldsMapping(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.mapping = NoClearDict([("b", 2), ("a", 1)])

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.mapping["c"] = 3
            self.mapping.pop("b")
            self.mapping["b"] = 4
            raise RuntimeError("mapping failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsMapping()
    with (
        pytest.raises(RuntimeError, match="mapping failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert list(strategy.mapping.items()) == [("b", 2), ("a", 1)]


def test_failed_call_preserves_original_error_for_dict_refusing_setitem() -> None:
    class ClearOnlyDict(dict):
        def __setitem__(self, key: Any, value: Any) -> None:
            raise TypeError("setitem refused")

    class UnchangingDict(dict):
        def clear(self) -> None:
            raise TypeError("clear refused")

        def __setitem__(self, key: Any, value: Any) -> None:
            raise TypeError("setitem refused")

        def __delitem__(self, key: Any) -> None:
            raise TypeError("delete refused")

    class HoldsMappings(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.clear_only = ClearOnlyDict({"x": 1})
            self.unchanging = UnchangingDict({"x": 1})

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.clear_only.clear()
            dict.__setitem__(self.unchanging, "y", 2)
            raise RuntimeError("original mapping failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsMappings()
    with (
        pytest.raises(RuntimeError, match="original mapping failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert list(strategy.clear_only.items()) == [("x", 1)]
    assert list(strategy.unchanging.items()) == [("x", 1)]


def test_failed_step_evaluation_restores_counter_and_retries(
    checked_runtime: Any,
) -> None:
    class CountingGA(GA):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.uses: Counter[str] = Counter({"ask": 1})

        def ask(self, population, archive, *, n_offspring, comparator):
            self.uses["ask"] += 1
            return super().ask(
                population, archive, n_offspring=n_offspring, comparator=comparator
            )

    evaluator = ScriptedEvaluator()
    optimizer = Optimizer(
        _problem(),
        strategy=Direct(2, algorithm=_simple_ga(cls=CountingGA)),
        initializer=Random(2, 2),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=1, evaluator=evaluator) as runtime:
        runtime.step()
        uses = runtime.optimizer.strategy.algorithm.uses
        assert uses == Counter({"ask": 1})
        evaluator.fail_submit = RuntimeError("evaluation failed")
        with pytest.raises(RuntimeError, match="evaluation failed"):
            runtime.step()
        assert uses == Counter({"ask": 1})
        assert runtime.step() is StepStatus.ADVANCED
        assert uses["ask"] >= 2


def test_failed_call_warns_for_opaque_torch_model_that_may_have_changed() -> None:
    import torch

    class HoldsTorch(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.model = torch.nn.Linear(2, 1)
            self.changed = 0

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.changed = 1
            optimizer = torch.optim.Adam(self.model.parameters(), lr=0.1)
            loss = (self.model(torch.zeros((2, 2))) ** 2).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            raise RuntimeError("torch failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsTorch()
    before = [parameter.detach().clone() for parameter in strategy.model.parameters()]
    with (
        pytest.warns(RuntimeWarning, match="may have changed") as caught,
        pytest.raises(RuntimeError, match="torch failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    matches = [
        item
        for item in caught
        if "HoldsTorch.model (torch.nn.modules.linear" in str(item.message)
    ]
    assert len(matches) == 1
    assert "may have changed" in str(matches[0].message)
    assert strategy.changed == 0
    assert any(
        not torch.equal(old, parameter)
        for old, parameter in zip(before, strategy.model.parameters(), strict=True)
    )


def test_failed_call_warns_for_each_attribute_sharing_excluded_object() -> None:
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit([[0.0], [1.0]], [0.0, 1.0])

    class Box:
        def __init__(self, value: Any) -> None:
            self.value = value

    class HoldsShared(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.box = Box(model)
            self.other_box = self.box
            self.items = [model]
            self.other_items = self.items

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            raise RuntimeError("shared failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsShared()
    with (
        pytest.warns(
            RuntimeWarning, match="was not restored and may have changed"
        ) as caught,
        pytest.raises(RuntimeError, match="shared failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    messages = [
        str(item.message)
        for item in caught
        if "state held by excluded modules" in str(item.message)
    ]
    assert len(messages) == 1
    for name in ("box", "other_box", "items", "other_items"):
        assert f"HoldsShared.{name} (sklearn.linear_model" in messages[0]


def test_failed_call_warns_for_models_held_by_container_subclass_attributes() -> None:
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit([[0.0], [1.0]], [0.0, 1.0])

    class ModelList(list):
        model: Any

    class ModelDict(dict):
        model: Any

    class ModelSet(set):
        model: Any

    class ModelDeque(deque):
        model: Any

    class HoldsContainers(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.items = ModelList([1])
            self.items.model = model
            self.mapping = ModelDict(a=1)
            self.mapping.model = model
            self.unique = ModelSet({1})
            self.unique.model = model
            self.queue = ModelDeque([1])
            self.queue.model = model

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            model.fit([[0.0], [1.0]], [1.0, 0.0])
            raise RuntimeError("container model failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsContainers()
    with (
        pytest.warns(
            RuntimeWarning, match="was not restored and may have changed"
        ) as caught,
        pytest.raises(RuntimeError, match="container model failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    messages = [
        str(item.message)
        for item in caught
        if "state held by excluded modules" in str(item.message)
    ]
    assert len(messages) == 1
    for name in ("items", "mapping", "unique", "queue"):
        assert f"HoldsContainers.{name} (sklearn.linear_model" in messages[0]


def test_failed_call_warns_for_each_pre_call_model_holder_after_removal() -> None:
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit([[0.0], [1.0]], [0.0, 1.0])
    backing = np.empty(1, dtype=object)
    backing[0] = model
    view = backing.view()
    view.setflags(write=False)

    class Box:
        def __init__(self) -> None:
            self.value: Any = model

    class HoldsRemoved(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.model = model
            self.box = Box()
            self.items = [model]
            self.view = view

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            del self.model
            self.box.value = None
            self.items.clear()
            backing[0] = None
            raise RuntimeError("removed failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsRemoved()
    with (
        pytest.warns(
            RuntimeWarning, match="was not restored and may have changed"
        ) as caught,
        pytest.raises(RuntimeError, match="removed failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    messages = [
        str(item.message)
        for item in caught
        if "state held by excluded modules" in str(item.message)
    ]
    assert len(messages) == 1
    for name in ("model", "box", "items", "view"):
        assert f"HoldsRemoved.{name} (sklearn.linear_model" in messages[0]
    assert strategy.model is model
    assert strategy.box.value is model
    assert strategy.items == [model]
    assert strategy.view is view


def test_failed_call_warns_for_shared_model_across_components() -> None:
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit([[0.0], [1.0]], [0.0, 1.0])

    class FirstHolder(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.model = model

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            return Proposal(candidates=cast(Population, object()))

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    class SecondHolder(FirstHolder):
        pass

    class Parent(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.first = FirstHolder()
            self.second = SecondHolder()

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.first.model.fit([[0.0], [1.0]], [1.0, 0.0])
            raise RuntimeError("component sharing failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = Parent()
    with (
        pytest.warns(
            RuntimeWarning, match="was not restored and may have changed"
        ) as caught,
        pytest.raises(RuntimeError, match="component sharing failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    messages = [
        str(item.message)
        for item in caught
        if "state held by excluded modules" in str(item.message)
    ]
    assert len(messages) == 1
    assert "FirstHolder.model (sklearn.linear_model" in messages[0]
    assert "SecondHolder.model (sklearn.linear_model" in messages[0]


def test_failed_call_warns_for_removed_slot_and_reassigned_model_holders() -> None:
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit([[0.0], [1.0]], [0.0, 1.0])

    class SlottedHolder:
        __slots__ = ("model",)

        def __init__(self, value: Any) -> None:
            self.model = value

    class HoldsRemoved(OptimizationStrategy):
        __slots__ = ("slot_model",)
        reads = ()

        def __init__(self) -> None:
            self.slot_model = model
            self.slotted = SlottedHolder(model)
            self.reassigned = [model]

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            del self.slot_model
            del self.slotted.model
            self.reassigned = []
            raise RuntimeError("slot removal failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsRemoved()
    with (
        pytest.warns(
            RuntimeWarning, match="was not restored and may have changed"
        ) as caught,
        pytest.raises(RuntimeError, match="slot removal failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    messages = [
        str(item.message)
        for item in caught
        if "state held by excluded modules" in str(item.message)
    ]
    assert len(messages) == 1
    for name in ("slot_model", "slotted", "reassigned"):
        assert f"HoldsRemoved.{name} (sklearn.linear_model" in messages[0]
    assert strategy.slot_model is model
    assert strategy.slotted.model is model
    assert strategy.reassigned == [model]


def test_failed_call_warns_for_unchanged_opaque_model_once() -> None:
    import torch

    class HoldsTorch(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.first = torch.nn.Linear(2, 1)
            self.second = torch.nn.Linear(2, 1)
            self.changed = 0

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.changed = 1
            raise RuntimeError("ordinary failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsTorch()
    with (
        pytest.warns(RuntimeWarning, match="may have changed") as caught,
        pytest.raises(RuntimeError, match="ordinary failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    messages = [str(item.message) for item in caught]
    relevant = [message for message in messages if "HoldsTorch." in message]
    assert len(relevant) == 1
    assert "HoldsTorch.first (torch.nn.modules.linear" in relevant[0]
    assert "HoldsTorch.second (torch.nn.modules.linear" in relevant[0]
    assert strategy.changed == 0


def test_failed_step_warns_for_excluded_model_changed_by_successful_call(
    checked_runtime: Any,
) -> None:
    from sklearn.linear_model import SGDRegressor

    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([0.0, 1.0, 2.0, 3.0])

    class FittingStrategy(Direct):
        def __init__(self) -> None:
            super().__init__(2, algorithm=_simple_ga())
            self.model = SGDRegressor(random_state=0).fit(x, y)
            self.fits = 0

        def propose(self, population, archive, *, limit, comparator=None):
            self.model.partial_fit(x, y)
            self.fits += 1
            return super().propose(
                population, archive, limit=limit, comparator=comparator
            )

    evaluator = ScriptedEvaluator()
    optimizer = Optimizer(
        _problem(),
        strategy=FittingStrategy(),
        initializer=Random(2, 2),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=1, evaluator=evaluator) as runtime:
        runtime.step()
        strategy = runtime.optimizer.strategy
        before_t = strategy.model.t_
        evaluator.fail_submit = RuntimeError("backend failure")
        with (
            pytest.warns(
                RuntimeWarning,
                match=r"FittingStrategy\.model \(sklearn\.linear_model",
            ) as caught,
            pytest.raises(RuntimeError, match="backend failure"),
        ):
            runtime.step()
        matches = [
            item
            for item in caught
            if "FittingStrategy.model (sklearn.linear_model" in str(item.message)
        ]
        assert len(matches) == 1
        assert strategy.fits == 0
        assert strategy.model.t_ != before_t


@pytest.mark.parametrize(
    ("library", "module_root"),
    (("xgboost", "xgboost.core"), ("lightgbm", "lightgbm.basic")),
)
def test_failed_call_warns_for_boosters_that_keep_added_trees(
    library: str, module_root: str
) -> None:
    pytest.importorskip(library)
    rng = np.random.default_rng(0)
    x = rng.random((100, 3))
    y = x[:, 0] * 2.0 - x[:, 1]
    data: Any
    booster: Any
    if library == "xgboost":
        import xgboost as xgb

        data = cast(Any, xgb.DMatrix(x, label=y))
        booster = cast(
            Any,
            xgb.train(
                {"verbosity": 0, "objective": "reg:squarederror"},
                data,
                num_boost_round=1,
            ),
        )

        def count() -> int:
            return int(booster.num_boosted_rounds())

        def train_one() -> None:
            booster.update(data, 1)

    else:
        import lightgbm as lgb

        data = cast(Any, lgb.Dataset(x, label=y))
        booster = cast(
            Any,
            lgb.train(
                {"verbosity": -1, "objective": "regression", "num_leaves": 2},
                data,
                num_boost_round=1,
                keep_training_booster=True,
            ),
        )

        def count() -> int:
            return int(booster.num_trees())

        def train_one() -> None:
            booster.update()

    before = count()

    class HoldsBooster(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.booster = booster
            self.changed = 0

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.changed = 1
            train_one()
            raise RuntimeError("booster failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsBooster()
    with (
        pytest.warns(
            RuntimeWarning, match="was not restored and may have changed"
        ) as caught,
        pytest.raises(RuntimeError, match="booster failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    messages = [str(item.message) for item in caught]
    assert len(messages) == 1
    assert f"HoldsBooster.booster ({module_root}" in messages[0]
    assert count() == before + 1
    assert strategy.changed == 0


def test_failed_call_warns_for_user_class_derived_from_booster() -> None:
    pytest.importorskip("xgboost")
    import xgboost as xgb

    rng = np.random.default_rng(0)
    x = rng.random((100, 3))
    y = x[:, 0] * 2.0 - x[:, 1]
    data = xgb.DMatrix(x, label=y)
    trained = xgb.train(
        {"verbosity": 0, "objective": "reg:squarederror"},
        data,
        num_boost_round=1,
    )

    class UserBooster(xgb.Booster):
        pass

    booster = UserBooster(model_file=trained)
    before = int(booster.num_boosted_rounds())

    class HoldsUserBooster(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.booster = booster

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.booster.update(data, 1)
            raise RuntimeError("user booster failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsUserBooster()
    with (
        pytest.warns(
            RuntimeWarning,
            match=(
                r"HoldsUserBooster\.booster \(xgboost\.core\) "
                "was not restored and may have changed"
            ),
        ) as caught,
        pytest.raises(RuntimeError, match="user booster failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    matching = [
        str(item.message)
        for item in caught
        if "HoldsUserBooster.booster" in str(item.message)
    ]
    assert len(matching) == 1
    assert int(booster.num_boosted_rounds()) == before + 1


def test_deep_user_object_chain_rolls_back_without_recursion_error() -> None:
    class Link:
        def __init__(self, value: int, parent: Any = None) -> None:
            self.value = value
            self.parent = parent

    class HoldsChain(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.head = Link(0)
            for index in range(1, 1200):
                self.head = Link(index, parent=self.head)

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            node = self.head
            while node.parent is not None:
                node = node.parent
            node.value += 1
            raise RuntimeError("chain failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsChain()
    with (
        pytest.raises(RuntimeError, match="chain failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    node = strategy.head
    while node.parent is not None:
        node = node.parent
    assert node.value == 0


def test_failed_step_retries_after_ndarray_resize(checked_runtime: Any) -> None:
    failing = [True]

    class ResizingGA(GA):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.array = np.arange(6.0).reshape(2, 3)

        def ask(self, population, archive, *, n_offspring, comparator):
            if failing[0]:
                failing[0] = False
                cast(Any, self.array).resize((3, 2), refcheck=False)
                self.array[0, 0] = 99.0
                raise RuntimeError("resize refusal")
            return super().ask(
                population, archive, n_offspring=n_offspring, comparator=comparator
            )

    optimizer = Optimizer(
        _problem(),
        strategy=Direct(2, algorithm=_simple_ga(cls=ResizingGA)),
        initializer=Random(2, 2),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=1) as runtime:
        runtime.step()
        array = runtime.optimizer.strategy.algorithm.array
        with pytest.raises(RuntimeError, match="resize refusal"):
            runtime.step()
        assert array.shape == (2, 3)
        np.testing.assert_array_equal(array, np.arange(6.0).reshape(2, 3))
        assert runtime.step() is StepStatus.ADVANCED


def test_failed_call_removes_attribute_set_on_empty_slot() -> None:
    class Slotted:
        __slots__ = ("value",)

    class HoldsSlotted(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.node = Slotted()

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.node.value = 5
            raise RuntimeError("slot failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsSlotted()
    with (
        pytest.raises(RuntimeError, match="slot failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    assert not hasattr(strategy.node, "value")


def test_failed_call_restores_python_random_and_container_subclass_attributes() -> None:
    import random

    class TaggedList(list):
        tag: str
        extra: bool

    class TaggedDict(dict):
        tag: str
        extra: bool

    class HoldsStandard(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.generator = random.Random(7)
            self.items = TaggedList([1, 2])
            self.items.tag = "list"
            self.mapping = TaggedDict(a=1)
            self.mapping.tag = "dict"

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            self.generator.random()
            self.items.append(3)
            self.items.tag = "changed"
            self.items.extra = True
            self.mapping["b"] = 2
            self.mapping.tag = "changed"
            self.mapping.extra = True
            raise RuntimeError("standard failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsStandard()
    with (
        pytest.raises(RuntimeError, match="standard failure"),
        standalone(strategy, problem=_problem()),
    ):
        strategy.propose(None, None, limit=None)
    expected = random.Random(7)
    assert strategy.generator.random() == expected.random()
    assert list(strategy.items) == [1, 2]
    assert strategy.items.tag == "list"
    assert not hasattr(strategy.items, "extra")
    assert dict(strategy.mapping) == {"a": 1}
    assert strategy.mapping.tag == "dict"
    assert not hasattr(strategy.mapping, "extra")


def test_create_runtime_warning_points_at_the_caller() -> None:
    import inspect

    class Undeclared(Direct):
        reads = ()

        def helper(self) -> int:
            return self.progress.gen

    optimizer = Optimizer(
        _problem(),
        strategy=Undeclared(algorithm=_simple_ga()),
        initializer=Random(2, 2),
        termination=max_gen(2),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame = inspect.currentframe()
        assert frame is not None
        expected_line = frame.f_lineno + 1
        runtime = optimizer.create_runtime(seed=1)
        runtime.close()
    matching = [
        item for item in caught if "missing_access_declaration" in str(item.message)
    ]
    assert matching
    assert matching[0].filename == __file__
    assert matching[0].lineno == expected_line


@pytest.mark.parametrize("entry", ("minimize", "maximize"))
def test_minimize_and_maximize_warnings_point_at_the_caller(entry: str) -> None:
    import inspect

    class Undeclared(Direct):
        reads = ()

        def helper(self) -> int:
            return self.progress.gen

    run = minimize if entry == "minimize" else maximize
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame = inspect.currentframe()
        assert frame is not None
        expected_line = frame.f_lineno + 1
        run(
            _problem(),
            strategy=Undeclared(algorithm=_simple_ga()),
            max_fe=6,
            seed=1,
            verbose=False,
        )
    matching = [
        item for item in caught if "missing_access_declaration" in str(item.message)
    ]
    assert matching
    assert matching[0].filename == __file__
    assert matching[0].lineno == expected_line


def test_run_baselines_do_not_retain_copies_of_component_state(
    checked_runtime: Any,
) -> None:
    class HoldsState(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.values = np.ones(524_288, dtype=np.float64)

        def propose(self, population, archive, *, limit, comparator=None):
            del archive, limit, comparator
            return Proposal(candidates=population.empty_like(capacity=0))

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    optimizer = Optimizer(
        _problem(),
        strategy=HoldsState(),
        initializer=Random(2, 2),
        termination=max_gen(1),
    )
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        with checked_runtime(optimizer, seed=1) as runtime:
            values = runtime.optimizer.strategy.values
            retained = tracemalloc.get_traced_memory()[0]
            assert retained - before < 2 * values.nbytes
            runtime.step()
    finally:
        if not was_tracing:
            tracemalloc.stop()


def test_opaque_warning_as_error_preserves_the_original_failure() -> None:
    import torch

    class HoldsTorch(OptimizationStrategy):
        reads = ()

        def __init__(self) -> None:
            self.model = torch.nn.Linear(2, 1)

        def propose(self, population, archive, *, limit, comparator=None):
            del population, archive, limit, comparator
            raise RuntimeError("opaque failure")

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            return population

    strategy = HoldsTorch()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with (
            pytest.raises(RuntimeError, match="opaque failure"),
            standalone(strategy, problem=_problem()),
        ):
            strategy.propose(None, None, limit=None)
