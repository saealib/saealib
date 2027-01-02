"""The roles the operator and selection bases carry, and what a call may read.


An operator draws from the generator a run bound to it unless the caller passes
one, so an unbound call that is given no generator raises ``component_unbound``
instead of drawing from a generator created at definition time.
"""

from __future__ import annotations

import copy
import pickle
from typing import Any

import numpy as np
import pytest
from _support.component_doubles import SingleObjectiveProblemStub
from _support.narrowing import require
from _support.operator_fixtures import single_objective_comparator

import saealib.crossover as _sl_crossover
import saealib.mutation as _sl_mutation
from saealib.algorithm import DuplicateElimination
from saealib.component._bindings import (
    _binding_of,
    _BindingStore,
)
from saealib.component.roles import ParameterKind, role_method, roles_of
from saealib.core import Position, settable_parameters
from saealib.crossover import (
    SBX,
    BLXAlpha,
    Crossover,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.mutation import (
    Mutation,
    Uniform,
)
from saealib.parent_selection import (
    LinearRank,
    ParentSelection,
    Random,
    Roulette,
    Sequential,
    Tournament,
)
from saealib.population import Population, PopulationAttribute
from saealib.registry import to_spec
from saealib.surrogate import Kriging, Quadratic
from saealib.survivor_selection import (
    RVEA,
    SurvivorSelection,
    Truncation,
)

BOUNDS = (np.full(3, -2.0), np.full(3, 2.0))
PARENTS = np.array(
    [
        [[0.1, 0.2, 0.3], [0.3, 0.1, 0.5]],
        [[0.4, 0.5, 0.2], [0.2, 0.7, 0.1]],
    ]
)
CANDIDATES = np.array([[0.1, 0.2, 0.3], [0.3, 0.1, 0.5]])


def _pool() -> Population:
    attributes = [
        PopulationAttribute("x", np.float64, (3,)),
        PopulationAttribute("f", np.float64, (1,)),
        PopulationAttribute("cv", np.float64, ()),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    pool = Population(attributes, init_capacity=6)
    pool._extend_internal(
        {
            "x": np.arange(18, dtype=float).reshape(6, 3),
            "f": np.zeros((6, 1)),
            "cv": np.zeros(6),
            "id": np.arange(6, dtype=np.int64),
        },
        preserve_ids=True,
    )
    return pool


def test_each_operator_base_carries_its_role() -> None:
    roles = {
        Crossover: ("crossover", ("crossover_batch", "crossover")),
        Mutation: ("mutation", ("mutate_batch", "mutate")),
        ParentSelection: ("parent_selection", ("select",)),
        SurvivorSelection: ("survivor_selection", ("select",)),
        DuplicateElimination: ("duplicate_elimination", ("find_duplicates",)),
    }
    for base, (name, methods) in roles.items():
        carried = roles_of(base)
        assert [role.name for role in carried] == [name]
        assert [method.name for method in carried[0].methods] == list(methods)
    assert roles_of(Sequential)[0].name == "parent_selection"
    assert roles_of(Truncation)[0].name == "survivor_selection"


def test_the_rng_parameter_has_no_definition_time_generator() -> None:
    for base, method_name in (
        (Crossover, "crossover"),
        (Crossover, "crossover_batch"),
        (Mutation, "mutate"),
        (Mutation, "mutate_batch"),
        (ParentSelection, "select"),
        (SurvivorSelection, "select"),
    ):
        definition = role_method(base, method_name)
        assert definition is not None
        parameters = {parameter.name: parameter for parameter in definition.parameters}
        assert parameters["rng"].default is None
        assert parameters["rng"].kind is ParameterKind.POSITIONAL_OR_KEYWORD
    assert require(role_method(Crossover, "crossover_batch")).parameter_names == (
        "parents_batch",
        "bounds",
        "rng",
    )
    assert require(role_method(Mutation, "mutate")).parameter_names == (
        "p",
        "mutate_range",
        "rng",
    )
    assert require(
        role_method(DuplicateElimination, "find_duplicates")
    ).parameter_names == (
        "off_x",
        "pop_x",
    )


def test_the_selection_roles_borrow_a_keyword_only_comparator() -> None:
    for base, population_name in (
        (ParentSelection, "population"),
        (SurvivorSelection, "pool"),
    ):
        definition = role_method(base, "select")
        assert definition is not None
        parameters = {parameter.name: parameter for parameter in definition.parameters}
        assert parameters["comparator"].kind is ParameterKind.KEYWORD_ONLY
        assert not parameters["comparator"].has_default
        assert definition.parameter_names[0] == population_name


def test_an_unbound_operator_without_a_generator_raises() -> None:
    with pytest.raises(ConfigurationError) as batch:
        Uniform(prob=0.8).mutate_batch(CANDIDATES, BOUNDS)
    assert batch.value.code == "component_unbound"
    with pytest.raises(ConfigurationError) as single:
        SBX(prob=0.9, eta=20.0).crossover(PARENTS[0], BOUNDS)
    assert single.value.code == "component_unbound"


def test_a_selection_and_a_duplicate_filter_work_unbound() -> None:
    pool = _pool()
    comparator = single_objective_comparator()
    sequential = Sequential().select(pool, 2, 2, comparator=comparator)
    assert sequential.shape == (2, 2)
    truncated = Truncation().select(pool, 3, comparator=comparator)
    assert truncated.shape == (3,)
    mask = DuplicateElimination().find_duplicates(np.zeros((1, 3)), np.ones((1, 3)))
    assert mask.tolist() == [False]


def test_an_explicit_generator_replaces_the_bound_one() -> None:
    store = _BindingStore()
    operator = Uniform(prob=0.8, prob_var=0.4)
    bound = np.random.default_rng(11)
    store.bind(
        operator,
        position=Position.root(),
        rng=bound,
        problem=SingleObjectiveProblemStub(),
    )
    try:
        before = copy.deepcopy(bound.bit_generator.state)
        result = operator.mutate_batch(CANDIDATES, BOUNDS, rng=np.random.default_rng(7))
        expected = Uniform(prob=0.8, prob_var=0.4).mutate_batch(
            CANDIDATES, BOUNDS, rng=np.random.default_rng(7)
        )
        np.testing.assert_array_equal(result, expected)
        assert bound.bit_generator.state == before
    finally:
        store.close()


def test_an_override_that_keeps_a_default_generator_is_accepted() -> None:
    class OwnDefaultCrossover(Crossover):
        def crossover_batch(
            self, parents_batch, bounds=None, rng=np.random.default_rng(7)
        ):
            return rng.random(np.shape(parents_batch))

    result = OwnDefaultCrossover().crossover_batch(PARENTS)
    np.testing.assert_array_equal(
        result, np.random.default_rng(7).random(PARENTS.shape)
    )


def test_a_renamed_role_parameter_is_refused() -> None:
    with pytest.raises(ConfigurationError) as refused:

        class Renamed(Crossover):
            def crossover_batch(  # ty: ignore[lost-keyword-for-regular-parameter]
                self, parents, bounds=None, rng=None
            ):
                return parents

    assert refused.value.code == "role_signature_mismatch"
    assert "Renamed.crossover_batch" in str(refused.value)


def _spec_or_error(operator):
    """Return the registry spec of an operator, or the refusal it reports."""
    try:
        return to_spec(operator)
    except ValidationError as error:
        return ("refused", str(error))


def test_an_operator_copy_pickles_and_serializes() -> None:
    pymoo_crossover = pytest.importorskip("pymoo.operators.crossover.sbx")
    pymoo_mutation = pytest.importorskip("pymoo.operators.mutation.pm")
    deap_tools = pytest.importorskip("deap.tools")
    operators = [
        SBX(prob=0.9, eta=20.0),
        Uniform(prob=0.8, prob_var=0.3),
        Roulette(),
        Random(),
        Kriging(length_scale=1.0, nugget=1e-10),
        Kriging(length_scale=(1.0, 2.0), nugget=0.0),
        Quadratic(),
        RVEA(reference_points=[[0.0, 1.0], [1.0, 0.0]], alpha=2.0),
        Truncation(randomize_ties=True),
        DuplicateElimination(),
        _sl_crossover.Pymoo(pymoo_crossover.SBX(prob=0.9, eta=20)),
        _sl_mutation.Pymoo(pymoo_mutation.PM(eta=20), prob=0.8),
        _sl_crossover.Deap(deap_tools.cxBlend, prob=0.9),
        _sl_mutation.Deap(deap_tools.mutGaussian, prob=0.8),
    ]
    for operator in operators:
        spec = _spec_or_error(operator)
        for clone in (
            copy.copy(operator),
            copy.deepcopy(operator),
            pickle.loads(pickle.dumps(operator)),
        ):
            assert _spec_or_error(clone) == spec
            assert _binding_of(clone) is None


def test_crossover_prob_is_the_declared_runtime_parameter() -> None:
    parameters = dict(settable_parameters(SBX))
    assert set(parameters) == {"prob"}
    assert callable(parameters["prob"])
    assert dict(settable_parameters(Uniform)) == {}
    operator = SBX(prob=0.9, eta=20.0)
    operator.set_params(prob=0.2)
    assert operator.prob == 0.2
    with pytest.raises(ConfigurationError) as refused:
        operator.set_params(eta=10.0)
    assert refused.value.code == "parameter_not_settable"


def test_a_plain_assignment_to_an_unbound_operator_takes_effect_at_once() -> None:
    operator = Uniform(prob=0.8)
    operator.prob_var = 0.4
    assert operator.prob_var == 0.4
    operator.prob = 0.5
    assert operator.prob == 0.5
    for name in ("rng", "problem", "pending"):
        with pytest.raises(ConfigurationError) as refused:
            setattr(operator, name, object())
        assert refused.value.code == "reserved_attribute"


def test_with_post_returns_a_copy_that_still_draws() -> None:
    operator = SBX(prob=1.0, eta=20.0)
    hooked = operator.with_post(
        lambda offspring, parents, rng, ctx=None: offspring + 1.0
    )
    assert hooked is not operator
    assert hooked.post_crossover is not operator.post_crossover
    plain = operator.crossover_batch(PARENTS, BOUNDS, rng=np.random.default_rng(5))
    copied = hooked.crossover_batch(PARENTS, BOUNDS, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(copied, plain)
    shifted = hooked.post_crossover(plain[0], PARENTS[0], np.random.default_rng(0))
    np.testing.assert_array_equal(shifted, plain[0] + 1.0)


def _state(generator: np.random.Generator) -> dict[str, Any]:
    """Return the generator state, so an assertion cannot compare objects."""
    return dict(copy.deepcopy(generator.bit_generator.state))


def _tie_pool() -> Population:
    """A pool whose three middle rows tie, so a truncation shuffle decides."""
    pool = _pool()
    pool.update_array("f", np.array([[0.0], [1.0], [1.0], [1.0], [2.0], [3.0]]))
    return pool


def _select(selection, pool, **arguments):
    """Call a selection with the arguments its role declares."""
    if isinstance(selection, SurvivorSelection):
        return selection.select(
            pool, 3, comparator=single_objective_comparator(), **arguments
        )
    return selection.select(
        pool, 3, 2, comparator=single_objective_comparator(), **arguments
    )


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: Tournament(2), id="tournament"),
        pytest.param(LinearRank, id="linear-rank"),
        pytest.param(Random, id="random"),
        pytest.param(Roulette, id="roulette"),
        pytest.param(lambda: Truncation(randomize_ties=True), id="truncation"),
    ],
)
def test_a_selection_consumes_the_generator_of_its_caller(factory) -> None:
    pool = _tie_pool()
    initial = _state(np.random.default_rng(23))
    reference = np.random.default_rng(23)
    expected_first = _select(factory(), pool, rng=reference)
    expected_second = _select(factory(), pool, rng=reference)
    assert _state(reference) != initial
    assert not np.array_equal(expected_first, expected_second)

    selection = factory()
    bound = np.random.default_rng(23)
    store = _BindingStore()
    store.bind(
        selection,
        position=Position.root(),
        rng=bound,
        problem=SingleObjectiveProblemStub(),
    )
    try:
        first = _select(selection, pool)
        assert _state(bound) != initial
        second = _select(selection, pool, rng=None)
        np.testing.assert_array_equal(first, expected_first)
        np.testing.assert_array_equal(second, expected_second)
        assert _state(bound) == _state(reference)

        held = _state(bound)
        explicit_initial = _state(np.random.default_rng(5))
        explicit = np.random.default_rng(5)
        reference_explicit = np.random.default_rng(5)
        expected_explicit = _select(factory(), pool, rng=reference_explicit)
        assert _state(reference_explicit) != explicit_initial
        np.testing.assert_array_equal(
            _select(selection, pool, rng=explicit), expected_explicit
        )
        assert _state(explicit) == _state(reference_explicit)
        assert _state(bound) == held
    finally:
        store.close()

    if isinstance(selection, Truncation):
        unshuffled = single_objective_comparator().rank_population(pool)[:3]
        assert not np.array_equal(expected_first, unshuffled)


def test_post_crossover_prob_is_read_only_for_valid_and_invalid_values() -> None:
    wrapper = _sl_crossover.Post(BLXAlpha(prob=0.5, alpha=0.4))
    for value in (0.3, 1.5):
        with pytest.raises(AttributeError, match="prob"):
            wrapper.set_params(prob=value)
    assert wrapper.prob == 0.5


@pytest.mark.parametrize(
    "field",
    [
        "crossover",
        "mutation",
        "parent_selection",
        "survivor_selection",
        "integer_crossover",
        "integer_mutation",
        "categorical_crossover",
        "categorical_mutation",
        "duplicate_elimination",
    ],
)
def test_ga_rejects_wrong_operator_roles_at_assembly(field: str) -> None:
    from saealib.algorithm import (
        GA,
        PSO,
    )
    from saealib.crossover import IntegerSBX

    settings: dict[str, Any] = {
        "crossover": BLXAlpha(prob=0.9, alpha=0.4),
        "mutation": Uniform(prob_var=0.3),
        "parent_selection": Sequential(),
        "survivor_selection": Truncation(),
        "integer_crossover": IntegerSBX(prob=0.9, eta=20.0),
        "integer_mutation": Uniform(prob_var=0.3),
        "categorical_crossover": BLXAlpha(prob=0.9, alpha=0.4),
        "categorical_mutation": Uniform(prob_var=0.3),
        "duplicate_elimination": None,
    }
    settings[field] = PSO()
    expected = field if field == "duplicate_elimination" else "does not carry"
    try:
        GA(**settings)
    except ConfigurationError as error:
        assert expected in str(error)
    except Exception as error:
        raise AssertionError(
            f"expected ConfigurationError for {field}, got "
            f"{type(error).__name__}: {error}"
        ) from error
    else:
        raise AssertionError(f"GA accepted a wrong role in {field}")


def test_post_wrappers_reject_wrong_inner_roles_at_assembly() -> None:
    with pytest.raises(ConfigurationError, match="crossover"):
        _sl_crossover.Post(Truncation())
    with pytest.raises(ConfigurationError, match="mutation"):
        _sl_mutation.Post(Truncation())
