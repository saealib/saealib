"""
Tests for the termination module.

Tests cover:
- Termination: init validation, is_terminated with single/multiple conditions
- max_fe: factory function for function evaluation termination
- max_gen: factory function for generation termination
- Custom callable conditions
"""

import copy
import operator
import pickle
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from saealib.component.roles import ParameterKind, role_method, roles_of
from saealib.core import OptimizationState, settable_parameters
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.problem.constraint import InequalityConstraint
from saealib.registry import build, get, to_spec
from saealib.termination import (
    Termination,
    TerminationCondition,
    _Stalled,
    f_target,
    max_fe,
    max_gen,
    max_steps,
    stalled,
)

_DUMMY_ARCHIVE = SimpleNamespace(get=lambda key: np.zeros((0, 1)))
_DUMMY_DIRECTION = np.array([-1.0], dtype=float)


def _make_ctx(fe: int = 0, gen: int = 0, step: int = 0) -> OptimizationState:
    """Create a minimal context stub for termination tests."""
    return cast(
        OptimizationState,
        SimpleNamespace(
            fe=fe,
            gen=gen,
            step=step,
            archive=_DUMMY_ARCHIVE,
            direction=_DUMMY_DIRECTION,
        ),
    )


def _make_obj_ctx(
    f_values,
    weight: float = -1.0,
    gen: int = 0,
    fe: int = 0,
    *,
    cv_values=None,
    g_values=None,
    constraints=(),
) -> OptimizationState:
    """
    Create a context stub with an archive of objective and constraint values.

    ``f_values`` is a sequence of single-objective values (shape ``(n,)``);
    ``weight`` is the optimization direction (-1 minimize, +1 maximize).
    """
    f_arr = np.asarray(f_values, dtype=float).reshape(-1, 1)
    cv_arr = (
        np.zeros(len(f_arr), dtype=float)
        if cv_values is None
        else np.asarray(cv_values, dtype=float).reshape(-1)
    )
    columns = {"f": f_arr, "cv": cv_arr}
    schema: dict[str, object] = {}
    if g_values is not None:
        columns["g"] = np.asarray(g_values, dtype=float).reshape(len(f_arr), -1)
        schema["g"] = object()
    archive = SimpleNamespace(
        schema=schema,
        get=columns.get,
        get_array=lambda key: columns[key],
    )
    problem = SimpleNamespace(constraints=tuple(constraints))
    return cast(
        OptimizationState,
        SimpleNamespace(
            archive=archive,
            direction=np.array([weight], dtype=float),
            problem=problem,
            gen=gen,
            fe=fe,
            step=0,
        ),
    )


# ===========================================================================
# Termination.__init__ Tests
# ===========================================================================
class TestTerminationInit:
    """Tests for Termination initialization and validation."""

    def test_single_condition(self) -> None:
        t = Termination(max_fe(100))
        assert isinstance(t.condition, TerminationCondition)

    def test_multiple_conditions(self) -> None:
        t = Termination(max_fe(100), max_gen(50))
        assert isinstance(t.condition, TerminationCondition)

    def test_lambda_condition(self) -> None:
        t = Termination(lambda ctx: ctx.fe >= 10)
        assert isinstance(t.condition, TerminationCondition)

    def test_no_conditions_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError, match="At least one"):
            Termination()

    def test_non_callable_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="must be callable"):
            Termination(42)

    def test_mixed_callable_and_non_callable_raises(self) -> None:
        with pytest.raises(TypeError, match="must be callable"):
            Termination(max_fe(100), "not_callable")

    def test_condition_is_read_only(self) -> None:
        t = Termination(max_fe(100))
        with pytest.raises(AttributeError):
            t.condition = max_gen(50)  # read-only condition slot


# ===========================================================================
# Termination.is_terminated Tests
# ===========================================================================
class TestIsTerminated:
    """Tests for Termination.is_terminated logic."""

    def test_not_terminated_below_threshold(self) -> None:
        t = Termination(max_fe(100))
        ctx = _make_ctx(fe=50)
        assert t.is_terminated(ctx) is False

    def test_terminated_at_threshold(self) -> None:
        t = Termination(max_fe(100))
        ctx = _make_ctx(fe=100)
        assert t.is_terminated(ctx) is True

    def test_terminated_above_threshold(self) -> None:
        t = Termination(max_fe(100))
        ctx = _make_ctx(fe=150)
        assert t.is_terminated(ctx) is True

    def test_multiple_conditions_or_logic_first_met(self) -> None:
        """Terminates when ANY condition is met (OR logic)."""
        t = Termination(max_fe(100), max_gen(50))
        ctx = _make_ctx(fe=100, gen=10)
        assert t.is_terminated(ctx) is True

    def test_multiple_conditions_or_logic_second_met(self) -> None:
        t = Termination(max_fe(100), max_gen(50))
        ctx = _make_ctx(fe=10, gen=50)
        assert t.is_terminated(ctx) is True

    def test_multiple_conditions_or_logic_both_met(self) -> None:
        t = Termination(max_fe(100), max_gen(50))
        ctx = _make_ctx(fe=100, gen=50)
        assert t.is_terminated(ctx) is True

    def test_multiple_conditions_none_met(self) -> None:
        t = Termination(max_fe(100), max_gen(50))
        ctx = _make_ctx(fe=10, gen=10)
        assert t.is_terminated(ctx) is False

    def test_custom_callable_condition(self) -> None:
        def custom(ctx):
            return ctx.fe > 0 and ctx.gen > 0

        t = Termination(custom)
        assert t.is_terminated(_make_ctx(fe=0, gen=0)) is False
        assert t.is_terminated(_make_ctx(fe=1, gen=1)) is True

    def test_lambda_condition(self) -> None:
        t = Termination(lambda ctx: ctx.fe >= 5)
        assert t.is_terminated(_make_ctx(fe=4)) is False
        assert t.is_terminated(_make_ctx(fe=5)) is True


# ===========================================================================
# max_fe Tests
# ===========================================================================
class TestMaxFe:
    """Tests for the max_fe factory function."""

    def test_returns_callable(self) -> None:
        cond = max_fe(100)
        assert callable(cond)

    def test_below_threshold(self) -> None:
        cond = max_fe(100)
        assert cond(_make_ctx(fe=99)) is False

    def test_at_threshold(self) -> None:
        cond = max_fe(100)
        assert cond(_make_ctx(fe=100)) is True

    def test_above_threshold(self) -> None:
        cond = max_fe(100)
        assert cond(_make_ctx(fe=200)) is True

    def test_zero_threshold(self) -> None:
        cond = max_fe(0)
        assert cond(_make_ctx(fe=0)) is True

    def test_qualname(self) -> None:
        cond = max_fe(500)
        assert cond.__qualname__ == "max_fe(500)"

    def test_doc(self) -> None:
        cond = max_fe(500)
        assert cond.__doc__ is not None and "500" in cond.__doc__


# ===========================================================================
# max_gen Tests
# ===========================================================================
class TestMaxGen:
    """Tests for the max_gen factory function."""

    def test_returns_callable(self) -> None:
        cond = max_gen(50)
        assert callable(cond)

    def test_below_threshold(self) -> None:
        cond = max_gen(50)
        assert cond(_make_ctx(gen=49)) is False

    def test_at_threshold(self) -> None:
        cond = max_gen(50)
        assert cond(_make_ctx(gen=50)) is True

    def test_above_threshold(self) -> None:
        cond = max_gen(50)
        assert cond(_make_ctx(gen=100)) is True

    def test_zero_threshold(self) -> None:
        cond = max_gen(0)
        assert cond(_make_ctx(gen=0)) is True

    def test_qualname(self) -> None:
        cond = max_gen(200)
        assert cond.__qualname__ == "max_gen(200)"

    def test_doc(self) -> None:
        cond = max_gen(200)
        assert cond.__doc__ is not None and "200" in cond.__doc__


class TestMaxSteps:
    def test_completed_flow_count_controls_termination(self) -> None:
        condition = max_steps(3)

        assert condition(_make_ctx(step=2)) is False
        assert condition(_make_ctx(step=3)) is True
        assert condition(_make_ctx(step=4)) is True

    def test_condition_composes_with_other_termination(self) -> None:
        condition = max_steps(3) | max_gen(2)

        assert condition(_make_ctx(step=2, gen=1)) is False
        assert condition(_make_ctx(step=2, gen=2)) is True
        assert condition(_make_ctx(step=3, gen=0)) is True


# ===========================================================================
# Edge Case / Combination Tests
# ===========================================================================
class TestTerminationEdgeCases:
    """Tests for edge cases and advanced usage patterns."""

    def test_three_conditions(self) -> None:
        """Three conditions: terminates when any one is met."""
        t = Termination(
            max_fe(100),
            max_gen(50),
            lambda ctx: ctx.fe + ctx.gen > 80,
        )
        # Only third condition is met (fe=50 + gen=40 = 90 > 80)
        assert t.is_terminated(_make_ctx(fe=50, gen=40)) is True
        # No condition met
        assert t.is_terminated(_make_ctx(fe=10, gen=10)) is False

    def test_condition_with_class_method(self) -> None:
        """A class with __call__ can be used as a condition."""

        class StagnationCheck:
            def __call__(self, ctx):
                return ctx.gen >= 10

        t = Termination(StagnationCheck())
        assert t.is_terminated(_make_ctx(gen=9)) is False
        assert t.is_terminated(_make_ctx(gen=10)) is True

    def test_state_changes_over_iterations(self) -> None:
        """Simulate iteration: is_terminated returns False then True."""
        t = Termination(max_fe(5))
        ctx = _make_ctx(fe=0)
        for i in range(10):
            setattr(ctx, "fe", i)
            if i < 5:
                assert t.is_terminated(ctx) is False
            else:
                assert t.is_terminated(ctx) is True


# ===========================================================================
# TerminationCondition Operator Tests
# ===========================================================================
class TestTerminationConditionOperators:
    """Tests for the composable TerminationCondition class."""

    def test_factories_return_termination_condition(self) -> None:
        assert isinstance(max_fe(100), TerminationCondition)
        assert isinstance(max_gen(50), TerminationCondition)

    def test_call_returns_bool(self) -> None:
        cond = TerminationCondition(lambda ctx: ctx.fe)
        result = cond(_make_ctx(fe=5))
        assert result is True
        assert isinstance(result, bool)

    def test_or_operator(self) -> None:
        cond = max_fe(100) | max_gen(50)
        assert cond(_make_ctx(fe=10, gen=10)) is False
        assert cond(_make_ctx(fe=100, gen=10)) is True
        assert cond(_make_ctx(fe=10, gen=50)) is True

    def test_and_operator(self) -> None:
        cond = max_fe(100) & max_gen(50)
        assert cond(_make_ctx(fe=100, gen=10)) is False
        assert cond(_make_ctx(fe=10, gen=50)) is False
        assert cond(_make_ctx(fe=100, gen=50)) is True

    def test_invert_operator(self) -> None:
        cond = ~max_gen(50)
        assert cond(_make_ctx(gen=10)) is True
        assert cond(_make_ctx(gen=50)) is False

    def test_operators_accept_plain_callable(self) -> None:
        cond = max_fe(100) & (lambda ctx: ctx.gen >= 5)
        assert cond(_make_ctx(fe=100, gen=4)) is False
        assert cond(_make_ctx(fe=100, gen=5)) is True

    def test_reflected_operators_with_plain_callable_on_left(self) -> None:
        and_cond = (lambda ctx: ctx.gen >= 5) & max_fe(100)
        assert and_cond(_make_ctx(fe=100, gen=4)) is False
        assert and_cond(_make_ctx(fe=100, gen=5)) is True

        or_cond = (lambda ctx: ctx.gen >= 5) | max_fe(100)
        assert or_cond(_make_ctx(fe=10, gen=4)) is False
        assert or_cond(_make_ctx(fe=10, gen=5)) is True

    def test_non_callable_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="must be callable"):
            TerminationCondition(42)

    def test_qualname_reflects_composition(self) -> None:
        assert "max_fe(100)" in (max_fe(100) | max_gen(50)).__qualname__
        assert "max_gen(50)" in (max_fe(100) | max_gen(50)).__qualname__

    def test_repr(self) -> None:
        assert repr(max_fe(100)) == "TerminationCondition(max_fe(100))"


# ===========================================================================
# Component role and parameters
# ===========================================================================
def test_both_bases_carry_the_same_termination_role() -> None:
    for base in (Termination, TerminationCondition):
        carried = roles_of(base)
        assert [role.name for role in carried] == ["termination"]
        assert [method.name for method in carried[0].methods] == ["is_terminated"]
    assert roles_of(Termination)[0] is roles_of(TerminationCondition)[0]


def test_every_condition_carries_the_termination_role() -> None:
    for condition in (
        max_fe(1),
        max_gen(1),
        max_steps(1),
        f_target(0.5),
        stalled(1),
        max_fe(1) | max_gen(1),
        max_fe(1) & max_gen(1),
        ~max_gen(1),
    ):
        assert [role.name for role in roles_of(type(condition))] == ["termination"]


def test_the_role_takes_one_positional_state_parameter() -> None:
    for cls in (Termination, TerminationCondition):
        method = role_method(cls, "is_terminated")
        assert method is not None
        assert method.parameter_names == ("state",)
        for parameter in method.parameters:
            assert parameter.kind is ParameterKind.POSITIONAL_OR_KEYWORD
            assert not parameter.has_default


def test_the_role_accepts_the_state_by_name() -> None:
    assert Termination(max_fe(10)).is_terminated(state=_make_ctx(fe=10)) is True


@pytest.mark.parametrize(
    ("condition", "names"),
    [
        (max_fe(1), {"value"}),
        (max_gen(1), {"value"}),
        (max_steps(1), {"value"}),
        (f_target(0.5), {"value"}),
        (stalled(1), {"window", "tol"}),
    ],
)
def test_a_leaf_declares_only_its_thresholds(condition, names) -> None:
    assert set(settable_parameters(type(condition))) == names


def test_only_the_leaves_declare_runtime_parameters() -> None:
    assert dict(settable_parameters(TerminationCondition)) == {}
    assert dict(settable_parameters(Termination)) == {}
    assert dict(settable_parameters(type(max_fe(1) & max_gen(1)))) == {}
    assert dict(settable_parameters(type(max_fe(1) | max_gen(1)))) == {}
    assert dict(settable_parameters(type(~max_gen(1)))) == {}


def test_the_stalled_history_is_not_a_runtime_parameter() -> None:
    condition = stalled(5)
    with pytest.raises(ConfigurationError) as refused:
        condition.set_params(_best=1.0)
    assert refused.value.code == "parameter_not_settable"


# ===========================================================================
# Copies and pickles
# ===========================================================================
def test_a_deepcopy_of_a_stalled_condition_keeps_its_own_history() -> None:
    condition = stalled(2)
    assert condition(_make_obj_ctx([1.0], gen=0)) is False
    duplicate = copy.deepcopy(condition)
    assert duplicate(_make_obj_ctx([0.5], gen=3)) is False
    assert condition(_make_obj_ctx([1.0], gen=2)) is True
    assert duplicate(_make_obj_ctx([0.5], gen=5)) is True
    assert condition(_make_obj_ctx([0.5], gen=4)) is False
    assert duplicate(_make_obj_ctx([1.0], gen=5)) is True


def test_a_shallow_copy_of_a_termination_shares_its_children() -> None:
    condition = max_fe(100) | stalled(3)
    termination = Termination(condition)
    shallow = copy.copy(termination)
    assert shallow.conditions[0] is condition
    assert shallow.conditions[0].left is condition.left
    assert shallow.is_terminated(_make_ctx(fe=100)) is True


@pytest.mark.parametrize(
    "combine",
    [
        pytest.param(operator.or_, id="or"),
        pytest.param(operator.and_, id="and"),
    ],
)
def test_a_deepcopy_of_a_termination_duplicates_its_conditions(combine) -> None:
    condition = combine(max_fe(100), stalled(2))
    duplicate = copy.deepcopy(Termination(condition))
    copied = duplicate.conditions[0]
    assert copied is not condition
    assert copied.left is not condition.left
    assert copied.right is not condition.right
    assert copied.right(_make_obj_ctx([1.0], gen=0)) is False
    assert condition.right(_make_obj_ctx([1.0], gen=4)) is False
    assert copied.right(_make_obj_ctx([1.0], gen=2)) is True


def test_a_deepcopy_of_a_not_condition_duplicates_its_child() -> None:
    child = stalled(2)
    duplicate = copy.deepcopy(Termination(~child))
    copied = duplicate.conditions[0].child
    assert copied is not child
    assert copied(_make_obj_ctx([1.0], gen=0)) is False
    assert child(_make_obj_ctx([1.0], gen=4)) is False
    assert copied(_make_obj_ctx([1.0], gen=2)) is True


def _gen_two(ctx) -> bool:
    return ctx.gen >= 2


def test_a_pickle_with_both_saved_attributes_keeps_the_conditions() -> None:
    termination = Termination(max_gen(2))
    termination.__dict__["_condition"] = max_gen(5)
    restored = pickle.loads(pickle.dumps(termination))
    assert "_condition" not in vars(restored)
    assert len(restored.conditions) == 1
    assert restored.is_terminated(_make_ctx(gen=1)) is False
    assert restored.is_terminated(_make_ctx(gen=2)) is True


def test_a_pickle_with_only_the_composed_condition_decides_through_it() -> None:
    saved = Termination.__new__(Termination)
    saved.__dict__.update({"_condition": TerminationCondition(_gen_two)})
    restored = pickle.loads(pickle.dumps(saved))
    assert "_condition" not in vars(restored)
    assert len(restored.conditions) == 1
    assert restored.is_terminated(_make_ctx(gen=1)) is False
    assert restored.is_terminated(_make_ctx(gen=2)) is True


class _LabelledTermination(Termination):
    __slots__ = ("label",)

    def __init__(self, label: str) -> None:
        super().__init__(max_gen(2))
        self.label = label


class _OwnTermination(Termination):
    def __init__(self, label: str) -> None:
        self.label = label

    def is_terminated(self, state) -> bool:
        return state.gen >= 2


@pytest.mark.parametrize("kind", [_LabelledTermination, _OwnTermination])
@pytest.mark.parametrize(
    "restore",
    [lambda t: pickle.loads(pickle.dumps(t)), copy.copy, copy.deepcopy],
)
def test_a_subclass_with_its_own_state_restores(kind, restore) -> None:
    restored = restore(kind("x"))
    assert restored.label == "x"
    assert restored.is_terminated(_make_ctx(gen=1)) is False
    assert restored.is_terminated(_make_ctx(gen=2)) is True


def test_a_pickled_f_target_decides_on_both_sides() -> None:
    restored = pickle.loads(pickle.dumps(f_target(0.5)))
    assert restored(_make_obj_ctx([0.25], weight=-1.0)) is True
    assert restored(_make_obj_ctx([0.75], weight=-1.0)) is False
    assert restored(_make_obj_ctx([0.75], weight=1.0)) is True
    assert restored(_make_obj_ctx([0.25], weight=1.0)) is False


def test_a_pickled_stalled_condition_keeps_its_history() -> None:
    condition = stalled(2)
    assert condition(_make_obj_ctx([1.0], gen=1)) is False
    restored = pickle.loads(pickle.dumps(condition))
    assert restored(_make_obj_ctx([1.0], gen=3)) is True
    assert condition(_make_obj_ctx([1.0], gen=3)) is True


def test_condition_builds_a_new_left_associated_view_on_each_read() -> None:
    termination = Termination(max_fe(100), max_gen(50), max_steps(10))
    first = termination.condition
    second = termination.condition
    assert first is not second
    assert first.left.left is termination.conditions[0]
    assert first.left.right is termination.conditions[1]
    assert first.right is termination.conditions[2]
    for fe, gen, step in ((0, 0, 0), (0, 50, 0), (0, 0, 10), (100, 0, 0)):
        ctx = _make_ctx(fe=fe, gen=gen, step=step)
        assert first(ctx) is termination.is_terminated(ctx)


def test_passing_several_conditions_does_not_consult_an_or_override() -> None:
    calls: list[str] = []

    class Swapped(TerminationCondition):
        def __or__(self, other):
            return TerminationCondition(lambda ctx: calls.append("override") or False)

    left = Swapped(lambda ctx: calls.append("left") or True)
    right = TerminationCondition(lambda ctx: calls.append("right") or False)
    termination = Termination(left, right)
    assert termination.is_terminated(_make_ctx()) is True
    assert calls == ["left"]
    assert termination.condition(_make_ctx()) is True
    assert calls == ["left", "left"]
    calls.clear()
    assert Termination(left | right).is_terminated(_make_ctx()) is False
    assert calls == ["override"]


def test_a_stop_iteration_from_a_predicate_propagates() -> None:
    error = StopIteration("predicate exhausted")

    def exhausted(ctx):
        raise error

    for termination in (
        Termination(exhausted),
        Termination(~TerminationCondition(exhausted)),
    ):
        with pytest.raises(StopIteration) as raised:
            termination.is_terminated(_make_ctx())
        assert raised.value is error


def test_a_pickled_composition_keeps_its_decision() -> None:
    condition = stalled(1)
    assert condition(_make_obj_ctx([1.0], gen=0)) is False
    restored = pickle.loads(pickle.dumps(condition | max_fe(100)))
    assert restored(_make_obj_ctx([1.0], gen=1)) is True


# ===========================================================================
# Termination classmethod Tests (any_of / all_of / not_)
# ===========================================================================
class TestTerminationClassMethods:
    """Tests for Termination.any_of / all_of / not_."""

    def test_any_of_or_logic(self) -> None:
        t = Termination.any_of(max_fe(100), max_gen(50))
        assert t.is_terminated(_make_ctx(fe=10, gen=10)) is False
        assert t.is_terminated(_make_ctx(fe=100, gen=10)) is True

    def test_all_of_and_logic(self) -> None:
        t = Termination.all_of(max_fe(100), max_gen(50))
        assert t.is_terminated(_make_ctx(fe=100, gen=10)) is False
        assert t.is_terminated(_make_ctx(fe=100, gen=50)) is True

    def test_all_of_single_condition(self) -> None:
        t = Termination.all_of(max_fe(100))
        assert t.is_terminated(_make_ctx(fe=99)) is False
        assert t.is_terminated(_make_ctx(fe=100)) is True

    def test_all_of_no_conditions_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError, match="At least one"):
            Termination.all_of()

    def test_not_negates(self) -> None:
        t = Termination.not_(max_gen(50))
        assert t.is_terminated(_make_ctx(gen=10)) is True
        assert t.is_terminated(_make_ctx(gen=50)) is False

    def test_not_accepts_plain_callable(self) -> None:
        t = Termination.not_(lambda ctx: ctx.fe >= 100)
        assert t.is_terminated(_make_ctx(fe=10)) is True
        assert t.is_terminated(_make_ctx(fe=100)) is False

    def test_returns_termination_instance(self) -> None:
        assert isinstance(Termination.any_of(max_fe(100)), Termination)
        assert isinstance(Termination.all_of(max_fe(100)), Termination)
        assert isinstance(Termination.not_(max_fe(100)), Termination)


# ===========================================================================
# f_target Tests
# ===========================================================================
class TestFTarget:
    """Tests for the f_target factory function."""

    def test_returns_termination_condition(self) -> None:
        assert isinstance(f_target(1e-6), TerminationCondition)

    def test_minimize_not_reached(self) -> None:
        cond = f_target(1e-6)
        assert cond(_make_obj_ctx([0.5, 0.1], weight=-1.0)) is False

    def test_minimize_reached(self) -> None:
        cond = f_target(1e-6)
        assert cond(_make_obj_ctx([0.5, 1e-9], weight=-1.0)) is True

    def test_maximize_not_reached(self) -> None:
        cond = f_target(100.0)
        assert cond(_make_obj_ctx([10.0, 50.0], weight=1.0)) is False

    def test_maximize_reached(self) -> None:
        cond = f_target(100.0)
        assert cond(_make_obj_ctx([10.0, 150.0], weight=1.0)) is True

    def test_empty_archive_returns_false(self) -> None:
        cond = f_target(1e-6)
        assert cond(_make_obj_ctx([], weight=-1.0)) is False

    def test_infeasible_target_does_not_stop(self) -> None:
        constraint = InequalityConstraint(lambda x: float(x[0]))
        cond = f_target(0.1)
        ctx = _make_obj_ctx(
            [0.05],
            cv_values=[0.2],
            g_values=[[0.2]],
            constraints=[constraint],
        )
        assert cond(ctx) is False

    def test_best_feasible_value_ignores_lower_infeasible_objective(self) -> None:
        constraint = InequalityConstraint(lambda x: float(x[0]))
        cond = f_target(0.1)
        ctx = _make_obj_ctx(
            [0.01, 0.2],
            cv_values=[0.2, 0.0],
            g_values=[[0.2], [0.0]],
            constraints=[constraint],
        )
        assert cond(ctx) is False
        improved = _make_obj_ctx(
            [0.01, 0.05],
            cv_values=[0.2, 0.0],
            g_values=[[0.2], [0.0]],
            constraints=[constraint],
        )
        assert cond(improved) is True

    def test_no_feasible_row_never_stops(self) -> None:
        constraint = InequalityConstraint(lambda x: float(x[0]))
        cond = f_target(1000.0)
        ctx = _make_obj_ctx(
            [0.01],
            cv_values=[0.2],
            g_values=[[0.2]],
            constraints=[constraint],
        )
        assert cond(ctx) is False


# ===========================================================================
# stalled Tests
# ===========================================================================
class TestStalled:
    """Tests for the stalled factory function."""

    def test_returns_termination_condition(self) -> None:
        assert isinstance(stalled(5), TerminationCondition)

    def test_terminates_after_window(self) -> None:
        cond = stalled(3)
        # First call sets the baseline best; no improvement afterwards.
        assert cond(_make_obj_ctx([1.0], weight=-1.0, gen=0)) is False
        assert cond(_make_obj_ctx([1.0], weight=-1.0, gen=1)) is False
        assert cond(_make_obj_ctx([1.0], weight=-1.0, gen=2)) is False
        assert cond(_make_obj_ctx([1.0], weight=-1.0, gen=3)) is True

    def test_improvement_resets_counter(self) -> None:
        cond = stalled(2)
        assert cond(_make_obj_ctx([1.0], weight=-1.0, gen=0)) is False
        assert cond(_make_obj_ctx([1.0], weight=-1.0, gen=1)) is False
        # Improvement (lower is better when minimizing) resets the stall gen.
        assert cond(_make_obj_ctx([0.5], weight=-1.0, gen=2)) is False
        assert cond(_make_obj_ctx([0.5], weight=-1.0, gen=4)) is True

    def test_empty_archive_returns_false(self) -> None:
        cond = stalled(3)
        assert cond(_make_obj_ctx([], weight=-1.0, gen=10)) is False

    def test_before_first_feasible_row_does_not_record_or_stop(self) -> None:
        constraint = InequalityConstraint(lambda x: float(x[0]))
        cond = stalled(1)
        assert isinstance(cond, _Stalled)
        for gen, f_value in ((0, 10.0), (1, 5.0), (2, 5.0)):
            ctx = _make_obj_ctx(
                [f_value],
                gen=gen,
                cv_values=[0.5],
                g_values=[[0.5]],
                constraints=[constraint],
            )
            assert cond(ctx) is False
            assert cond._best is None
            assert cond._stall_gen is None

    def test_feasible_rows_start_and_advance_the_stall_history(self) -> None:
        constraint = InequalityConstraint(lambda x: float(x[0]))
        cond = stalled(2)
        assert isinstance(cond, _Stalled)
        infeasible = _make_obj_ctx(
            [0.0],
            gen=0,
            cv_values=[0.5],
            g_values=[[0.5]],
            constraints=[constraint],
        )
        assert cond(infeasible) is False
        first = _make_obj_ctx(
            [2.0],
            gen=1,
            cv_values=[0.0],
            g_values=[[0.0]],
            constraints=[constraint],
        )
        assert cond(first) is False
        assert (cond._best, cond._stall_gen) == (-2.0, 1)
        worse_infeasible = _make_obj_ctx(
            [2.0, 0.0],
            gen=2,
            cv_values=[0.0, 0.5],
            g_values=[[0.0], [0.5]],
            constraints=[constraint],
        )
        assert cond(worse_infeasible) is False
        assert (cond._best, cond._stall_gen) == (-2.0, 1)
        later = _make_obj_ctx(
            [2.0, 0.0],
            gen=3,
            cv_values=[0.0, 0.5],
            g_values=[[0.0], [0.5]],
            constraints=[constraint],
        )
        assert cond(later) is True


# ===========================================================================
# Registry integration: to_spec()/build() round-tripping
# ===========================================================================
class TestRegistryIntegration:
    """Factories record a _registry_spec; Termination keeps the original
    conditions tuple, so both are serializable via Registry.to_spec()/build()."""

    @pytest.mark.parametrize(
        "name", ["max_fe", "max_gen", "max_steps", "f_target", "stalled"]
    )
    def test_factories_are_registered(self, name) -> None:
        assert get(f"termination.{name}").__name__ == name

    def test_termination_is_registered(self) -> None:
        assert get("termination.Termination") is Termination

    @pytest.mark.parametrize(
        ("factory", "kwargs"),
        [
            (max_fe, {"value": 100}),
            (max_gen, {"value": 50}),
            (max_steps, {"value": 50}),
            (f_target, {"value": 1e-6}),
            (stalled, {"window": 5, "tol": 1e-8}),
        ],
    )
    def test_factory_condition_spec_round_trips(self, factory, kwargs) -> None:
        cond = factory(**kwargs)
        rebuilt = build(to_spec(cond))
        assert isinstance(rebuilt, TerminationCondition)
        assert rebuilt.__qualname__ == cond.__qualname__

    @pytest.mark.parametrize(
        ("factory", "params", "expected"),
        [
            (
                max_fe,
                {"value": 100},
                {"type": "termination.max_fe", "params": {"value": 100}},
            ),
            (
                max_gen,
                {"value": 50},
                {"type": "termination.max_gen", "params": {"value": 50}},
            ),
            (
                max_steps,
                {"value": 7},
                {"type": "termination.max_steps", "params": {"value": 7}},
            ),
            (
                f_target,
                {"value": 1e-6},
                {"type": "termination.f_target", "params": {"value": 1e-6}},
            ),
            (
                stalled,
                {"window": 5, "tol": 0.25},
                {"type": "termination.stalled", "params": {"window": 5, "tol": 0.25}},
            ),
        ],
    )
    def test_a_leaf_spec_names_its_factory_and_thresholds(
        self, factory, params, expected
    ) -> None:
        assert to_spec(factory(**params)) == expected

    @pytest.mark.parametrize(
        ("factory", "params", "change", "expected"),
        [
            (max_fe, {"value": 100}, {"value": 200}, {"value": 200}),
            (max_gen, {"value": 50}, {"value": 10}, {"value": 10}),
            (max_steps, {"value": 7}, {"value": 3}, {"value": 3}),
            (f_target, {"value": 1e-6}, {"value": 0.5}, {"value": 0.5}),
            (
                stalled,
                {"window": 5, "tol": 0.25},
                {"window": 2, "tol": 1e-4},
                {"window": 2, "tol": 1e-4},
            ),
        ],
    )
    def test_a_leaf_spec_follows_a_threshold_change(
        self, factory, params, change, expected
    ) -> None:
        condition = factory(**params)
        condition.set_params(**change)
        assert to_spec(condition)["params"] == expected

    @pytest.mark.parametrize(
        "composed",
        [
            max_fe(100) | max_gen(50),
            max_fe(100) & ~max_gen(50),
            ~(max_fe(100) | max_gen(50)),
        ],
        ids=["or", "and-not", "not-or"],
    )
    def test_a_combination_round_trips_through_its_spec(self, composed) -> None:
        rebuilt = build(to_spec(composed))
        assert isinstance(rebuilt, TerminationCondition)
        assert rebuilt.__qualname__ == composed.__qualname__
        for fe, gen in ((0, 0), (100, 0), (0, 50), (100, 50)):
            assert rebuilt(_make_ctx(fe=fe, gen=gen)) is composed(
                _make_ctx(fe=fe, gen=gen)
            )

    def test_a_combination_with_a_shared_operand_has_no_spec(self) -> None:
        condition = stalled(1)
        with pytest.raises(ValidationError, match="shares an object"):
            to_spec(condition | condition)

    def test_a_combination_with_a_plain_callable_has_no_spec(self) -> None:
        with pytest.raises(ValidationError):
            to_spec(max_fe(100) | (lambda ctx: ctx.gen >= 5))

    def test_raw_lambda_condition_has_no_spec(self) -> None:
        cond = TerminationCondition(lambda ctx: ctx.fe >= 10)
        with pytest.raises(ValidationError):
            to_spec(cond)

    def test_termination_single_condition_round_trips(self) -> None:
        t = Termination(max_fe(200))
        spec = to_spec(t)
        assert spec == {
            "type": "termination.Termination",
            "params": [{"type": "termination.max_fe", "params": {"value": 200}}],
        }
        rebuilt = build(spec)
        assert isinstance(rebuilt, Termination)
        assert rebuilt.is_terminated(_make_ctx(fe=200)) is True
        assert rebuilt.is_terminated(_make_ctx(fe=199)) is False

    def test_termination_multiple_conditions_round_trip(self) -> None:
        t = Termination(max_fe(100), max_gen(50))
        rebuilt = build(to_spec(t))
        assert isinstance(rebuilt, Termination)
        assert len(rebuilt.conditions) == 2
        assert rebuilt.is_terminated(_make_ctx(fe=10, gen=50)) is True
        assert rebuilt.is_terminated(_make_ctx(fe=10, gen=10)) is False

    def test_termination_with_max_steps_round_trips(self) -> None:
        rebuilt = build(to_spec(Termination(max_steps(3))))

        assert isinstance(rebuilt, Termination)
        assert rebuilt.is_terminated(_make_ctx(step=3)) is True
        assert rebuilt.is_terminated(_make_ctx(step=2)) is False

    def test_termination_with_unspecced_condition_raises(self) -> None:
        t = Termination(max_fe(100), lambda ctx: ctx.fe >= 10)
        with pytest.raises(ValidationError):
            to_spec(t)

    def test_all_of_composition_round_trips(self) -> None:
        termination = Termination.all_of(max_fe(100), max_gen(50))
        rebuilt = build(to_spec(termination))
        assert isinstance(rebuilt, Termination)
        assert rebuilt.is_terminated(_make_ctx(fe=100, gen=10)) is False
        assert rebuilt.is_terminated(_make_ctx(fe=100, gen=50)) is True
        restored = pickle.loads(pickle.dumps(termination))
        assert restored.is_terminated(_make_ctx(fe=100, gen=50)) is True


@pytest.mark.parametrize("factory", [max_fe, max_gen, max_steps])
@pytest.mark.parametrize("bad", [-1, 1.5, float("nan"), float("inf"), True, "1"])
def test_count_terminations_refuse_invalid_values(factory, bad) -> None:
    with pytest.raises(ValidationError) as raised:
        factory(bad)
    message = str(raised.value)
    assert factory.__name__ in message
    assert repr(bad) in message
    assert ">= 0" in message


@pytest.mark.parametrize("factory", [max_fe, max_gen, max_steps])
def test_count_terminations_accept_integral_floats_and_update_checked(factory) -> None:
    condition = factory(3.0)
    assert condition.value == 3
    with pytest.raises(ValidationError, match=">= 0"):
        condition.set_params(value=-1)
    assert condition.value == 3


@pytest.mark.parametrize("window", [0, -1, 1.5, float("nan"), float("inf"), True])
def test_stalled_refuses_invalid_window(window) -> None:
    with pytest.raises(ValidationError) as raised:
        stalled(window)
    assert "window" in str(raised.value) and ">= 1" in str(raised.value)


@pytest.mark.parametrize("tol", [float("nan"), float("inf"), -1.0, True])
def test_stalled_refuses_invalid_tolerance(tol) -> None:
    with pytest.raises(ValidationError) as raised:
        stalled(2, tol)
    assert "tol" in str(raised.value)


def test_stalled_runtime_update_is_checked() -> None:
    condition = cast(_Stalled, stalled(2, 0.5))
    with pytest.raises(ValidationError, match="window"):
        condition.set_params(window=0)
    with pytest.raises(ValidationError, match="tol"):
        condition.set_params(tol=-1.0)
    assert (condition.window, condition.tol) == (2, 0.5)
    condition.set_params(window=3, tol=0.0)
    assert (condition.window, condition.tol) == (3, 0.0)


@pytest.mark.parametrize("value", [float("nan"), True])
def test_f_target_refuses_nan_and_non_numbers(value) -> None:
    with pytest.raises(ValidationError, match="f_target"):
        f_target(value)
    condition = f_target(1.0)
    with pytest.raises(ValidationError, match="f_target"):
        condition.set_params(value=value)
    assert getattr(condition, "value") == 1.0


def test_stalled_accepts_an_integral_float_and_stores_an_int() -> None:
    condition = cast(_Stalled, stalled(10.0))
    assert condition.window == 10
    assert type(condition.window) is int


def test_stalled_parameter_change_validates_all_before_assigning() -> None:
    condition = cast(_Stalled, stalled(2, 0.5))
    with pytest.raises(ValidationError, match="tol"):
        condition.set_params(window=3, tol=-1.0)
    assert (condition.window, condition.tol) == (2, 0.5)
    with pytest.raises(ValidationError, match="window"):
        condition.set_params(window=0, tol=0.0)
    assert (condition.window, condition.tol) == (2, 0.5)
