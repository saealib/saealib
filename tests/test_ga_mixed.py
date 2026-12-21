"""Tests for GA with mixed-variable routing."""

from __future__ import annotations

import copy
import pickle
import threading

import numpy as np
import pytest
from _algorithm_boundary import ask as algorithm_ask

# tests/ has no __init__.py, so pytest's default (prepend) import mode puts
# tests/ itself on sys.path -- this makes test_operators.py importable as a
# top-level module from any other file under tests/, the same way it is
# from within test_operators.py.
from test_operators import _MutationUnbatched

from saealib import (
    GA,
    CategoricalVariable,
    ConfigurationError,
    ContinuousVariable,
    DirectStrategy,
    EvaluateAll,
    IntegerVariable,
    Problem,
    TrueOnlyFeedback,
    ValidationError,
)
from saealib.algorithms.ga import (
    _crossover_pairs,
    _mutate_candidates,
    _route_crossover,
    _route_mutation,
)
from saealib.component import build_tree, capture_configuration
from saealib.crossover import (
    CrossoverCategorical,
    CrossoverIntegerSBX,
    CrossoverSBX,
)
from saealib.crossover.crossover import Crossover
from saealib.mutation import (
    MutationCategorical,
    MutationIntegerUniform,
    MutationPolynomial,
    MutationUniform,
)
from saealib.registry import build, to_spec
from saealib.selection import (
    TournamentSelection,
    TruncationSelection,
)


def _make_ga(**kwargs):
    return GA(
        crossover=CrossoverSBX(1.0, eta=20.0),
        mutation=MutationPolynomial(eta=20.0, prob_var=0.1),
        parent_selection=TournamentSelection(2),
        survivor_selection=TruncationSelection(),
        **kwargs,
    )


def _make_problem_mixed():
    variables = [
        ContinuousVariable(0.0, 1.0),
        IntegerVariable(0, 9),
        CategoricalVariable(["a", "b", "c"]),
    ]
    return Problem(
        func=lambda x: np.array([x[0]]),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=variables,
    )


def _make_problem_continuous():
    return Problem(
        func=lambda x: np.array([x[0]]),
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0, 0.0],
        ub=[1.0, 1.0, 1.0],
    )


# ---------------------------------------------------------------------------
# Stub crossovers with non-default n_children / n_parents
# ---------------------------------------------------------------------------


class _CrossoverN1C(Crossover):
    """n_children=1 stub."""

    n_children = 1

    def __init__(self):
        self.prob = 1.0

    def crossover(self, parent, bounds=None, rng=np.random.default_rng()):
        return parent[:1].copy()

    def crossover_batch(self, parents_batch, bounds=None, rng=np.random.default_rng()):
        return parents_batch[:, :1, :].copy()


class _CrossoverP3(Crossover):
    """n_parents=3 stub."""

    n_parents = 3

    def __init__(self):
        self.prob = 1.0

    def crossover(self, parent, bounds=None, rng=np.random.default_rng()):
        return parent[:2].copy()

    def crossover_batch(self, parents_batch, bounds=None, rng=np.random.default_rng()):
        return parents_batch[:, :2, :].copy()


# ---------------------------------------------------------------------------
# GA constructor defaults
# ---------------------------------------------------------------------------


class TestGADefaults:
    def test_default_integer_crossover_type(self):
        ga = _make_ga()
        assert isinstance(ga.integer_crossover, CrossoverIntegerSBX)

    def test_default_integer_mutation_type(self):
        ga = _make_ga()
        assert isinstance(ga.integer_mutation, MutationIntegerUniform)

    def test_default_categorical_crossover_type(self):
        ga = _make_ga()
        assert isinstance(ga.categorical_crossover, CrossoverCategorical)

    def test_default_categorical_mutation_type(self):
        ga = _make_ga()
        assert isinstance(ga.categorical_mutation, MutationCategorical)

    def test_default_integer_crossover_rate_inherits(self):
        ga = _make_ga()
        assert ga.integer_crossover.prob == pytest.approx(1.0)

    def test_default_categorical_crossover_rate_inherits(self):
        ga = _make_ga()
        assert ga.categorical_crossover.prob == pytest.approx(1.0)

    def test_default_integer_mutation_rate_inherits(self):
        ga = _make_ga()
        assert ga.integer_mutation.prob_var == pytest.approx(0.1)

    def test_default_categorical_mutation_rate_inherits(self):
        ga = _make_ga()
        assert ga.categorical_mutation.prob_var == pytest.approx(0.1)

    def test_default_typed_operators_follow_source_rate_changes(self):
        ga = _make_ga()
        ga.crossover.prob = 0.25
        ga.mutation.prob_var = 0.2

        assert ga.integer_crossover.prob == pytest.approx(0.25)
        assert ga.categorical_crossover.prob == pytest.approx(0.25)
        assert ga.integer_mutation.prob_var == pytest.approx(0.2)
        assert ga.categorical_mutation.prob_var == pytest.approx(0.2)

    def test_explicit_typed_operators_keep_their_own_rates(self):
        integer_crossover = CrossoverIntegerSBX(0.4, eta=10.0)
        categorical_crossover = CrossoverCategorical(0.3)
        integer_mutation = MutationIntegerUniform(0.8, prob_var=0.6)
        categorical_mutation = MutationCategorical(0.7, prob_var=0.5)
        ga = _make_ga(
            integer_crossover=integer_crossover,
            categorical_crossover=categorical_crossover,
            integer_mutation=integer_mutation,
            categorical_mutation=categorical_mutation,
        )

        ga.crossover.prob = 0.1
        ga.mutation.prob_var = 0.05

        assert ga.integer_crossover is integer_crossover
        assert ga.integer_crossover.prob == pytest.approx(0.4)
        assert ga.categorical_crossover is categorical_crossover
        assert ga.categorical_crossover.prob == pytest.approx(0.3)
        assert ga.integer_mutation is integer_mutation
        assert ga.integer_mutation.prob_var == pytest.approx(0.6)
        assert ga.categorical_mutation is categorical_mutation
        assert ga.categorical_mutation.prob_var == pytest.approx(0.5)

        partial = _make_ga(integer_crossover=CrossoverIntegerSBX(0.4, eta=10.0))
        partial.crossover.prob = 0.25
        assert partial.integer_crossover.prob == pytest.approx(0.4)
        assert partial.categorical_crossover.prob == pytest.approx(0.25)

    def test_default_typed_operators_follow_replaced_slots(self):
        ga = _make_ga()
        ga.crossover = CrossoverSBX(0.25, eta=10.0)
        ga.mutation = MutationUniform(prob_var=0.35)

        assert ga.integer_crossover.prob == pytest.approx(0.25)
        assert ga.categorical_crossover.prob == pytest.approx(0.25)
        assert ga.integer_mutation.prob_var == pytest.approx(0.35)
        assert ga.categorical_mutation.prob_var == pytest.approx(0.35)

    def test_a_copied_default_typed_operator_keeps_reading_its_rate(self):
        ga = _make_ga()
        ga.crossover.prob = 0.25
        ga.mutation.prob_var = 0.2

        for operator in (ga.integer_crossover, ga.categorical_crossover):
            assert copy.deepcopy(operator).prob == pytest.approx(0.25)
        for operator in (ga.integer_mutation, ga.categorical_mutation):
            assert copy.deepcopy(operator).prob_var == pytest.approx(0.2)

    def test_default_typed_operators_are_omitted_from_specs(self):
        ga = _make_ga()
        spec = to_spec(ga)
        assert not {
            "integer_crossover",
            "integer_mutation",
            "categorical_crossover",
            "categorical_mutation",
        } & set(spec["params"])

        rebuilt = build(spec)
        rebuilt.crossover.prob = 0.25
        rebuilt.mutation.prob_var = 0.2
        assert rebuilt.integer_crossover.prob == pytest.approx(0.25)
        assert rebuilt.categorical_crossover.prob == pytest.approx(0.25)
        assert rebuilt.integer_mutation.prob_var == pytest.approx(0.2)
        assert rebuilt.categorical_mutation.prob_var == pytest.approx(0.2)
        assert capture_configuration(build_tree(ga)).unverified == ()

    def test_explicit_typed_operators_and_rate_overrides_are_serialized(self):
        explicit = _make_ga(integer_crossover=CrossoverIntegerSBX(0.4, eta=10.0))
        explicit_spec = to_spec(explicit)
        assert explicit_spec["params"]["integer_crossover"]["params"]["prob"] == (
            pytest.approx(0.4)
        )
        assert "categorical_crossover" not in explicit_spec["params"]

        overridden = _make_ga()
        overridden.integer_crossover.prob = 0.3
        overridden.crossover.prob = 0.9
        assert overridden.integer_crossover.prob == pytest.approx(0.3)
        overridden_spec = to_spec(overridden)
        assert overridden_spec["params"]["integer_crossover"]["params"]["prob"] == (
            pytest.approx(0.3)
        )

    @pytest.mark.parametrize(
        "change",
        [
            pytest.param(
                lambda ga: setattr(ga.integer_crossover, "eta", 42.0),
                id="integer_crossover_eta",
            ),
            pytest.param(
                lambda ga: setattr(ga.integer_crossover, "prob_var", 0.4),
                id="integer_crossover_prob_var",
            ),
            pytest.param(
                lambda ga: setattr(ga.integer_mutation, "prob", 0.6),
                id="integer_mutation_prob",
            ),
            pytest.param(
                lambda ga: setattr(ga.categorical_mutation, "prob", 0.6),
                id="categorical_mutation_prob",
            ),
        ],
    )
    def test_changed_following_default_operator_is_refused_to_serialize(self, change):
        ga = _make_ga()
        change(ga)

        with pytest.raises(ValidationError, match="follows the current rate"):
            to_spec(ga)

    def test_a_handed_off_default_typed_operator_is_fixed_for_the_recipient(self):
        ga = _make_ga()
        ga.crossover.prob = 0.9
        handed = ga.integer_crossover
        other = GA(
            crossover=CrossoverSBX(0.1, eta=20.0),
            mutation=MutationPolynomial(eta=20.0, prob_var=0.3),
            parent_selection=TournamentSelection(2),
            survivor_selection=TruncationSelection(),
            integer_crossover=handed,
        )

        assert other.integer_crossover is not handed
        assert handed.prob == pytest.approx(0.9)
        assert other.integer_crossover.prob == pytest.approx(0.9)

        ga.crossover.prob = 0.45
        assert ga.integer_crossover.prob == pytest.approx(0.45)
        assert other.integer_crossover.prob == pytest.approx(0.9)

        other.crossover.prob = 0.7
        assert other.integer_crossover.prob == pytest.approx(0.9)

    def test_copied_default_typed_operators_survive_uncopyable_ga_children(self):
        ga = _make_ga()
        ga.crossover.prob = 0.25
        ga.mutation.prob_var = 0.2
        ga.parent_selection._lock = threading.Lock()

        for operator, attribute, expected in (
            (ga.integer_crossover, "prob", 0.25),
            (ga.categorical_crossover, "prob", 0.25),
            (ga.integer_mutation, "prob_var", 0.2),
            (ga.categorical_mutation, "prob_var", 0.2),
        ):
            copied = copy.deepcopy(operator)
            restored = pickle.loads(pickle.dumps(operator))
            assert getattr(copied, attribute) == pytest.approx(expected)
            assert getattr(restored, attribute) == pytest.approx(expected)

    def test_copied_ga_keeps_default_typed_operators_following(self):
        ga = _make_ga()
        for clone in (
            copy.deepcopy(ga),
            pickle.loads(pickle.dumps(ga)),
            build(to_spec(ga)),
        ):
            clone.crossover.prob = 0.31
            clone.mutation.prob_var = 0.24
            assert clone.integer_crossover.prob == pytest.approx(0.31)
            assert clone.categorical_crossover.prob == pytest.approx(0.31)
            assert clone.integer_mutation.prob_var == pytest.approx(0.24)
            assert clone.categorical_mutation.prob_var == pytest.approx(0.24)

    def test_custom_integer_crossover(self):
        custom = CrossoverIntegerSBX(0.5, eta=5.0)
        ga = _make_ga(integer_crossover=custom)
        assert ga.integer_crossover is custom

    def test_custom_categorical_mutation(self):
        custom = MutationCategorical(0.3)
        ga = _make_ga(categorical_mutation=custom)
        assert ga.categorical_mutation is custom

    def test_integer_crossover_n_children_mismatch_raises(self):
        with pytest.raises(ConfigurationError, match=r"integer_crossover\.n_children"):
            _make_ga(integer_crossover=_CrossoverN1C())

    def test_categorical_crossover_n_children_mismatch_raises(self):
        with pytest.raises(
            ConfigurationError, match=r"categorical_crossover\.n_children"
        ):
            _make_ga(categorical_crossover=_CrossoverN1C())

    def test_integer_crossover_n_parents_mismatch_raises(self):
        with pytest.raises(ConfigurationError, match=r"integer_crossover\.n_parents"):
            _make_ga(integer_crossover=_CrossoverP3())

    def test_categorical_crossover_n_parents_mismatch_raises(self):
        with pytest.raises(
            ConfigurationError, match=r"categorical_crossover\.n_parents"
        ):
            _make_ga(categorical_crossover=_CrossoverP3())


# ---------------------------------------------------------------------------
# _route_crossover
# ---------------------------------------------------------------------------


class TestRouteCrossover:
    def setup_method(self):
        self.rng = np.random.default_rng(0)
        self.cont_op = CrossoverSBX(1.0, eta=20.0)
        self.int_op = CrossoverIntegerSBX(1.0, eta=20.0)
        self.cat_op = CrossoverCategorical(1.0)

    def test_fast_path_all_continuous(self):
        problem = _make_problem_continuous()
        parent = np.array([[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]])
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        result = _route_crossover(
            parent,
            problem.lb,
            problem.ub,
            rng1,
            problem,
            self.cont_op,
            self.int_op,
            self.cat_op,
        )
        expected = self.cont_op.crossover(parent, (problem.lb, problem.ub), rng=rng2)
        np.testing.assert_array_equal(result, expected)

    def test_mixed_output_shape(self):
        problem = _make_problem_mixed()
        parent = np.array([[0.5, 3.0, 1.0], [0.8, 7.0, 2.0]])
        result = _route_crossover(
            parent,
            problem.lb,
            problem.ub,
            self.rng,
            problem,
            self.cont_op,
            self.int_op,
            self.cat_op,
        )
        assert result.shape == (2, 3)

    def test_integer_dims_are_rounded(self):
        problem = _make_problem_mixed()
        rng = np.random.default_rng(0)
        for _ in range(20):
            parent = np.array([[0.5, 3.0, 1.0], [0.8, 7.0, 2.0]])
            result = _route_crossover(
                parent,
                problem.lb,
                problem.ub,
                rng,
                problem,
                self.cont_op,
                self.int_op,
                self.cat_op,
            )
            assert result[0, 1] == round(result[0, 1])
            assert result[1, 1] == round(result[1, 1])

    def test_categorical_dims_take_parent_value(self):
        problem = _make_problem_mixed()
        rng = np.random.default_rng(0)
        for _ in range(20):
            parent = np.array([[0.5, 3.0, 0.0], [0.8, 7.0, 2.0]])
            result = _route_crossover(
                parent,
                problem.lb,
                problem.ub,
                rng,
                problem,
                self.cont_op,
                self.int_op,
                self.cat_op,
            )
            assert result[0, 2] in {0.0, 2.0}
            assert result[1, 2] in {0.0, 2.0}

    def test_continuous_dims_not_integer(self):
        problem = _make_problem_mixed()
        rng = np.random.default_rng(1)
        parent = np.array([[0.1, 3.0, 1.0], [0.9, 7.0, 0.0]])
        results = [
            _route_crossover(
                parent,
                problem.lb,
                problem.ub,
                rng,
                problem,
                self.cont_op,
                self.int_op,
                self.cat_op,
            )
            for _ in range(30)
        ]
        cont_vals = np.array([r[:, 0] for r in results]).ravel()
        assert not np.all(cont_vals == np.round(cont_vals))


# ---------------------------------------------------------------------------
# _route_mutation
# ---------------------------------------------------------------------------


class TestRouteMutation:
    def setup_method(self):
        self.rng = np.random.default_rng(0)
        self.cont_op = MutationPolynomial(1.0, eta=20.0)
        self.int_op = MutationIntegerUniform(1.0)
        self.cat_op = MutationCategorical(1.0)

    def test_fast_path_all_continuous(self):
        problem = _make_problem_continuous()
        p = np.array([0.1, 0.5, 0.9])
        lb = problem.lb
        ub = problem.ub
        rng1 = np.random.default_rng(7)
        rng2 = np.random.default_rng(7)
        result = _route_mutation(
            p, lb, ub, rng1, problem, self.cont_op, self.int_op, self.cat_op
        )
        expected = self.cont_op.mutate(p, (lb, ub), rng=rng2)
        np.testing.assert_array_equal(result, expected)

    def test_mixed_output_shape(self):
        problem = _make_problem_mixed()
        p = np.array([0.5, 3.0, 1.0])
        result = _route_mutation(
            p,
            problem.lb,
            problem.ub,
            self.rng,
            problem,
            self.cont_op,
            self.int_op,
            self.cat_op,
        )
        assert result.shape == (3,)

    def test_integer_dim_rounded(self):
        problem = _make_problem_mixed()
        rng = np.random.default_rng(0)
        for _ in range(20):
            p = np.array([0.5, 3.0, 1.0])
            result = _route_mutation(
                p,
                problem.lb,
                problem.ub,
                rng,
                problem,
                self.cont_op,
                self.int_op,
                self.cat_op,
            )
            assert result[1] == round(result[1])

    def test_categorical_dim_valid_index(self):
        problem = _make_problem_mixed()
        rng = np.random.default_rng(0)
        for _ in range(20):
            p = np.array([0.5, 3.0, 1.0])
            result = _route_mutation(
                p,
                problem.lb,
                problem.ub,
                rng,
                problem,
                self.cont_op,
                self.int_op,
                self.cat_op,
            )
            assert result[2] in {0.0, 1.0, 2.0}


# ---------------------------------------------------------------------------
# GA.ask() end-to-end with mixed problem
# ---------------------------------------------------------------------------


class _NoopProvider:
    """Minimal provider that silently discards dispatched events."""

    def dispatch(self, event):
        pass


def _make_ctx_for(problem, n_pop=4, seed=42):
    from _algorithm_boundary import StandaloneState

    from saealib.population import (
        Archive,
        ParetoArchive,
        Population,
        PopulationAttribute,
    )

    dim = problem.dim
    n_obj = problem.n_obj
    attrs = [
        PopulationAttribute(name="x", dtype=np.float64, shape=(dim,)),
        PopulationAttribute(name="f", dtype=np.float64, shape=(n_obj,)),
        PopulationAttribute(name="g", dtype=np.float64, shape=(0,)),
        PopulationAttribute(name="cv", dtype=np.float64, shape=()),
    ]
    rng = np.random.default_rng(seed)
    pop = Population(attrs, init_capacity=n_pop + 2)
    arc = Archive(attrs, init_capacity=n_pop + 2)
    pareto_arc = ParetoArchive(
        attrs, init_capacity=n_pop + 2, direction=problem.direction
    )

    xs = problem.repair(rng.uniform(problem.lb, problem.ub, size=(n_pop, dim)))
    fs = np.zeros((n_pop, n_obj))
    pop.extend({"x": xs, "f": fs, "g": np.zeros((n_pop, 0)), "cv": np.zeros(n_pop)})
    arc.extend({"x": xs, "f": fs, "g": np.zeros((n_pop, 0)), "cv": np.zeros(n_pop)})

    return StandaloneState(
        problem=problem,
        population=pop,
        archive=arc,
        pareto_archive=pareto_arc,
        rng=np.random.default_rng(seed + 1),
    )


class TestGAMixedAsk:
    def test_ask_returns_correct_shape(self):
        problem = _make_problem_mixed()
        ga = _make_ga()
        ctx = _make_ctx_for(problem)
        offspring = algorithm_ask(ga, ctx, _NoopProvider(), n_offspring=4)
        assert offspring.get_array("x").shape == (4, 3)

    def test_ask_integer_dims_are_rounded(self):
        problem = _make_problem_mixed()
        ga = _make_ga()
        ctx = _make_ctx_for(problem, n_pop=8)
        offspring = algorithm_ask(ga, ctx, _NoopProvider(), n_offspring=10)
        x = offspring.get_array("x")
        np.testing.assert_array_equal(x[:, 1], np.round(x[:, 1]))

    def test_ask_categorical_dims_valid(self):
        problem = _make_problem_mixed()
        ga = _make_ga()
        ctx = _make_ctx_for(problem, n_pop=8)
        offspring = algorithm_ask(ga, ctx, _NoopProvider(), n_offspring=10)
        x = offspring.get_array("x")
        assert np.all((x[:, 2] >= 0) & (x[:, 2] <= 2))
        np.testing.assert_array_equal(x[:, 2], np.round(x[:, 2]))

    def test_ask_bounds_respected(self):
        problem = _make_problem_mixed()
        ga = _make_ga()
        ctx = _make_ctx_for(problem, n_pop=8)
        offspring = algorithm_ask(ga, ctx, _NoopProvider(), n_offspring=20)
        x = offspring.get_array("x")
        assert np.all(x >= problem.lb)
        assert np.all(x <= problem.ub)

    def test_batch_mutation_gates_variable_types_independently(self):
        def make_ga(continuous_prob):
            return GA(
                crossover=CrossoverSBX(0.0, eta=20.0),
                mutation=MutationUniform(continuous_prob, prob_var=1.0),
                integer_mutation=MutationIntegerUniform(0.0, prob_var=1.0),
                categorical_mutation=MutationCategorical(0.0, prob_var=1.0),
                parent_selection=TournamentSelection(2),
                survivor_selection=TruncationSelection(),
            )

        problem = _make_problem_mixed()
        active = algorithm_ask(
            make_ga(1.0),
            _make_ctx_for(problem, n_pop=8, seed=21),
            _NoopProvider(),
            n_offspring=10,
        )
        inactive = algorithm_ask(
            make_ga(0.0),
            _make_ctx_for(problem, n_pop=8, seed=21),
            _NoopProvider(),
            n_offspring=10,
        )
        active_x = active.get_array("x")
        inactive_x = inactive.get_array("x")

        assert np.all(active_x[:, 0] != inactive_x[:, 0])
        np.testing.assert_array_equal(active_x[:, 1:], inactive_x[:, 1:])

    def test_batch_mode_is_reproducible_for_mixed_problem(self):
        problem = _make_problem_mixed()
        first = algorithm_ask(
            _make_ga(),
            _make_ctx_for(problem, n_pop=8, seed=17),
            _NoopProvider(),
            n_offspring=10,
        )
        second = algorithm_ask(
            _make_ga(),
            _make_ctx_for(problem, n_pop=8, seed=17),
            _NoopProvider(),
            n_offspring=10,
        )
        np.testing.assert_array_equal(first.get_array("x"), second.get_array("x"))

    def test_ask_continuous_problem_shape(self):
        """All-continuous problem fast path returns correct shape."""
        problem = _make_problem_continuous()
        ga = _make_ga()
        ctx = _make_ctx_for(problem)
        offspring = algorithm_ask(ga, ctx, _NoopProvider(), n_offspring=4)
        assert offspring.get_array("x").shape == (4, 3)

    def test_ask_raises_when_primary_n_children_mutated(self):
        """Mutating crossover.n_children after init must raise ConfigurationError."""
        problem = _make_problem_mixed()
        ga = _make_ga()
        # Bypass __init__ validation by directly changing the attribute.
        ga.crossover.n_children = 1
        ctx = _make_ctx_for(problem)
        with pytest.raises(ConfigurationError, match=r"integer_crossover\.n_children"):
            algorithm_ask(ga, ctx, _NoopProvider())

    def test_ask_raises_when_integer_crossover_replaced_with_mismatched(self):
        """Replacing integer_crossover with a different n_children must raise."""
        problem = _make_problem_mixed()
        ga = _make_ga()
        # _CrossoverN1C has n_children=1; crossover has n_children=2.
        ga.integer_crossover = _CrossoverN1C()
        ctx = _make_ctx_for(problem)
        with pytest.raises(ConfigurationError, match=r"integer_crossover\.n_children"):
            algorithm_ask(ga, ctx, _NoopProvider())


# ---------------------------------------------------------------------------
# Fallback-loop interleaving order
# ---------------------------------------------------------------------------


class TestMutateCandidatesInterleaveOrder:
    """Keep mutation and post-mutation RNG draws interleaved per candidate.

    A post-mutation hook may consume RNG state, so changing the order changes
    the observable offspring. The test compares a seeded result with an
    independently interleaved reference and rejects a two-pass order.
    """

    def test_fallback_loop_matches_hand_written_interleaved_reference(self):
        def rng_consuming_hook(offspring, mutate_range, rng, ctx):
            # Visibly perturbs the output using a value drawn from rng, so
            # that a reordering of RNG draws changes the returned array.
            return offspring + rng.random() * 1e-3

        mutation = _MutationUnbatched(prob=0.5).with_post(rng_consuming_hook)

        ga = GA(
            crossover=CrossoverSBX(1.0, eta=20.0),
            mutation=mutation,
            parent_selection=TournamentSelection(2),
            survivor_selection=TruncationSelection(),
            variation_execution="sequential",
        )
        problem = _make_problem_continuous()
        lb, ub = problem.lb, problem.ub
        cand = np.random.default_rng(1).uniform(lb, ub, size=(6, problem.dim))

        ctx = _make_ctx_for(problem)
        ctx.rng = np.random.default_rng(2024)
        actual = _mutate_candidates(
            problem,
            cand.copy(),
            (problem.lb, problem.ub),
            mixed=True,
            variation_execution=ga.variation_execution,
            mutation=lambda: ga.mutation,
            integer_mutation=lambda: ga.integer_mutation,
            categorical_mutation=lambda: ga.categorical_mutation,
            operator_rng=lambda: ctx.rng,
            context=ctx,
        )
        assert mutation.batch_calls == 0

        ref_rng = np.random.default_rng(2024)
        expected = cand.copy()
        for i in range(len(expected)):
            expected[i] = mutation.mutate(expected[i], (lb, ub), rng=ref_rng)
            expected[i] = mutation.post_mutation(expected[i], (lb, ub), ref_rng, ctx)

        np.testing.assert_allclose(actual, expected)

        # Diagnostic-and-guard: recompute the *buggy* two-pass order (all
        # _route_mutation calls first, then all post_mutation calls) from
        # the same seed. If _mutate_candidates ever regressed to that
        # ordering, `actual` would match `wrong_order` instead of
        # `expected` -- this assertion is what would catch it, and is also
        # the empirical proof that _MutationUnbatched's one-draw mutate()
        # keeps this test capable of discriminating between the two orders
        # (a zero-draw mutate() would make wrong_order == expected too).
        wrong_rng = np.random.default_rng(2024)
        wrong_order = cand.copy()
        for i in range(len(wrong_order)):
            wrong_order[i] = mutation.mutate(wrong_order[i], (lb, ub), rng=wrong_rng)
        for i in range(len(wrong_order)):
            wrong_order[i] = mutation.post_mutation(
                wrong_order[i], (lb, ub), wrong_rng, ctx
            )
        assert not np.allclose(actual, wrong_order)


# ---------------------------------------------------------------------------
# GA explicit sequential dispatch regression
# ---------------------------------------------------------------------------


class _CustomSBX(CrossoverSBX):
    """Overrides only scalar crossover() with a no-op (returns the first
    n_children parents unchanged); crossover_batch is inherited from
    CrossoverSBX and would silently produce real SBX offspring instead if
    GA dispatched to it directly."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    def crossover(self, parent, bounds=None, rng=np.random.default_rng()):
        self.calls += 1
        return parent[: self.n_children].copy()


class _CustomMutation(MutationPolynomial):
    """Overrides only scalar mutate() with a no-op; mutate_batch is
    inherited from MutationPolynomial and would silently apply real
    polynomial mutation instead if GA dispatched to it directly."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    def mutate(self, p, mutate_range, rng=np.random.default_rng()):
        self.calls += 1
        return p.copy()


class TestGASequentialDispatch:
    def test_custom_crossover_scalar_override_is_actually_invoked(self):
        custom_crossover = _CustomSBX(1.0, eta=20.0)
        ga = GA(
            crossover=custom_crossover,
            mutation=MutationPolynomial(prob=0.0, eta=20.0, prob_var=0.0),
            parent_selection=TournamentSelection(2),
            survivor_selection=TruncationSelection(),
            variation_execution="sequential",
        )
        problem = _make_problem_continuous()
        ctx = _make_ctx_for(problem, n_pop=6)
        n_offspring = 8
        offspring = algorithm_ask(ga, ctx, _NoopProvider(), n_offspring=n_offspring)

        assert custom_crossover.calls > 0

        # crossover() is a no-op copy of the parents, so with mutation
        # disabled (prob=0.0) every offspring row must exactly equal some
        # row drawn from the initial population -- real SBX offspring
        # would essentially never coincide exactly with a parent.
        x = offspring.get_array("x")
        pop_x = ctx.population.get_array("x")
        for row in x:
            assert np.any(np.all(np.isclose(pop_x, row), axis=1))

    def test_custom_mutation_scalar_override_is_actually_invoked(self):
        custom_mutation = _CustomMutation(prob=1.0, eta=20.0, prob_var=1.0)
        ga = GA(
            # crossover disabled (prob=0.0) so offspring going into mutation
            # are exact copies of parents, isolating the mutation dispatch.
            crossover=CrossoverSBX(0.0, eta=20.0),
            mutation=custom_mutation,
            parent_selection=TournamentSelection(2),
            survivor_selection=TruncationSelection(),
            variation_execution="sequential",
        )
        problem = _make_problem_continuous()
        ctx = _make_ctx_for(problem, n_pop=6)
        n_offspring = 8
        offspring = algorithm_ask(ga, ctx, _NoopProvider(), n_offspring=n_offspring)

        assert custom_mutation.calls > 0

        # mutate() is a no-op copy, and crossover is disabled, so every
        # offspring row must exactly equal some row from the initial
        # population -- real polynomial mutation would essentially never
        # coincide exactly with a parent.
        x = offspring.get_array("x")
        pop_x = ctx.population.get_array("x")
        for row in x:
            assert np.any(np.all(np.isclose(pop_x, row), axis=1))


@pytest.mark.parametrize("mode", ["batch", "sequential"])
@pytest.mark.parametrize("wrapped", [True, False])
def test_mixed_post_hooks_process_only_produced_columns(mode, wrapped):
    from saealib.crossover import PostCrossover
    from saealib.mutation import PostMutation

    problem = _make_problem_mixed()
    ctx = _make_ctx_for(problem)
    ga = _make_ga(variation_execution=mode)
    calls = []

    context_rng = ctx.rng

    def hook(name, value):
        def apply(rows, inputs, rng, ctx=None):
            assert rows.shape[-1] == 1
            assert np.asarray(inputs).shape[-1] == 1
            assert rng is context_rng
            rng.random()
            calls.append(name)
            return np.full_like(rows, value)

        return apply

    for role, wrapper in (("crossover", PostCrossover), ("mutation", PostMutation)):
        for prefix, value in zip(
            ("", "integer_", "categorical_"), (0.25, 6, 2), strict=True
        ):
            name = prefix + role
            op = getattr(ga, name)
            fn = hook(name, value)
            setattr(ga, name, wrapper(op, [fn]) if wrapped else op.with_post(fn))
    parents = np.zeros((2, 2, 3))
    expected = np.tile([0.25, 6, 2], (4, 1))
    crossed = _crossover_pairs(
        problem,
        parents,
        (problem.lb, problem.ub),
        mixed=True,
        variation_execution=ga.variation_execution,
        crossover=lambda: ga.crossover,
        integer_crossover=lambda: ga.integer_crossover,
        categorical_crossover=lambda: ga.categorical_crossover,
        gate_rng=lambda: ctx.rng,
        operator_rng=lambda: ctx.rng,
        context=ctx,
    )
    np.testing.assert_array_equal(crossed, expected)
    mutated = _mutate_candidates(
        problem,
        np.zeros_like(crossed),
        (problem.lb, problem.ub),
        mixed=True,
        variation_execution=ga.variation_execution,
        mutation=lambda: ga.mutation,
        integer_mutation=lambda: ga.integer_mutation,
        categorical_mutation=lambda: ga.categorical_mutation,
        operator_rng=lambda: ctx.rng,
        context=ctx,
    )
    np.testing.assert_array_equal(mutated, expected)
    for role, count in (("crossover", 2), ("mutation", 4)):
        names = [prefix + role for prefix in ("", "integer_", "categorical_")]
        order = (
            [name for name in names for _ in range(count)]
            if mode == "batch"
            else names * count
        )
        assert [name for name in calls if name.endswith(role)] == order
    calls.clear()
    gate = ga.crossover.inner if wrapped else ga.crossover
    gate.prob = 0
    np.testing.assert_array_equal(
        _crossover_pairs(
            problem,
            parents,
            (problem.lb, problem.ub),
            mixed=True,
            variation_execution=ga.variation_execution,
            crossover=lambda: ga.crossover,
            integer_crossover=lambda: ga.integer_crossover,
            categorical_crossover=lambda: ga.categorical_crossover,
            gate_rng=lambda: ctx.rng,
            operator_rng=lambda: ctx.rng,
            context=ctx,
        ),
        parents.reshape(-1, 3),
    )
    assert not calls


def test_mixed_batch_override_delegates_hooks_to_archived_rows(
    checked_runtime,
):
    from saealib import LHSInitializer, Optimizer, max_gen

    class Delegating(MutationIntegerUniform):
        def post_mutation_batch(self, offspring_batch, mutate_range, rng, ctx=None):
            return super().post_mutation_batch(offspring_batch, mutate_range, rng, ctx)

    calls = []

    def post(row, bounds, rng, ctx):
        calls.append(row.shape)
        return np.full_like(row, 8)

    ga = _make_ga(integer_mutation=Delegating().with_post(post))
    optimizer = Optimizer(
        _make_problem_mixed(),
        strategy=DirectStrategy(
            algorithm=ga,
            evaluation_planner=EvaluateAll(),
            feedback_builder=TrueOnlyFeedback(),
        ),
        initializer=LHSInitializer(10, 5),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=7) as runtime:
        archive = runtime.run().archive
        offspring = archive.get_array("x")[10:]
        assert len(offspring) > 0
        assert np.all(offspring[:, 1] == 8)
        # Five requested offspring require three pairs before truncation.
        assert calls == [(1,)] * 6


def test_unused_integer_hook_is_refused_at_configuration():
    from saealib import Optimizer, max_gen

    ga = _make_ga(
        integer_mutation=MutationIntegerUniform().with_post(lambda row, *args: row)
    )
    with (
        pytest.raises(ConfigurationError, match="integer_mutation"),
        Optimizer(
            _make_problem_continuous(),
            strategy=DirectStrategy(
                algorithm=ga,
                evaluation_planner=EvaluateAll(),
                feedback_builder=TrueOnlyFeedback(),
            ),
            termination=max_gen(1),
        ).create_runtime(seed=7),
    ):
        pass


@pytest.mark.parametrize("role", ["crossover", "mutation"])
def test_inner_lifecycle_hooks_cannot_be_hidden_by_wrapper(role):
    from saealib.crossover import PostCrossover
    from saealib.mutation import PostMutation

    operator = getattr(_make_ga(), role).with_post(lambda rows, *args: rows)
    wrapper = PostCrossover if role == "crossover" else PostMutation
    with pytest.raises(ConfigurationError, match="with_post"):
        wrapper(operator)
