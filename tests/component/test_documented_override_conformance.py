"""Documented component overrides return effects through their role callers."""

from __future__ import annotations

import numpy as np
import pytest
from _support.strategy_builders import rbf_surrogate_manager

import saealib as sl
from saealib.acquisition import (
    AcquisitionFunction,
    AcquisitionResult,
    PointwiseAcquisition,
)
from saealib.algorithm import Algorithm
from saealib.component import runtime_parameters
from saealib.controller import Controller
from saealib.evaluation_planner import EvaluationPlan, EvaluationPlanner
from saealib.evaluator import EvaluationRequest, EvaluationResult, Serial
from saealib.initializer import Initializer
from saealib.population import Archive, Population, PopulationAttribute
from saealib.problem import Problem, ViolationAggregator
from saealib.repair import Repair
from saealib.strategy import OptimizationStrategy, Proposal
from saealib.surrogate import PredictedQuantity, Surrogate, SurrogatePrediction
from saealib.surrogate.manager import SurrogateManager
from saealib.surrogate.training_set import TrainingData, TrainingSet

CANDIDATES = np.array([[0.1], [0.2]])


_ROLE_EFFECT_ROWS = [
    ("crossover", "crossover_batch", "batch", 0.375),
    ("crossover", "crossover", "sequential", 0.375),
    ("mutation", "mutate_batch", "batch", 0.625),
    ("mutation", "mutate", "sequential", 0.625),
    ("parent_selection", "select", "batch", 0.5),
    ("survivor_selection", "select", "batch", "chosen_ids"),
    ("repair", "repair", "batch", "affine"),
    ("violation_aggregator", "aggregate", "batch", 4.25),
]


@pytest.mark.parametrize(
    ("role", "method", "execution", "expected", "strategy_kind"),
    [
        (*row, strategy_kind)
        for row in _ROLE_EFFECT_ROWS
        for strategy_kind in ("direct", "generation", "individual")
    ],
)
def test_role_effect_table_is_observed_downstream(
    checked_runtime,
    role: str,
    method: str,
    execution: str,
    expected: float | str,
    strategy_kind: str,
) -> None:
    calls: list[str] = []
    evaluated_x: list[np.ndarray] = []
    selected_parent_x: list[np.ndarray] = []
    repaired_inputs: list[np.ndarray] = []
    selected_survivor_ids: list[list[int]] = []
    truncation_ids: list[int] = []
    next_ask_ids: list[list[int]] = []

    if role == "crossover":

        class Probe(sl.crossover.BLXAlpha):
            if method == "crossover_batch":

                def crossover_batch(self, parents_batch, bounds=None, rng=None):
                    del bounds, rng
                    calls.append(method)
                    return np.full((len(parents_batch), 2, 1), float(expected))
            else:

                def crossover(self, parent, bounds=None, rng=None):
                    del bounds, rng
                    calls.append(method)
                    return np.full((2, 1), float(expected))

        crossover = Probe(prob=1.0, alpha=0.5)
    else:
        crossover = sl.crossover.BLXAlpha(prob=0.0, alpha=0.5)

    if role == "mutation":

        class Probe(sl.mutation.Uniform):
            if method == "mutate_batch":

                def mutate_batch(self, candidates_batch, mutate_range, rng=None):
                    del mutate_range, rng
                    calls.append(method)
                    return np.full_like(np.asarray(candidates_batch), float(expected))
            else:

                def mutate(self, p, mutate_range, rng=None):
                    del mutate_range, rng
                    calls.append(method)
                    return np.full_like(np.asarray(p), float(expected))

        mutation = Probe(prob=1.0, prob_var=1.0)
    else:
        mutation = sl.mutation.Uniform(prob=0.0, prob_var=0.0)

    if role == "parent_selection":

        class Parents(sl.parent_selection.Sequential):
            def select(self, population, n_pair, n_parents, rng=None, *, comparator):
                del rng, comparator
                indices = np.full(
                    (n_pair, n_parents), len(population) - 1, dtype=np.intp
                )
                selected_parent_x[:] = [
                    np.asarray(population.get_array("x")[-1]).copy()
                ]
                calls.append(method)
                return indices

        parents = Parents()
    else:
        parents = sl.parent_selection.Sequential()

    if role == "survivor_selection":

        class Survivors(sl.survivor_selection.Truncation):
            def select(
                self, pool, n_survivors, rng=None, *, first_child=None, comparator
            ):
                del rng
                indices = np.arange(len(pool) - n_survivors, len(pool), dtype=np.intp)
                selected = [int(value) for value in pool.get_array("id")[indices]]
                selected_survivor_ids.append(selected)
                default_indices = sl.survivor_selection.Truncation().select(
                    pool,
                    n_survivors,
                    comparator=comparator,
                    first_child=first_child,
                )
                truncation_ids[:] = [
                    int(value) for value in pool.get_array("id")[default_indices]
                ]
                calls.append(method)
                return indices

        survivors = Survivors()
    else:
        survivors = sl.survivor_selection.Truncation()

    if role == "repair":

        class RepairProbe(Repair):
            def repair(self, x, *, constraints, lb, ub):
                del constraints, lb, ub
                calls.append(method)
                assert np.asarray(x).ndim == 1
                repaired_inputs.append(np.asarray(x, dtype=float).copy())
                return np.asarray(x, dtype=float) * 0.25 + 0.25

        repair = RepairProbe()
    else:
        repair = None

    if role == "violation_aggregator":

        class Aggregator(ViolationAggregator):
            def aggregate(self, violations, x, g):
                del x, g
                calls.append(method)
                return np.full(len(violations), float(expected))

        aggregator = Aggregator()
        problem = sl.Problem(
            func=lambda x: float(np.sum(np.asarray(x, dtype=float))),
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-2.0],
            ub=[2.0],
            constraints=[
                sl.problem.InequalityConstraint(lambda x: float(np.asarray(x)[0]))
            ],
        )
    else:
        aggregator = None
        problem = _problem()

    class Algorithm(sl.algorithm.GA):
        def ask(self, population, archive, *, n_offspring, comparator):
            if selected_survivor_ids:
                next_ask_ids.append(
                    [int(value) for value in population.get_array("id")]
                )
            return super().ask(
                population, archive, n_offspring=n_offspring, comparator=comparator
            )

    algorithm = Algorithm(
        variation_execution=execution,
        crossover=crossover,
        mutation=mutation,
        parent_selection=parents,
        survivor_selection=survivors,
    )

    class Evaluator(Serial):
        def evaluate_batch(self, x, problem):
            del problem
            evaluated_x.extend(np.asarray(x, dtype=float).reshape(-1, 1))
            return EvaluationResult(
                f=np.ones((len(x), 1)),
                g=np.zeros((len(x), 1 if role == "violation_aggregator" else 0)),
            )

    if strategy_kind == "direct":
        strategy = sl.strategy.Direct(n_offspring=2, algorithm=algorithm)
    elif strategy_kind == "generation":
        strategy = sl.strategy.GenerationBased(
            1,
            algorithm=algorithm,
            surrogate_manager=rbf_surrogate_manager(),
            acquisition=sl.acquisition.MeanPrediction(),
        )
    else:
        strategy = sl.strategy.IndividualBased(
            0.5,
            algorithm=algorithm,
            surrogate_manager=rbf_surrogate_manager(),
            acquisition=sl.acquisition.MeanPrediction(),
        )
    optimizer = sl.Optimizer(
        problem,
        strategy=strategy,
        initializer=sl.initializer.Random(3, 3),
        termination=sl.max_fe(12 if role == "survivor_selection" else 8),
        repair=repair,
        violation_aggregator=aggregator,
    )
    with checked_runtime(optimizer, seed=4, evaluator=Evaluator()) as runtime:
        runtime.run()
        result = runtime.result()

    assert calls and method in calls
    if role == "crossover" or role == "mutation":
        assert any(np.array_equal(row, [float(expected)]) for row in evaluated_x)
    elif role == "parent_selection":
        np.testing.assert_array_equal(
            evaluated_x[3:5], np.repeat(selected_parent_x[0][None, :], 2, axis=0)
        )
    elif role == "survivor_selection":
        assert any(ids in next_ask_ids for ids in selected_survivor_ids)
        assert selected_survivor_ids[-1] != truncation_ids
    elif role == "repair":
        assert evaluated_x
        assert all(
            any(
                np.allclose(row, original * 0.25 + 0.25) for original in repaired_inputs
            )
            for row in evaluated_x
        )
    else:
        np.testing.assert_array_equal(result.archive.get_array("cv"), expected)


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float))),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0],
        ub=[2.0],
    )


def _population(rows: list[float]) -> Population:
    population = Population(
        [
            PopulationAttribute("x", np.float64, (1,)),
            PopulationAttribute("f", np.float64, (1,)),
            PopulationAttribute("g", np.float64, (0,)),
            PopulationAttribute("cv", np.float64, (), default=0.0),
            PopulationAttribute("id", np.int64, (), default=-1),
        ],
        init_capacity=max(1, len(rows)),
    )
    population.extend({"x": np.asarray(rows, dtype=float)[:, None]})
    return population


def test_evaluator_batch_override_flows_through_request_entrypoint() -> None:
    calls: list[int] = []

    class MarkedBatch(Serial):
        def evaluate_batch(self, x, problem):
            del problem
            calls.append(len(x))
            return EvaluationResult(
                f=np.full((len(x), 1), 73.0),
                g=np.empty((len(x), 0)),
            )

    request = EvaluationRequest(
        np.int64(9), np.array([31, 32]), np.array([[0.0], [1.0]])
    )
    result = MarkedBatch().evaluate_request(request, _problem())
    assert calls == [2]
    np.testing.assert_array_equal(result.f, [[73.0], [73.0]])


def test_evaluator_request_override_effect_reaches_result_metadata() -> None:
    calls: list[int] = []

    class MarkedRequest(Serial):
        def evaluate_request(self, request, problem):
            del problem
            calls.append(int(request.request_id))
            return EvaluationResult(
                f=np.full((len(request.x), 1), float(request.request_id)),
                g=np.empty((len(request.x), 0)),
                candidate_ids=request.candidate_ids,
            )

    request = EvaluationRequest(np.int64(17), np.array([41]), np.array([[0.0]]))
    result = MarkedRequest().evaluate_request(request, _problem())
    assert calls == [17]
    np.testing.assert_array_equal(result.f, [[17.0]])


def test_surrogate_fit_and_predict_overrides_supply_recognizable_predictions() -> None:
    calls: list[str] = []

    class MarkedSurrogate(Surrogate):
        def fit(self, train_x, train_y):
            calls.append(f"fit:{len(train_x)}:{float(np.mean(train_y))}")

        def predict(self, test_x):
            calls.append(f"predict:{len(test_x)}")
            return SurrogatePrediction(
                {"objective": PredictedQuantity(np.full((len(test_x), 1), 12.5))}
            )

    model = MarkedSurrogate()
    model.fit(np.array([[0.0], [1.0]]), np.array([[2.0], [4.0]]))
    prediction = model.predict(np.array([[0.25], [0.75]]))
    assert calls == ["fit:2:3.0", "predict:2"]
    np.testing.assert_array_equal(prediction.value, [[12.5], [12.5]])


def test_pointwise_acquisition_overrides_drive_the_returned_scores() -> None:
    calls: list[str] = []

    class MarkedAcquisition(PointwiseAcquisition):
        accepts = ()
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            del rng
            calls.append(f"reference:{len(archive)}")
            return np.full(len(CANDIDATES), 3.0)

        def score(self, prediction, reference=None, rng=None):
            del prediction, rng
            assert reference is not None
            calls.append(f"score:{float(reference[0])}")
            return np.asarray(reference) + 5.0

    candidates = np.array([[0.1], [0.2]])
    archive = Archive(
        [
            PopulationAttribute("x", np.float64, (1,)),
            PopulationAttribute("f", np.float64, (1,)),
        ],
        init_capacity=2,
    )
    archive.extend({"x": np.array([[0.0], [1.0]]), "f": np.array([[0.0], [1.0]])})
    prediction = SurrogatePrediction(
        {"objective": PredictedQuantity(np.array([[0.0], [1.0]]))}
    )
    result = MarkedAcquisition().evaluate(
        candidates, prediction, archive, rng=np.random.default_rng(0)
    )
    assert calls == ["reference:2", "score:3.0"]
    np.testing.assert_array_equal(result.scores, [8.0, 8.0])


def test_constructor_operator_settings_reach_the_candidate_result() -> None:
    candidate = np.array([[0.25, 0.75]])
    lower = np.array([-1.0, -1.0])
    upper = np.array([1.0, 1.0])
    blocked_mutation = sl.mutation.Uniform(prob=0.0, prob_var=1.0)
    no_variable_mutation = sl.mutation.Uniform(prob=1.0, prob_var=0.0)
    np.testing.assert_array_equal(
        blocked_mutation.mutate_batch(
            candidate, (lower, upper), rng=np.random.default_rng(2)
        ),
        candidate,
    )
    np.testing.assert_array_equal(
        no_variable_mutation.mutate_batch(
            candidate, (lower, upper), rng=np.random.default_rng(2)
        ),
        candidate,
    )
    algorithm = sl.algorithm.GA(
        crossover=sl.crossover.BLXAlpha(prob=0.0, alpha=0.5),
        mutation=sl.mutation.Uniform(prob=0.0, prob_var=1.0),
        parent_selection=sl.parent_selection.Sequential(),
        survivor_selection=sl.survivor_selection.Truncation(),
    )
    parents = _population([0.0, 1.0])
    archive = Archive(
        [
            PopulationAttribute("x", np.float64, (1,)),
            PopulationAttribute("f", np.float64, (1,)),
            PopulationAttribute("g", np.float64, (0,)),
            PopulationAttribute("cv", np.float64, (), default=0.0),
            PopulationAttribute("id", np.int64, (), default=-1),
        ],
        init_capacity=2,
    )
    with sl.standalone(algorithm, problem=_problem(), rng=np.random.default_rng(2)):
        offspring = algorithm.ask(
            parents,
            archive,
            n_offspring=2,
            comparator=sl.comparator.Pareto(),
        )
    np.testing.assert_array_equal(offspring.get_array("x"), [[0.0], [1.0]])


def test_algorithm_ask_and_tell_overrides_return_their_population_effects() -> None:
    calls: list[str] = []

    class MarkedAlgorithm(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            calls.append(f"ask:{n_offspring}")
            result = population.empty_like(capacity=1)
            result.extend({"x": np.array([[0.625]])})
            return result

        def tell(self, population, offspring, feedback, *, comparator):
            del population, feedback, comparator
            calls.append(f"tell:{len(offspring)}")
            result = offspring.empty_like(capacity=1)
            result.extend({"x": np.array([[0.875]])})
            return result

    population = _population([0.0])
    algorithm = MarkedAlgorithm()
    candidates = algorithm.ask(population, None, n_offspring=1, comparator=None)
    next_population = algorithm.tell(population, candidates, None, comparator=None)
    assert calls == ["ask:1", "tell:1"]
    np.testing.assert_array_equal(candidates.get_array("x"), [[0.625]])
    np.testing.assert_array_equal(next_population.get_array("x"), [[0.875]])


def test_strategy_propose_and_apply_results_overrides_return_effects() -> None:
    calls: list[str] = []

    class MarkedStrategy(OptimizationStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            del archive, comparator
            calls.append(f"propose:{limit}")
            candidates = population.empty_like(capacity=1)
            candidates.extend({"x": np.array([[0.375]])})
            return Proposal(candidates=candidates)

        def apply_results(self, results, population, archive, *, comparator=None):
            del results, archive, comparator
            calls.append(f"apply:{len(population)}")
            result = population.empty_like(capacity=1)
            result.extend({"x": np.array([[0.75]])})
            return result

    population = _population([0.0])
    strategy = MarkedStrategy()
    proposal = strategy.propose(population, None, limit=1)
    next_population = strategy.apply_results(None, population, None)
    assert calls == ["propose:1", "apply:1"]
    np.testing.assert_array_equal(proposal.candidates.get_array("x"), [[0.375]])
    np.testing.assert_array_equal(next_population.get_array("x"), [[0.75]])


def test_initializer_override_changes_the_initial_candidate_rows() -> None:
    calls: list[int] = []

    class MarkedInitializer(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive
            count = 2 if limit is None else min(2, limit)
            calls.append(count)
            result = population.empty_like(capacity=count)
            result.extend({"x": np.full((count, 1), 0.4375)})
            return result

    population = _population([])
    result = MarkedInitializer().initial_candidates(population, None, limit=3)
    assert calls == [2]
    np.testing.assert_array_equal(result.get_array("x"), [[0.4375], [0.4375]])


def test_removed_initializer_hook_is_refused_with_the_current_method_name() -> None:
    class EarlierInitializer(Initializer):
        def initialize(self, provider, problem):
            del provider, problem
            return np.array([[0.5]])

    with pytest.raises(NotImplementedError, match="initial_candidates"):
        EarlierInitializer().initial_candidates(_population([]), None, limit=1)


def test_controller_override_returns_a_recognizable_runtime_command() -> None:
    calls: list[int] = []

    class MarkedController(Controller):
        def decide(self, state):
            del state
            calls.append(1)
            return sl.execution.SetParameter("strategy", "n_offspring", 1)

    command = MarkedController().decide(None)
    assert calls == [1]
    assert command.position == "strategy"
    assert command.name == "n_offspring"
    assert command.value == 1


def test_training_set_build_override_returns_the_training_values() -> None:
    calls: list[int] = []

    class MarkedTrainingSet(TrainingSet):
        target_kind = "objective"

        def build(
            self,
            archive,
            population=None,
            candidate_x=None,
            *,
            comparator=None,
            feature_encoder=None,
        ):
            del population, candidate_x, comparator, feature_encoder
            calls.append(len(archive))
            return TrainingData(train_x=np.array([[0.125]]), train_y=np.array([[8.5]]))

    archive = Archive(
        [
            PopulationAttribute("x", np.float64, (1,)),
            PopulationAttribute("f", np.float64, (1,)),
        ],
        init_capacity=1,
    )
    archive.extend({"x": np.array([[0.0]]), "f": np.array([[0.0]])})
    data = MarkedTrainingSet().build(archive)
    assert calls == [1]
    np.testing.assert_array_equal(data.train_x, [[0.125]])
    np.testing.assert_array_equal(data.train_y, [[8.5]])


def test_surrogate_manager_fit_and_predict_overrides_return_their_effects() -> None:
    calls: list[str] = []

    class MarkedManager(SurrogateManager):
        predicts = "training_set"
        provides_uncertainty = "unknown"

        def fit(
            self,
            archive,
            *,
            population=None,
            comparator=None,
            feature_encoder=None,
        ):
            del population, comparator, feature_encoder
            calls.append(f"fit:{len(archive)}")

        def predict(
            self,
            candidates_x,
            archive,
            *,
            refit=True,
            population=None,
            comparator=None,
            feature_encoder=None,
        ):
            del archive, population, comparator, feature_encoder
            calls.append(f"predict:{len(candidates_x)}:{refit}")
            return SurrogatePrediction(
                {"objective": PredictedQuantity(np.full((len(candidates_x), 1), 6.25))}
            )

    archive = Archive(
        [
            PopulationAttribute("x", np.float64, (1,)),
            PopulationAttribute("f", np.float64, (1,)),
        ],
        init_capacity=1,
    )
    archive.extend({"x": np.array([[0.0]]), "f": np.array([[1.0]])})
    manager = MarkedManager()
    manager.fit(archive)
    prediction = manager.predict(np.array([[0.5], [0.75]]), archive, refit=False)
    assert calls == ["fit:1", "predict:2:False"]
    np.testing.assert_array_equal(prediction.value, [[6.25], [6.25]])


def test_archive_acquisition_prepare_and_evaluate_overrides_return_scores() -> None:
    calls: list[str] = []

    class MarkedAcquisition(AcquisitionFunction):
        accepts = ()
        quantities = ("objective",)
        requires_uncertainty = False

        def prepare(self, archive, rng=None, *, direction=None):
            del rng, direction
            calls.append(f"prepare:{len(archive)}")
            return 3.25

        def evaluate(
            self,
            candidates_x,
            prediction,
            archive,
            rng=None,
            *,
            prepared=None,
            direction=None,
        ):
            del prediction, archive, rng, direction
            calls.append(f"evaluate:{prepared}")
            assert isinstance(prepared, float)
            return AcquisitionResult(
                scores=np.full(len(candidates_x), float(prepared) + 2.0)
            )

    archive = Archive(
        [
            PopulationAttribute("x", np.float64, (1,)),
            PopulationAttribute("f", np.float64, (1,)),
        ],
        init_capacity=1,
    )
    archive.extend({"x": np.array([[0.0]]), "f": np.array([[1.0]])})
    acquisition = MarkedAcquisition()
    prepared = acquisition.prepare(archive)
    result = acquisition.evaluate(
        np.array([[0.5], [0.75]]), None, archive, prepared=prepared
    )
    assert calls == ["prepare:1", "evaluate:3.25"]
    np.testing.assert_array_equal(result.scores, [5.25, 5.25])


def test_evaluation_planner_override_changes_the_requested_work() -> None:
    calls: list[int] = []

    class MarkedPlanner(EvaluationPlanner):
        def plan(self, candidates, acquisition):
            del acquisition
            calls.append(len(candidates))
            return EvaluationPlan.of(np.array([10, 11]), replicates=2)

    candidates = _population([0.25, 0.5])
    plan = MarkedPlanner().plan(candidates, None)
    assert calls == [2]
    assert len(plan.requests) == 1
    np.testing.assert_array_equal(plan.requests[0].candidate_ids, [10, 11])
    assert plan.requests[0].replicates == 2


@pytest.mark.parametrize("method", ["order", "compare"])
def test_comparator_override_controls_ranking_or_pairwise_result(method: str) -> None:
    calls: list[str] = []

    class MarkedComparator(sl.comparator.Pareto):
        def order(self, group):
            calls.append("order")
            return np.arange(len(group) - 1, -1, -1, dtype=np.intp)

        def compare(self, group, idx_a, idx_b):
            calls.append("compare")
            return 7

    comparator = MarkedComparator()
    population = _population([0.0, 1.0, 2.0])
    if method == "order":
        result = comparator.order(population)
        np.testing.assert_array_equal(result, [2, 1, 0])
        assert calls == ["order"]
    else:
        result = comparator.compare(population, 0, 2)
        assert result == 7
        assert calls == ["compare"]


@pytest.mark.parametrize("variation_execution", ["batch", "sequential"])
@pytest.mark.parametrize("evaluator_method", ["batch", "request"])
def test_role_overrides_are_used_by_a_checked_optimizer_run(
    checked_runtime, variation_execution: str, evaluator_method: str
) -> None:
    calls: list[str] = []
    evaluated_x: list[np.ndarray] = []
    rng_draws: list[float] = []

    if variation_execution == "batch":

        class MarkedCrossover(sl.crossover.BLXAlpha):
            def crossover_batch(self, parents_batch, bounds=None, rng=None):
                del bounds
                generator = rng if rng is not None else self.rng
                rng_draws.append(float(generator.random()))
                calls.append("crossover_batch")
                return np.full((len(parents_batch), 2, 1), 0.375)

        class MarkedMutation(sl.mutation.Uniform):
            def mutate_batch(self, candidates_batch, mutate_range, rng=None):
                del mutate_range
                generator = rng if rng is not None else self.rng
                rng_draws.append(float(generator.random()))
                calls.append("mutate_batch")
                return np.full_like(np.asarray(candidates_batch, dtype=float), 0.625)

    else:

        class MarkedCrossover(sl.crossover.BLXAlpha):
            def crossover(self, parent, bounds=None, rng=None):
                del bounds
                generator = rng if rng is not None else self.rng
                rng_draws.append(float(generator.random()))
                calls.append("crossover")
                return np.full((2, 1), 0.375)

        class MarkedMutation(sl.mutation.Uniform):
            def mutate(self, p, mutate_range, rng=None):
                del mutate_range
                generator = rng if rng is not None else self.rng
                rng_draws.append(float(generator.random()))
                calls.append("mutate")
                return np.full_like(np.asarray(p, dtype=float), 0.625)

    class MarkedParentSelection(sl.parent_selection.Sequential):
        def select(self, population, n_pair, n_parents, rng=None, *, comparator):
            calls.append("parent_select")
            return super().select(
                population, n_pair, n_parents, rng=rng, comparator=comparator
            )

    class MarkedSurvivorSelection(sl.survivor_selection.Truncation):
        def select(
            self,
            pool,
            n_survivors,
            rng=None,
            *,
            first_child=None,
            comparator,
        ):
            calls.append("survivor_select")
            return super().select(
                pool,
                n_survivors,
                rng=rng,
                first_child=first_child,
                comparator=comparator,
            )

    class MarkedAlgorithm(sl.algorithm.GA):
        def ask(self, population, archive, *, n_offspring, comparator):
            calls.append(f"ask:{n_offspring}")
            if any(name == "tell_result" for name in calls):
                assert np.allclose(population.get_array("x"), 0.9375)
                calls.append("tell_result_reached_next_ask")
            return super().ask(
                population, archive, n_offspring=n_offspring, comparator=comparator
            )

        def tell(self, population, offspring, feedback, *, comparator):
            calls.append("tell")
            result = super().tell(
                population, offspring, feedback, comparator=comparator
            )
            marked = population.empty_like(capacity=len(result))
            columns = {name: values.copy() for name, values in result.columns.items()}
            columns["x"] = np.full((len(result), 1), 0.9375)
            marked.extend(columns)
            calls.append("tell_result")
            return marked

    class MarkedPlanner(sl.evaluation_planner.EvaluateAll):
        def plan(self, candidates, acquisition):
            calls.append("plan")
            return super().plan(candidates, acquisition)

    @runtime_parameters("n_offspring")
    class MarkedStrategy(sl.strategy.Direct):
        def propose(self, population, archive, *, limit, comparator=None):
            calls.append("propose")
            return super().propose(
                population, archive, limit=limit, comparator=comparator
            )

        def apply_results(self, results, population, archive, *, comparator=None):
            calls.append("apply_results")
            return super().apply_results(
                results, population, archive, comparator=comparator
            )

    class MarkedInitializer(sl.initializer.Initializer):
        def initialize(self, provider, problem):
            del provider, problem
            calls.append("helper_initialize")

        def initial_candidates(self, population, archive, *, limit):
            del archive
            count = 2 if limit is None else min(2, limit)
            calls.append("initial_candidates")
            candidates = population.empty_like(capacity=count)
            candidates.extend({"x": np.full((count, 1), 0.25)})
            return candidates

    if evaluator_method == "batch":

        class MarkedEvaluator(Serial):
            def evaluate_batch(self, x, problem):
                del problem
                calls.append("evaluate_batch")
                evaluated_x.extend(np.asarray(x, dtype=float).reshape(-1, 1))
                return EvaluationResult(
                    f=np.full((len(x), 1), 42.0), g=np.empty((len(x), 0))
                )

    else:

        class MarkedEvaluator(Serial):
            def evaluate_request(self, request, problem):
                del problem
                calls.append("evaluate_request")
                evaluated_x.extend(np.asarray(request.x, dtype=float).reshape(-1, 1))
                return EvaluationResult(
                    f=np.full((len(request.x), 1), 42.0),
                    g=np.empty((len(request.x), 0)),
                    candidate_ids=request.candidate_ids,
                )

    class MarkedController(Controller):
        used = False

        def decide(self, state):
            del state
            calls.append("controller")
            if self.used:
                return ()
            self.used = True
            return (sl.execution.SetParameter("strategy", "n_offspring", 1),)

    algorithm = MarkedAlgorithm(
        variation_execution=variation_execution,
        crossover=MarkedCrossover(prob=1.0, alpha=0.5),
        mutation=MarkedMutation(prob=1.0, prob_var=1.0),
        parent_selection=MarkedParentSelection(),
        survivor_selection=MarkedSurvivorSelection(),
    )
    optimizer = sl.Optimizer(
        _problem(),
        strategy=MarkedStrategy(
            algorithm=algorithm, evaluation_planner=MarkedPlanner()
        ),
        initializer=MarkedInitializer(),
        termination=sl.max_fe(4),
    )
    with checked_runtime(optimizer, seed=3, evaluator=MarkedEvaluator()) as runtime:
        runtime.add_controller(MarkedController())
        runtime.run()
        result = runtime.result()

    for name in (
        "initial_candidates",
        "propose",
        "ask:1",
        "parent_select",
        "crossover_batch" if variation_execution == "batch" else "crossover",
        "mutate_batch" if variation_execution == "batch" else "mutate",
        "plan",
        "evaluate_batch" if evaluator_method == "batch" else "evaluate_request",
        "apply_results",
        "tell",
        "tell_result_reached_next_ask",
        "survivor_select",
        "controller",
    ):
        assert name in calls, (name, calls)
    assert len(evaluated_x) == 4
    assert rng_draws
    assert "helper_initialize" not in calls
    assert any(np.array_equal(row, [0.25]) for row in evaluated_x)
    assert len(result.archive) > 0
    np.testing.assert_array_equal(
        result.archive.get_array("f"), np.full((len(result.archive), 1), 42.0)
    )


def test_prediction_role_overrides_are_used_by_a_checked_optimizer_run(
    checked_runtime,
) -> None:
    calls: list[str] = []

    class MarkedSurrogate(sl.surrogate.RBF):
        def fit(self, train_x, train_y):
            calls.append(f"surrogate.fit:{len(train_x)}")
            return super().fit(train_x, train_y)

        def predict(self, test_x):
            calls.append(f"surrogate.predict:{len(test_x)}")
            return super().predict(test_x)

    class MarkedTrainingSet(sl.surrogate.training_set.ArchiveObjective):
        target_kind = "objective"

        def build(
            self,
            archive,
            population=None,
            candidate_x=None,
            *,
            comparator=None,
            feature_encoder=None,
        ):
            calls.append(f"training.build:{len(archive)}")
            return super().build(
                archive,
                population,
                candidate_x,
                comparator=comparator,
                feature_encoder=feature_encoder,
            )

    class MarkedManager(sl.surrogate.manager.Global):
        predicts = "training_set"
        provides_uncertainty = "unknown"

        def fit(
            self,
            archive,
            *,
            population=None,
            comparator=None,
            feature_encoder=None,
        ):
            calls.append(f"manager.fit:{len(archive)}")
            return super().fit(
                archive,
                population=population,
                comparator=comparator,
                feature_encoder=feature_encoder,
            )

        def predict(
            self,
            candidates_x,
            archive,
            *,
            refit=True,
            population=None,
            comparator=None,
            feature_encoder=None,
        ):
            calls.append(f"manager.predict:{len(candidates_x)}")
            return super().predict(
                candidates_x,
                archive,
                refit=refit,
                population=population,
                comparator=comparator,
                feature_encoder=feature_encoder,
            )

    class MarkedAcquisition(sl.acquisition.MeanPrediction):
        accepts = ("objective",)
        requires_uncertainty = False

        def compute_reference(self, archive, rng=None):
            calls.append(f"acquisition.reference:{len(archive)}")
            return super().compute_reference(archive, rng=rng)

        def score(self, prediction, reference=None, rng=None):
            calls.append("acquisition.score")
            return np.full(prediction.value.shape[0], 13.0)

    class MarkedEvaluator(Serial):
        def evaluate_batch(self, x, problem):
            return super().evaluate_batch(x, problem)

    model = MarkedSurrogate(kernel=sl.surrogate.rbf_kernel.Gaussian())
    manager = MarkedManager(
        model,
        training_set=MarkedTrainingSet(),
    )
    algorithm = sl.algorithm.GA(
        crossover=sl.crossover.BLXAlpha(prob=1.0, alpha=0.5),
        mutation=sl.mutation.Uniform(prob=1.0, prob_var=1.0),
        parent_selection=sl.parent_selection.Sequential(),
        survivor_selection=sl.survivor_selection.Truncation(),
    )
    optimizer = sl.Optimizer(
        _problem(),
        strategy=sl.strategy.IndividualBased(
            algorithm=algorithm,
            surrogate_manager=manager,
            acquisition=MarkedAcquisition(),
        ),
        initializer=sl.initializer.Random(4, 4),
        termination=sl.max_fe(8),
    )
    with checked_runtime(optimizer, seed=8, evaluator=MarkedEvaluator()) as runtime:
        runtime.run()
        result = runtime.result()

    for prefix in (
        "training.build:",
        "surrogate.fit:",
        "surrogate.predict:",
        "manager.fit:",
        "manager.predict:",
        "acquisition.reference:",
    ):
        assert any(call.startswith(prefix) for call in calls), (prefix, calls)
    assert "acquisition.score" in calls
    assert len(result.archive) > 0
