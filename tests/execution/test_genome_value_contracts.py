"""Genome value operations on driven collections and interrupted runs."""

from __future__ import annotations

import json

import numpy as np
import pytest
from _support.collection_helpers import assert_portable_values
from _support.driven_runtimes import algorithm_runtime
from _support.driven_runtimes import algorithm_runtime as _genome_runtime
from _support.driven_runtimes import strategy_runtime as _steady_runtime
from _support.ledger_evaluators import LedgerScriptedEvaluator as _ReattachingEvaluator
from _support.problems import long_sequence_problem, sphere_problem_bounded_by_five
from _support.problems import optional_constraint_sphere_problem as _individual_problem
from _support.runtime_control import drive_bounded, settle_runtime
from _support.scripted_evaluators import HeldEvaluator
from _support.strategy_builders import (
    direct_strategy_for_algorithm,
    driven_direct_strategy,
    sequence_genome_algorithm,
)

from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ValidationError
from saealib.execution._ledger import _EvaluationLedger
from saealib.execution._random_streams import _RandomStreams
from saealib.execution.driving import StepStatus
from saealib.initializers import GenomeInitializer
from saealib.population.genome import DenseVectorBatch, VariableLengthBatch
from saealib.strategies.direct import SteadyStateStrategy
from saealib.termination import max_gen


def _sequence_runtime(evaluator):
    problem = long_sequence_problem()
    runtime = _genome_runtime(
        problem,
        evaluator,
        direct_strategy_for_algorithm(sequence_genome_algorithm(problem)),
        initializer=GenomeInitializer(8, 5),
        termination=max_gen(1),
    )
    return runtime, problem


def test_driven_genome_take_and_concat_are_independent_of_storage_updates() -> None:
    problem = sphere_problem_bounded_by_five()
    runtime = algorithm_runtime(
        problem, SerialEvaluator(), driven_direct_strategy(problem)
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        collection = runtime.optimization.published.population
        borrowed = collection.genomes
        assert isinstance(borrowed, DenseVectorBatch)
        selected = borrowed.take([0])
        joined = type(borrowed).concat([selected, borrowed.take([1])])
        assert isinstance(selected, DenseVectorBatch)
        assert isinstance(joined, DenseVectorBatch)
        original = borrowed.array[[0, 1]].copy()
        replacement = np.full((1, problem.dim), 9.5, dtype=np.float64)
        collection.update_rows(
            np.array([0], dtype=np.intp),
            {"f": np.array([[42.0]])},
            genome=replacement,
        )
        np.testing.assert_array_equal(borrowed.array[0], replacement[0])
        np.testing.assert_array_equal(selected.array, original[:1])
        np.testing.assert_array_equal(joined.array, original)
        assert not selected.array.flags.writeable
        assert not joined.array.flags.writeable
    finally:
        runtime.close()


def test_driven_update_rows_is_atomic_with_genome_and_columns() -> None:
    problem = _individual_problem(constrained=True)
    runtime = algorithm_runtime(
        problem, SerialEvaluator(), driven_direct_strategy(problem)
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        collection = runtime.optimization.published.population
        columns_before = {
            name: np.array(collection.get_array(name), copy=True)
            for name in collection.schema
        }
        assert isinstance(collection.genomes, DenseVectorBatch)
        genomes_before = collection.genomes.array.copy()
        version = collection.value_version
        attempts = (
            ("shape/dtype", [0, 1], {"f": [[100.0], [200.0]]}, (2, 3)),
            ("duplicates", [0, 0], {"f": [[1.0], [2.0]]}, (2, 2)),
            ("unknown column", [0], {"bogus": [[1.0]]}, (1, 2)),
        )
        for match, indices, values, shape in attempts:
            with pytest.raises(ValidationError, match=match):
                collection.update_rows(
                    np.asarray(indices, dtype=np.intp),
                    {key: np.asarray(value) for key, value in values.items()},
                    genome=np.zeros(shape, dtype=np.float64),
                )

        for name, expected in columns_before.items():
            np.testing.assert_array_equal(collection.get_array(name), expected)
        assert isinstance(collection.genomes, DenseVectorBatch)
        np.testing.assert_array_equal(collection.genomes.array, genomes_before)
        assert collection.value_version == version
    finally:
        runtime.close()


def test_non_dense_driven_population_refuses_x_view() -> None:
    runtime, _ = _sequence_runtime(SerialEvaluator())
    try:
        assert runtime.step() is StepStatus.ADVANCED
        population = runtime.optimization.published.population
        with pytest.raises(AttributeError, match="DenseNumericView"):
            _ = population.x
        with pytest.raises(AttributeError, match="DenseNumericView"):
            _ = population.get_array("x")
        with pytest.raises(AttributeError, match="DenseNumericView"):
            _ = runtime.optimization.observation.population.get_array("x")
    finally:
        runtime.close()


def test_non_vector_async_sequence_run_completes() -> None:
    problem = long_sequence_problem()
    evaluator = HeldEvaluator(delay=2)
    runtime = _steady_runtime(
        problem,
        evaluator,
        SteadyStateStrategy(algorithm=sequence_genome_algorithm(problem)),
        initializer=GenomeInitializer(8, 5),
        termination=max_gen(3),
        max_pending=3,
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.refill is True
        evaluator.max_active = 0
        assert drive_bounded(runtime)[-1] is StepStatus.FINISHED
        assert evaluator.max_active >= 2
        assert runtime.optimization.finish_reason == "termination"
        assert runtime.ledger.outstanding() == 0
        assert (
            runtime.optimization.gen,
            runtime.optimization.decision_count,
            runtime.ledger.charged,
        ) == (
            3,
            3,
            11,
        )
        for collection in (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        ):
            assert problem.space.validate(collection.genomes).valid
            genomes = collection.genomes.sequences
            values = np.asarray(collection.get_array("f"), dtype=float)[:, 0]
            np.testing.assert_array_equal(
                values, np.asarray([sum(row) for row in genomes], dtype=float)
            )
    finally:
        runtime.close()


def test_interrupted_driven_run_export_is_portable_and_restores_genomes() -> None:
    evaluator = _ReattachingEvaluator()
    runtime, problem = _sequence_runtime(evaluator)
    try:
        assert runtime.step() is StepStatus.WAITING
        assert len(evaluator.submitted) == 1
        request = evaluator.submitted[0]
        codec = problem.space.services.require("GenomeCodec")
        stream_state = runtime.streams.export_state()
        resumed_streams = _RandomStreams.from_state(
            json.loads(json.dumps(stream_state))
        )
        assert resumed_streams.export_state() == stream_state
        ledger_state = runtime.ledger.export_state()
        assert_portable_values(stream_state)
        assert_portable_values(ledger_state)
        record = ledger_state["records"][0]
        np.testing.assert_array_equal(record["candidate_ids"], request.candidate_ids)
        assert record["payload"] == codec.encode(request.payload)
        restored = _EvaluationLedger.from_state(
            ledger_state, evaluator, {("", 0): problem}
        )
        restored_record = restored.export_state()["records"][0]
        np.testing.assert_array_equal(
            restored_record["candidate_ids"], request.candidate_ids
        )
        assert restored_record["payload"] == record["payload"]
        evaluator.available = 1
        arrivals = restored.poll()
        assert arrivals
        delivered = np.concatenate([arrival.candidate_ids for arrival in arrivals])
        np.testing.assert_array_equal(delivered, request.candidate_ids)
        assert isinstance(request.payload, VariableLengthBatch)

        def sequence_sum(genome: tuple[object, ...]) -> float:
            total = 0.0
            for value in genome:
                assert isinstance(value, (int, float))
                total += float(value)
            return total

        expected = np.asarray(
            [sequence_sum(genome) for genome in request.payload.sequences],
            dtype=float,
        )
        values = np.concatenate([arrival.f for arrival in arrivals])
        np.testing.assert_allclose(values[:, 0], expected)
    finally:
        runtime.close()
