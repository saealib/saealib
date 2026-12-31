"""
Tests for the Evaluator abstraction.

Tests cover:
- SerialEvaluator: batch shapes for f / g / cv
- Equivalence with per-candidate Problem.evaluate / evaluate_constraints
- No-constraint problems (g shape (n, 0), cv all zeros)
- Single-row input handling
- Optimizer wiring: default evaluator and set_evaluator chaining
- SerialEvaluator's Problem.evaluate_batch fast path: call
  counting, numerical equivalence with the row-loop fallback, and the
  empty-batch edge case
"""

import os
import threading
from typing import Any, cast

import numpy as np
import pytest

from saealib import EvaluationResult, Evaluator, SerialEvaluator
from saealib.evaluators import (
    EvaluationQuery,
    EvaluationRequest,
    EvaluationStatus,
    EvaluationUpdate,
    JoblibEvaluator,
    PendingEvaluation,
)
from saealib.exceptions import EvaluationProtocolError, ValidationError
from saealib.population.genome import DenseVectorBatch
from saealib.problem import InequalityConstraint, Problem
from saealib.variables import IntegerVariable


def _sphere_problem(constraints=None):
    return Problem(
        func=lambda x: np.sum(x**2),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=constraints,
    )


class _CountedBatchSphereProblem(Problem):
    """
    Sphere ``Problem`` overriding ``evaluate_batch`` to score the whole batch
    in one call, counting calls to ``evaluate_batch``, ``evaluate``, and
    ``evaluate_constraints`` so tests can assert the fast path avoids the
    row-by-row ones.
    """

    def __init__(self, constraints=None):
        super().__init__(
            func=lambda x: np.sum(x**2),
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
            constraints=constraints,
        )
        self.n_evaluate_batch_calls = 0
        self.n_evaluate_calls = 0
        self.n_evaluate_constraints_calls = 0

    def evaluate_batch(self, x):
        self.n_evaluate_batch_calls += 1
        n = len(x)
        n_c = len(self.constraints)
        f_raw = np.sum(x**2, axis=1, keepdims=True)
        if n_c and n:
            g_raw = np.array(
                [[c.func(xi) for c in self.constraints] for xi in x], dtype=float
            )
        else:
            g_raw = np.empty((n, n_c), dtype=float)
        return f_raw, g_raw

    def evaluate(self, x):
        self.n_evaluate_calls += 1
        return super().evaluate(x)

    def evaluate_constraints(self, x):
        self.n_evaluate_constraints_calls += 1
        return super().evaluate_constraints(x)


class TestSerialEvaluator:
    def test_is_evaluator_subclass(self):
        assert issubclass(SerialEvaluator, Evaluator)

    def test_batch_shapes_with_constraints(self):
        p = _sphere_problem(constraints=[InequalityConstraint(lambda x: x[0] - 1.0)])
        x = np.array([[0.0, 0.0], [2.0, 0.0]])
        result = SerialEvaluator().evaluate_batch(x, p)
        assert isinstance(result, EvaluationResult)
        assert result.f.shape == (2, 1)
        assert result.g.shape == (2, 1)
        assert not hasattr(result, "cv")

    def test_values_match_per_candidate(self):
        p = _sphere_problem(constraints=[InequalityConstraint(lambda x: x[0] - 1.0)])
        x = np.array([[0.0, 0.0], [2.0, 0.0], [-3.0, 1.0]])
        result = SerialEvaluator().evaluate_batch(x, p)
        for i, xi in enumerate(x):
            assert result.f[i] == pytest.approx(p.evaluate(xi))
            g_i = p.evaluate_constraints(xi)
            assert result.g[i] == pytest.approx(g_i)

    def test_raw_constraint_values(self):
        p = _sphere_problem(constraints=[InequalityConstraint(lambda x: x[0] - 1.0)])
        x = np.array([[0.0, 0.0], [2.0, 0.0]])
        result = SerialEvaluator().evaluate_batch(x, p)
        np.testing.assert_allclose(result.g, [[-1.0], [1.0]])

    def test_no_constraints(self):
        p = _sphere_problem()
        x = np.array([[0.0, 0.0], [2.0, 0.0]])
        result = SerialEvaluator().evaluate_batch(x, p)
        assert result.g.shape == (2, 0)

    def test_single_row_input(self):
        p = _sphere_problem()
        result = SerialEvaluator().evaluate_batch(np.array([[3.0, 4.0]]), p)
        assert result.f.shape == (1, 1)
        assert result.f[0, 0] == pytest.approx(25.0)


class TestEvaluatorBoundaryValidation:
    def test_evaluation_result_rejects_misaligned_optional_channels(self):
        with pytest.raises(ValidationError, match="channel lengths"):
            EvaluationResult(np.ones((2, 1)), np.ones((1, 0)))
        with pytest.raises(ValidationError, match="candidate_ids length"):
            EvaluationResult(
                np.ones((2, 1)),
                np.ones((2, 0)),
                candidate_ids=np.array([1], dtype=np.int64),
            )
        with pytest.raises(ValidationError, match="candidate_ids must be unique"):
            EvaluationResult(
                np.ones((2, 1)),
                np.ones((2, 0)),
                candidate_ids=np.array([1, 1], dtype=np.int64),
            )
        with pytest.raises(ValidationError, match="cost length"):
            EvaluationResult(
                np.ones((2, 1)),
                np.ones((2, 0)),
                cost=np.ones(1),
            )
        for bad in (np.nan, np.inf, -np.inf, -1.0):
            with pytest.raises(ValidationError, match="cost"):
                EvaluationResult(
                    np.ones((1, 1)),
                    np.ones((1, 0)),
                    cost=np.array([bad]),
                )
        valid_cost = EvaluationResult(
            np.ones((2, 1)),
            np.ones((2, 0)),
            cost=np.array([0.0, 2.5]),
        ).cost
        assert valid_cost is not None
        assert valid_cost.tolist() == [0.0, 2.5]
        assert EvaluationResult(np.ones((1, 1)), np.ones((1, 0))).cost is None
        with pytest.raises(ValidationError, match="noise must have"):
            EvaluationResult(
                np.ones((2, 1)),
                np.ones((2, 0)),
                noise=np.ones((2, 2)),
            )
        with pytest.raises(ValidationError, match="outputs"):
            EvaluationResult(
                np.ones((2, 1)),
                np.ones((2, 0)),
                outputs={"bad": np.ones((1, 1), dtype=np.float64)},
            )

    def test_request_update_and_pending_records_reject_invalid_identity(self):
        with pytest.raises(ValidationError, match="request_id"):
            EvaluationRequest(
                cast(Any, np.array([1, 2])),
                np.array([1, 2]),
                np.ones((2, 1)),
            )
        with pytest.raises(ValidationError, match="unique and match"):
            EvaluationRequest(
                np.int64(1), np.array([1, 1], dtype=np.int64), np.ones((2, 1))
            )
        request = EvaluationRequest(
            np.int64(1), np.array([1, 2], dtype=np.int64), np.ones((2, 1))
        )
        with pytest.raises(EvaluationProtocolError, match="non-negative"):
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.COMPLETED,
                np.array([], dtype=np.int64),
                sequence=-1,
            )
        with pytest.raises(EvaluationProtocolError, match="must be unique"):
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.PARTIAL,
                np.array([1, 1], dtype=np.int64),
            )
        with pytest.raises(EvaluationProtocolError, match="candidate_ids"):
            EvaluationUpdate(
                request.request_id,
                EvaluationStatus.COMPLETED,
                np.array([1], dtype=np.int64),
                EvaluationResult(np.ones((1, 1)), np.ones((1, 0))),
            )
        with pytest.raises(ValidationError, match="original_candidate_ids"):
            PendingEvaluation(
                request,
                EvaluationStatus.PENDING,
                np.array([], dtype=np.int64),
                original_candidate_ids=np.array([1, 1], dtype=np.int64),
            )
        with pytest.raises(ValidationError, match="reserved_cost"):
            PendingEvaluation(
                request,
                EvaluationStatus.PENDING,
                np.array([], dtype=np.int64),
                reserved_cost=-1.0,
            )
        with pytest.raises(ValidationError, match="retry_count"):
            PendingEvaluation(
                request,
                EvaluationStatus.PENDING,
                np.array([], dtype=np.int64),
                retry_count=-1,
            )


class TestSerialEvaluatorBatchHook:
    """SerialEvaluator's fast path via Problem.evaluate_batch."""

    def test_evaluate_batch_called_once_no_row_calls(self):
        p = _CountedBatchSphereProblem(
            constraints=[InequalityConstraint(lambda x: x[0] - 1.0)]
        )
        x = np.array([[0.0, 0.0], [2.0, 0.0], [-3.0, 1.0]])
        SerialEvaluator().evaluate_batch(x, p)
        assert p.n_evaluate_batch_calls == 1
        assert p.n_evaluate_calls == 0
        assert p.n_evaluate_constraints_calls == 0

    def test_values_match_row_loop_fallback_no_constraints(self):
        x = np.array([[0.0, 0.0], [2.0, 0.0], [-3.0, 1.0]])
        hooked = SerialEvaluator().evaluate_batch(x, _CountedBatchSphereProblem())
        fallback = SerialEvaluator().evaluate_batch(x, _sphere_problem())
        np.testing.assert_allclose(hooked.f, fallback.f)
        np.testing.assert_allclose(hooked.g, fallback.g)

    def test_values_match_row_loop_fallback_with_constraints(self):
        x = np.array([[0.0, 0.0], [2.0, 0.0], [-3.0, 1.0]])
        hooked = SerialEvaluator().evaluate_batch(
            x,
            _CountedBatchSphereProblem(
                constraints=[InequalityConstraint(lambda x: x[0] - 1.0)]
            ),
        )
        fallback = SerialEvaluator().evaluate_batch(
            x, _sphere_problem(constraints=[InequalityConstraint(lambda x: x[0] - 1.0)])
        )
        np.testing.assert_allclose(hooked.f, fallback.f)
        np.testing.assert_allclose(hooked.g, fallback.g)

    def test_empty_batch_no_constraints(self):
        p = _CountedBatchSphereProblem()
        result = SerialEvaluator().evaluate_batch(np.empty((0, 2)), p)
        assert result.f.shape == (0, 1)
        assert result.g.shape == (0, 0)

    def test_empty_batch_with_constraints(self):
        p = _CountedBatchSphereProblem(
            constraints=[InequalityConstraint(lambda x: x[0] - 1.0)]
        )
        result = SerialEvaluator().evaluate_batch(np.empty((0, 2)), p)
        assert result.f.shape == (0, 1)
        assert result.g.shape == (0, 1)


joblib = pytest.importorskip("joblib", reason="joblib not installed")


class TestJoblibEvaluator:
    def test_import_error_raised_at_init(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "joblib":
                raise ImportError("joblib not found")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        with pytest.raises(ImportError, match="saealib\\[parallel\\]"):
            JoblibEvaluator()

    def test_is_evaluator_subclass(self):
        assert issubclass(JoblibEvaluator, Evaluator)

    def test_default_properties(self):
        ev = JoblibEvaluator()
        assert ev.n_jobs == -1
        assert ev.backend == "loky"

    def test_custom_properties(self):
        ev = JoblibEvaluator(n_jobs=2, backend="threading")
        assert ev.n_jobs == 2
        assert ev.backend == "threading"

    def test_results_match_serial(self):
        p = _sphere_problem(constraints=[InequalityConstraint(lambda x: x[0] - 1.0)])
        x = np.array([[0.0, 0.0], [2.0, 0.0], [-3.0, 1.0]])
        serial = SerialEvaluator().evaluate_batch(x, p)
        parallel = JoblibEvaluator(n_jobs=2, backend="loky").evaluate_batch(x, p)
        assert parallel.f == pytest.approx(serial.f)
        assert parallel.g == pytest.approx(serial.g)

    def test_no_constraints_shape(self):
        p = _sphere_problem()
        x = np.array([[1.0, 2.0], [3.0, 4.0]])
        result = JoblibEvaluator(n_jobs=2, backend="loky").evaluate_batch(x, p)
        assert result.f.shape == (2, 1)
        assert result.g.shape == (2, 0)

    def test_threading_backend(self):
        p = _sphere_problem()
        x = np.array([[1.0, 0.0], [0.0, 1.0]])
        serial = SerialEvaluator().evaluate_batch(x, p)
        parallel = JoblibEvaluator(n_jobs=2, backend="threading").evaluate_batch(x, p)
        assert parallel.f == pytest.approx(serial.f)

    def test_result_is_evaluation_result(self):
        p = _sphere_problem()
        x = np.array([[1.0, 1.0]])
        result = JoblibEvaluator(n_jobs=1, backend="loky").evaluate_batch(x, p)
        assert isinstance(result, EvaluationResult)

    def test_lazy_import_accessible_via_saealib(self):
        import saealib

        assert saealib.JoblibEvaluator is JoblibEvaluator


class _AddingColumnAdapter:
    """Append a marker column and record each transform query."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.pids: list[int] = []

    def transform(self, genomes, request):
        self.pids.append(os.getpid())
        self.calls.append(
            {
                "x": np.array(genomes.array, copy=True),
                "candidate_ids": np.array(request.candidate_ids, copy=True),
                "metadata": dict(request.metadata),
                "request_id": int(request.request_id),
            }
        )
        return np.column_stack(
            [genomes.array, np.full(len(genomes), 7.0, dtype=np.float64)]
        )


def _adapter_problem(adapter):
    return Problem(
        func=lambda x: np.array([float(len(x))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
        evaluation_adapter=adapter,
    )


def test_joblib_adapter_matches_serial_for_batch_and_request() -> None:
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    serial_adapter = _AddingColumnAdapter()
    serial_problem = _adapter_problem(serial_adapter)
    joblib_adapter = _AddingColumnAdapter()
    joblib_problem = _adapter_problem(joblib_adapter)
    serial_batch = SerialEvaluator().evaluate_batch(x, serial_problem)
    parallel_batch = JoblibEvaluator(n_jobs=2, backend="loky").evaluate_batch(
        x, joblib_problem
    )
    np.testing.assert_array_equal(parallel_batch.f, serial_batch.f)
    assert len(serial_adapter.calls) == 1
    assert len(joblib_adapter.calls) == 1
    assert joblib_adapter.pids == [os.getpid()]
    assert joblib_adapter.calls[0]["request_id"] == 0
    np.testing.assert_array_equal(joblib_adapter.calls[0]["candidate_ids"], [0, 1])
    assert joblib_adapter.calls[0]["metadata"] == {}
    np.testing.assert_array_equal(joblib_adapter.calls[0]["x"], x)

    request = EvaluationRequest(
        np.int64(9),
        np.array([21, 22], dtype=np.int64),
        x.copy(),
        metadata={"fidelity": 2},
    )
    serial_request_adapter = _AddingColumnAdapter()
    serial_request_problem = _adapter_problem(serial_request_adapter)
    joblib_request_adapter = _AddingColumnAdapter()
    joblib_request_problem = _adapter_problem(joblib_request_adapter)
    serial_request = SerialEvaluator().evaluate_request(request, serial_request_problem)
    parallel_request = JoblibEvaluator(n_jobs=2, backend="threading").evaluate_request(
        request, joblib_request_problem
    )
    np.testing.assert_array_equal(parallel_request.f, serial_request.f)
    assert len(serial_request_adapter.calls) == 1
    assert len(joblib_request_adapter.calls) == 1
    assert joblib_request_adapter.pids == [os.getpid()]
    assert joblib_request_adapter.calls[0]["request_id"] == 9
    np.testing.assert_array_equal(
        joblib_request_adapter.calls[0]["candidate_ids"], [21, 22]
    )
    assert joblib_request_adapter.calls[0]["metadata"] == {"fidelity": 2}


def test_joblib_adapter_evaluates_object_batch_rows() -> None:
    from saealib.population.genome import ObjectBatch

    class PairAdapter:
        def transform(self, genomes, request):
            del request
            return ObjectBatch(
                [(float(row[0]), float(row[1])) for row in genomes.array]
            )

    x = np.array([[1.0, 2.0], [3.0, 4.0]])

    def f(row):
        return np.array([row[0] + row[1]])

    serial_problem = Problem(
        func=f,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[5.0, 5.0],
        evaluation_adapter=PairAdapter(),
    )
    joblib_problem = Problem(
        func=f,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-1.0, -1.0],
        ub=[5.0, 5.0],
        evaluation_adapter=PairAdapter(),
    )
    serial = SerialEvaluator().evaluate_batch(x, serial_problem)
    parallel = JoblibEvaluator(n_jobs=2, backend="threading").evaluate_batch(
        x, joblib_problem
    )
    np.testing.assert_array_equal(parallel.f, serial.f)


def test_joblib_adapter_retries_and_async_match_serial(checked_runtime) -> None:
    from saealib import (
        GA,
        AsyncEvaluator,
        CrossoverBLXAlpha,
        MutationUniform,
        Optimizer,
        RandomInitializer,
        SequentialSelection,
        TruncationSelection,
        max_gen,
    )
    from saealib.strategies import DirectStrategy

    results = []
    for kind in ("serial", "joblib", "async"):
        calls = [0]
        lock = threading.Lock()

        def f(x):
            with lock:
                calls[0] += 1
                first = calls[0] == 1
            if first:
                raise RuntimeError("the first route call fails")
            return np.array([float(len(x))])

        adapter = _AddingColumnAdapter()
        problem = Problem(
            func=f,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-1.0, -1.0],
            ub=[1.0, 1.0],
            evaluation_adapter=adapter,
        )
        inner = JoblibEvaluator(n_jobs=2, backend="threading")
        if kind == "serial":
            evaluator = SerialEvaluator(retry_limit=1)
        elif kind == "joblib":
            evaluator = JoblibEvaluator(n_jobs=2, backend="threading", retry_limit=1)
        else:
            evaluator = AsyncEvaluator(inner, max_workers=2, retry_limit=1)
        strategy = DirectStrategy(
            3,
            algorithm=GA(
                CrossoverBLXAlpha(prob=0.9, alpha=0.4),
                MutationUniform(prob_var=0.1),
                SequentialSelection(),
                TruncationSelection(),
            ),
        )
        optimizer = Optimizer(
            problem,
            strategy=strategy,
            initializer=RandomInitializer(3, 3, seed=0),
            termination=max_gen(0),
        )
        try:
            with checked_runtime(optimizer, seed=0, evaluator=evaluator) as runtime:
                state = runtime.run()
                archived = state.archive
                by_id = {
                    int(identifier): (
                        np.asarray(archived.get_array("x")[row], dtype=float),
                        np.asarray(archived.get_array("f")[row], dtype=float),
                    )
                    for row, identifier in enumerate(
                        archived.get_array("id")[: len(archived)]
                    )
                }
            assert len(adapter.calls) >= 2
            assert all(
                len(call["candidate_ids"]) == len(call["x"]) for call in adapter.calls
            )
            assert all(pid == os.getpid() for pid in adapter.pids)
            results.append(by_id)
        finally:
            close = getattr(evaluator, "close", None)
            if callable(close):
                close()
    assert results[0]
    for other in results[1:]:
        assert set(other) == set(results[0])
        for identifier in results[0]:
            np.testing.assert_array_equal(
                other[identifier][0], results[0][identifier][0]
            )
            np.testing.assert_array_equal(
                other[identifier][1], results[0][identifier][1]
            )


def test_request_defaults_to_raw_outputs_and_result_options_are_keyword_only():
    request = EvaluationRequest(
        np.int64(1), np.array([1], dtype=np.int64), np.ones((1, 1))
    )
    assert request.outputs == ("f", "g")
    positional = (
        np.ones((1, 1)),
        np.ones((1, 0)),
        np.array([1], dtype=np.int64),
    )
    construct: Any = EvaluationResult
    with pytest.raises(TypeError):
        construct(*positional)


def test_integer_only_adapter_outputs_reach_functions_unchanged() -> None:
    rows = [
        {"value": 0.25, "name": "first"},
        {"value": 0.75, "name": "second"},
    ]

    class DictAdapter:
        def __init__(self) -> None:
            self.inputs: list[np.ndarray] = []

        def transform(self, genomes: Any, request: Any) -> Any:
            del request
            self.inputs.append(np.array(genomes.array, copy=True))
            return list(rows[: len(genomes)])

    def dict_objective(row: Any) -> float:
        return float(row["value"])

    def dict_constraint(row: Any) -> float:
        return -1.0 if row["name"] == "first" else 0.5

    floats = np.array([[0.25], [0.75]])
    seen_float_inputs: list[np.ndarray] = []

    class FloatAdapter:
        def transform(self, genomes: Any, request: Any) -> Any:
            del genomes, request
            return floats.copy()

    def float_objective(row: Any) -> float:
        seen_float_inputs.append(np.asarray(row, copy=True))
        return float(row[0])

    def float_constraint(row: Any) -> float:
        return float(row[0] - 0.5)

    for evaluator in (
        SerialEvaluator(),
        JoblibEvaluator(n_jobs=1, backend="threading"),
    ):
        dict_adapter = DictAdapter()
        dict_problem = Problem(
            dict_objective,
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            variables=[IntegerVariable(0, 4)],
            constraints=[InequalityConstraint(dict_constraint)],
            evaluation_adapter=dict_adapter,
        )
        result = evaluator.evaluate_batch(np.array([[0.0], [4.0]]), dict_problem)
        np.testing.assert_allclose(result.f[:, 0], [0.25, 0.75])
        np.testing.assert_allclose(result.g[:, 0], [-1.0, 0.5])
        np.testing.assert_array_equal(dict_adapter.inputs[0][:, 0], [0.0, 4.0])

        float_problem = Problem(
            float_objective,
            dim=1,
            n_obj=1,
            direction=np.array([-1.0]),
            variables=[IntegerVariable(0, 4)],
            constraints=[InequalityConstraint(float_constraint)],
            evaluation_adapter=FloatAdapter(),
        )
        seen_float_inputs.clear()
        float_result = evaluator.evaluate_batch(np.array([[0.0], [4.0]]), float_problem)
        np.testing.assert_allclose(float_result.f[:, 0], [0.25, 0.75])
        np.testing.assert_allclose(float_result.g[:, 0], [-0.25, 0.25])
        assert seen_float_inputs
        assert all(item.dtype == np.dtype(np.float64) for item in seen_float_inputs)
        np.testing.assert_array_equal(seen_float_inputs[0], [0.25])


def test_custom_evaluator_applying_adapter_passes_output_unchanged() -> None:
    rows = [
        {"value": 0.25, "name": "first"},
        {"value": 0.75, "name": "second"},
    ]

    class DictAdapter:
        def transform(self, genomes: Any, request: Any) -> Any:
            del request
            return list(rows[: len(genomes)])

    seen: list[dict[str, Any]] = []

    def objective(row: Any) -> float:
        seen.append(dict(row))
        return float(row["value"])

    def constraint(row: Any) -> float:
        return -1.0 if row["name"] == "first" else 0.5

    class AdapterEvaluator(Evaluator):
        def evaluate_batch(self, x: Any, problem: Problem) -> EvaluationResult:
            genomes = (
                x
                if isinstance(x, DenseVectorBatch)
                else DenseVectorBatch(np.atleast_2d(np.asarray(x, dtype=float)))
            )
            query = EvaluationQuery(
                request_id=np.int64(0),
                candidate_ids=np.arange(len(genomes), dtype=np.int64),
            )
            adapter = problem.evaluation_adapter
            assert adapter is not None
            payload = adapter.transform(genomes, query)
            f_rows = []
            g_rows = []
            for index in range(len(genomes)):
                row = payload[index]
                g_rows.append(problem.evaluate_constraints(row))
                f_rows.append(problem.evaluate(row))
            return EvaluationResult(
                f=np.asarray(f_rows, dtype=float).reshape(len(f_rows), 1),
                g=np.asarray(g_rows, dtype=float).reshape(len(g_rows), 1),
            )

    problem = Problem(
        objective,
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(0, 4)],
        constraints=[InequalityConstraint(constraint)],
        evaluation_adapter=DictAdapter(),
    )
    result = AdapterEvaluator().evaluate_batch(np.array([[0.0], [4.0]]), problem)
    np.testing.assert_allclose(result.f[:, 0], [0.25, 0.75])
    np.testing.assert_allclose(result.g[:, 0], [-1.0, 0.5])
    assert [item["name"] for item in seen] == ["first", "second"]


@pytest.mark.parametrize("call", ["batch", "request"])
def test_joblib_evaluator_passes_integers_to_integer_only_problem(call: str) -> None:
    seen: list[np.dtype[Any]] = []

    class RecordingProblem(Problem):
        def evaluate_constraints(self, x: Any) -> np.ndarray:
            seen.append(np.asarray(x).dtype)
            return super().evaluate_constraints(x)

        def evaluate(self, x: Any) -> np.ndarray:
            seen.append(np.asarray(x).dtype)
            return super().evaluate(x)

    problem = RecordingProblem(
        lambda x: float(np.sum(np.asarray(x) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-2, 2), IntegerVariable(-2, 2)],
        constraints=[InequalityConstraint(lambda x: float(x[0]))],
    )
    evaluator = JoblibEvaluator(n_jobs=1, backend="threading")
    x = np.array([[0.0, 0.0], [1.0, -1.0]])
    if call == "batch":
        evaluator.evaluate_batch(x, problem)
    else:
        evaluator.evaluate_request(
            EvaluationRequest(
                request_id=np.int64(7),
                candidate_ids=np.array([11, 12], dtype=np.int64),
                payload=DenseVectorBatch(x),
            ),
            problem,
        )
    assert seen
    assert all(np.issubdtype(dtype, np.integer) for dtype in seen)
