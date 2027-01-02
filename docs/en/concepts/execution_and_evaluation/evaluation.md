---
primary_layer: layer2
related_layers: [layer3, layer4]
page_type: concept
---

# Evaluator

`sl.strategy.OptimizationStrategy` creates an `EvaluationPlan` and the Runtime delegates evaluation to the selected Evaluator.

## Evaluator's role

An Evaluator receives an `EvaluationRequest` and returns an `EvaluationResult`.
The request carries a request ID, candidate IDs, a payload (`GenomeBatch` or dense array), requested outputs, and metadata. Returned rows must be in the same order as `request.candidate_ids`: row `i` of `EvaluationResult.f` and `g` answers `request.candidate_ids[i]`. `EvaluationResult.f` and `g` must have matching row counts; when `candidate_ids` is present it must be unique, match the result row count, and equal `request.candidate_ids` in that order. The runtime does not reorder rows by candidate ID.

When `Problem.evaluation_adapter` is set, `sl.evaluator.Serial` and `sl.evaluator.Joblib` call `EvaluationAdapter.transform(genomes, request)` once per request in the calling process. `sl.evaluator.Serial` passes that return value to `Problem.evaluate_batch()`; `sl.evaluator.Joblib` evaluates its rows in the workers. When it is unset and the payload is a `DenseVectorBatch`, `sl.evaluator.Serial` passes `DenseVectorBatch.array` as the payload.

`EvaluationResult` is a dataclass holding:

- **`f`**: Raw objective values, shape `(n, n_obj)`.
- **`g`**: Raw constraint values, shape `(n, n_constraints)`, or `(n, 0)` with no constraints.
- **`candidate_ids`**: Candidate ID for each result row, when provided.
- **`cost`**, **`noise`**, **`outputs`**: Optional evaluation cost, noise, and extra output arrays. A given `cost` must be finite and non-negative; NaN, infinite, and negative costs raise `ValidationError`.

## Built-in Evaluators

| Class | Parameters | Characteristics |
|---|---|---|
| `sl.evaluator.Serial` | `retry_limit=0, on_failure="raise"` | Evaluates candidates sequentially. The default |
| `sl.evaluator.Joblib` | `n_jobs=-1, backend="loky", retry_limit=0, on_failure="raise", **joblib_kwargs` | Evaluates candidates in parallel via `joblib.Parallel` |
| `sl.evaluator.Async` | `evaluator=None, *, max_workers=1, max_pending=None, timeout=None, max_reserved_fe=None, max_reserved_cost=None, retry_limit=0, on_failure="raise"` | Submits requests and exposes non-blocking lifecycle operations |

Using `sl.evaluator.Joblib` requires the `parallel` extra (`pip install saealib[parallel]`); if not installed, it raises `ImportError` at construction time.
Besides its default `"loky"` (a process pool serializing with cloudpickle), `backend` accepts `"threading"`, `"multiprocessing"`, and the name of a third-party backend registered with joblib, such as `"dask"` or `"ray"`. saealib is tested with the first three only.
With more than one worker, `"multiprocessing"` needs a problem that `pickle` can serialize, so define its functions at module level; any other problem is refused with a `ValidationError`.
On Linux with Python 3.14 or newer, scripts that use several processes need an `if __name__ == "__main__":` guard, and custom components must be registered at module level.
An exception that cannot be sent back from a worker process fails its row as an `EvaluationError` holding the type name and message.
With `"loky"`, a worker process that dies fails every row of its request, because the row that caused it is unknown; a retry runs in a new worker. `"multiprocessing"` does not notice a dead worker, and the request never ends, so use `"loky"` when the evaluation can crash.
In configurations using multiple `sl.evaluator.Joblib`s at once, such as an island model, CPU cores can end up over-reserved.
Choose each evaluator's `n_jobs` so that their sum fits the available cores. A surrounding `joblib.parallel_backend` does not change the number of workers, because the evaluator passes its own `n_jobs`.

For asynchronous evaluation, pass an `sl.evaluator.Async` wrapping a batch evaluator to `Optimizer.create_runtime(evaluator=...)` together with a refilling strategy such as `sl.strategy.SteadyState`. A refilling strategy refuses an algorithm that has a single pending ask or updates every row of the working population, such as `PSO`; use `sl.strategy.Direct()` with `sl.evaluator.Async` for such an algorithm.
Each candidate is managed as a pending request while the runtime applies updates to the Population and Archive as they arrive.
Because results are applied as they arrive, a different completion order can change population updates and later proposals even with the same seed. For runs that must be reproducible, use serial evaluation and a deterministic objective; [Runtime](../../framework/runtime.md) gives the full conditions.
The evaluator exposes `submit`, `collect`, `acknowledge`, `cancel`, `detach`, and `evaluation_limits` for custom asynchronous integrations.
The runtime enforces `max_pending`: it reads the limit from `evaluation_limits` and submits no request beyond it. `submit` itself does not count requests, so code that calls it directly has to keep the limit.
`detach` stops waiting for a request that is still running. A request that has completed keeps its state, and `collect` still returns its result.
`runtime.close()` does not close an evaluator you passed in; call `sl.evaluator.Async.close()` when the last run that uses it is over.

Select the evaluator with `Optimizer.create_runtime(evaluator=...)`:

```python
import saealib as sl

problem = sl.Problem(
    lambda x: float((x[0] - 1.0) ** 2),
    dim=1,
    n_obj=1,
    direction=[-1.0],
    lb=[-2.0],
    ub=[2.0],
)
optimizer = sl.Optimizer(problem, termination=sl.max_fe(12))
with optimizer.create_runtime(
    seed=0,
    evaluator=sl.evaluator.Async(sl.evaluator.Serial(), max_workers=2, max_pending=2),
) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe)
```

`sl.evaluation_planner.Repeated` returns one `EvaluationPlan` request per replicate with stable candidate IDs. The initial candidates are evaluated with the same number of replicates.
When `max_pending` or `max_reserved_fe` splits a request, the candidates are divided and every part keeps all replicates. With `on_failure="skip"`, a candidate keeps the mean of its successful replicates, whichever replicate fails or times out and in whatever order they arrive. It is lost only when all its replicates fail.
A hard evaluation budget smaller than the number of replicates raises `ConfigurationError` before the run starts.
The Runtime owns request capacity, budget, and lifecycle; `EvaluationLimits` exposes the limits an evaluator asks it to apply.
A failure covers its own row: rows a request already computed are kept with their candidate IDs, and only the remaining rows are retried and charged again. With `on_failure="skip"` or retries, later rows of the submission still run; with `on_failure="raise"` and `retry_limit=0`, `sl.evaluator.Serial` stops at the first failing row, while `sl.evaluator.Joblib` evaluates every row of the request, keeps the computed ones, and then raises the first failure in row order. A row with a wrong number of objective or constraint values fails with `sl.evaluator.Serial` and `sl.evaluator.Joblib`; one objective value is not copied to several objectives. Among the values themselves only NaN is a failure, in an objective or raw constraint value; positive and negative infinity remain valid evaluator values, and the default violation aggregator keeps a `+inf` violation as `+inf`; a custom aggregator may return `+inf` but must not return NaN or a negative value. A custom evaluator keeps successful rows by returning them with their candidate IDs in a `PARTIAL` update or a terminal `FAILED` update carrying its error; a whole-request exception fails every row. An infinite objective or raw constraint value is kept in {term}`feedback <feedback>`, archives, and results, and an objective infinite on its best side ranks best and becomes the answer when it satisfies the constraints and emits one `RuntimeWarning` per run; numeric training sets leave infinite targets out of learning and built-in acquisitions that derive archive references from objectives use only rows inside the bounds with finite objective values. A failed evaluation should therefore raise an exception, or return NaN together with `on_failure="skip"`, rather than return an infinity.

### Failed steps, repeats, and evaluation history

A successful evaluation from a step whose application later fails is not discarded. When the next attempt uses a different plan, rows whose values arrived are recovered into the main archive with fresh candidate IDs; they are not passed to `tell`, and they are not charged again. A repeated evaluation of the same point keeps the first received value in the main archive, while `tell` receives the current {term}`delivery <delivery>`'s value. In a refilling run, a failed step whose next {term}`trial <trial>` {term}`proposes <propose>` a different plan cancels evaluations that were still in flight; they remain charged and do not enter the archive, while a non-refilling run waits for them. When a repeat with the same arguments returns inconsistent values, the run emits one `RuntimeWarning`. On objectives whose values change between evaluations, `tell` receives the current delivery while the main archive and `result()` keep the first received value, so the archived best may differ from the current best. Failed evaluations never enter the main archive; they remain in the `evaluation` {term}`history table <history table>` only. Every attempt, including failures, is retained in the evaluation history, and request IDs are never reused or rolled back. A result of the same request delivered twice is counted once.

### Evaluation plans

`EvaluationPlan` holds an ordered tuple of `PlannedEvaluation` requests and a `completion_rule`.
`EvaluationPlan.of(candidate_ids, *, completion_rule="all_requests_completed", **request)` returns a plan with one request for `candidate_ids`: the candidate IDs must be unique, and `request` takes the fields of `PlannedEvaluation`, namely `replicates` (a positive integer, default 1) and `metadata` (a picklable mapping). `EvaluationPlan.of` refuses a `fidelity=` keyword. Any configuration that contains `sl.evaluation_planner.Fidelity` or `sl.evaluation_planner.FidelityPromotion` is refused before a run in this beta, whichever way its level is passed: a lower {term}`fidelity <fidelity>` level could be returned as the answer, and a new way to name evaluation functions will replace them. Loading a preset that contains either planner raises the same error. A planned request that carries a fidelity level is also refused before it is evaluated, including a continuation request.
The same candidate ID cannot appear in two requests of one plan.

```python
import saealib as sl

plan = sl.evaluation_planner.EvaluationPlan.of(
    [3, 5], replicates=2, metadata={"source": "docs"}
)
print(plan.requests[0].candidate_ids.tolist(), plan.requests[0].replicates)
```

## Implementing a custom Evaluator

The following example is a synchronous Evaluator that implements `evaluate_batch()`.
For non-vector {term}`Genomes <genome>`, define the payload passed to the evaluation function with `EvaluationAdapter`.

```python
import numpy as np
import saealib as sl


class ReversedOrderEvaluator(sl.evaluator.Evaluator):
    """An Evaluator that evaluates candidates in reverse order, from the end."""

    def evaluate_batch(self, x, problem):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        n = len(x)
        f = np.empty((n, problem.n_obj), dtype=float)
        g = np.empty((n, problem.n_constraints), dtype=float)
        for i in reversed(range(n)):
            f[i] = problem.evaluate(x[i])
            g[i] = problem.evaluate_constraints(x[i])
        return sl.evaluator.EvaluationResult(f=f, g=g)
```

Return raw values only: `problem.evaluate()` is the raw objective and `problem.evaluate_constraints()` is the raw constraint vector. The runtime derives `cv` later with the optimizer's [violation aggregator](../problem_and_ranking/constraints.md).

### Which method to override

The runtime always calls `evaluate_request(request, problem)`, whose default implementation calls `evaluate_batch(x, problem)`.

- Override `evaluate_batch` to compute the values of a batch.
- Override `evaluate_request` when you need the candidate IDs or the metadata of the request.

`sl.evaluator.Serial` and `sl.evaluator.Joblib` keep the successful rows of a failed request in `evaluate_request`. When `evaluate_batch` is overridden, on a subclass or on the instance, their `evaluate_request` calls the override instead, also when you reach it through `super().evaluate_request(request, problem)` or `sl.evaluator.Async`. An exception from the override then fails every row of the request, because the override may change the values that `super().evaluate_batch(x, problem)` returns. To keep the successful rows, override only `evaluate_request`. An `evaluate_batch` override must not call `super().evaluate_request()`, which would call the override again without end.

An override of `evaluate_batch` that passes the `x` it received to `super().evaluate_batch(x, problem)` in the same thread gives the problem's evaluation adapter the running request. With another array, the adapter receives request 0 and row numbers as candidate IDs.

## Related components

- [Problem](../problem_and_ranking/problem.md): Where the objective and constraint functions evaluated by `evaluate_batch` are defined
- [Constraints and violation aggregation](../problem_and_ranking/constraints.md): Defines constraints and turns raw `g` into `cv` in the runtime
- [sl.initializer.Initializer](initialization.md): Proposes the initial candidates that the runtime evaluates
- [strategies](strategies.md): Uses the evaluation plan and the selected evaluator each step
- [Feedback](../observation_and_state/feedback.md): The Feedback structure that passes evaluation results to the Algorithm

## References

- {py:class}`sl.evaluator.Evaluator`
- {py:class}`saealib.evaluator.Serial`
- {py:class}`saealib.evaluator.Joblib`
- {py:class}`saealib.evaluator.Async`
- {py:class}`saealib.evaluator.EvaluationRequest`
- {py:class}`saealib.evaluator.EvaluationResult`
- {py:class}`saealib.evaluator.EvaluationLimits`
