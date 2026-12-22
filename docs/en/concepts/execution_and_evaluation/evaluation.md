---
primary_layer: layer2
related_layers: [layer3, layer4]
page_type: concept
---

# Evaluator

`OptimizationStrategy` creates an `EvaluationPlan` and the Runtime delegates evaluation to the selected Evaluator.

## Evaluator's role

An Evaluator receives an `EvaluationRequest` and returns an `EvaluationResult`.
The request carries a request ID, candidate IDs, a payload (`GenomeBatch` or dense array), requested outputs, and metadata. The Runtime matches returned rows by candidate ID; `EvaluationResult.f`, `g`, and `cv` must have matching row counts, and `candidate_ids` must be unique and match the result row count when present.

When `Problem.evaluation_adapter` is set, `SerialEvaluator` calls `EvaluationAdapter.transform(genomes, request)` and passes that return value to `Problem.evaluate_batch()`. When it is unset and the payload is a `DenseVectorBatch`, `SerialEvaluator` passes `DenseVectorBatch.array` as the payload.

`EvaluationResult` is a dataclass holding:

- **`f`**: Objective values, shape `(n, n_obj)`.
- **`g`**: Raw constraint values, shape `(n, n_constraints)`, or `(n, 0)` with no constraints.
- **`cv`**: Aggregated constraint violation per candidate, shape `(n,)`, or zeros with no constraints.
- **`candidate_ids`**: Candidate ID for each result row, when provided.
- **`cost`**, **`noise`**, **`outputs`**: Optional evaluation cost, noise, and extra output arrays.

## Built-in Evaluators

| Class | Parameters | Characteristics |
|---|---|---|
| `SerialEvaluator` | `retry_limit=0, on_failure="raise"` | Evaluates candidates sequentially. The default |
| `JoblibEvaluator` | `n_jobs=-1, backend="loky", retry_limit=0, on_failure="raise", **joblib_kwargs` | Evaluates candidates in parallel via `joblib.Parallel` |
| `AsyncEvaluator` | `evaluator=None, *, max_workers=1, max_pending=None, timeout=None, max_reserved_fe=None, max_reserved_cost=None, retry_limit=0, on_failure="raise"` | Submits requests and exposes non-blocking lifecycle operations |

Using `JoblibEvaluator` requires the `parallel` extra (`pip install saealib[parallel]`); if not installed, it raises `ImportError` at construction time.
Besides `backend`'s default `"loky"` (a process pool serializing with cloudpickle), you can switch to third-party backends like `"dask"`/`"ray"` with a single parameter change (the corresponding package and cluster are required separately).
In configurations using multiple `JoblibEvaluator`s at once, such as an island model, CPU cores can end up over-reserved.
Either limit each island's `n_jobs` to `1` and control overall concurrency via the parallelism across islands, or use `joblib.parallel_backend` as a context manager to limit the number of inner workers.

For asynchronous evaluation, pass an `AsyncEvaluator` wrapping a batch evaluator to `Optimizer.create_runtime(evaluator=...)` together with a refilling strategy such as `SteadyStateStrategy`.
Each candidate is managed as a pending request while the runtime applies updates to the Population and Archive as they arrive.
Because results are applied as they arrive, completion order changes population updates and later proposals even with the same seed. The seed reproduces an asynchronous run only when the same results are applied in the same order and batches; the current runtime does not record or replay that order and those batches. Use serial evaluation and a deterministic objective for runs that should be order-independent.
The evaluator exposes `submit`, `collect`, `acknowledge`, `cancel`, `detach`, and `evaluation_limits` for custom asynchronous integrations.

Select the evaluator with `Optimizer.create_runtime(evaluator=...)`:

```python
from saealib import Optimizer, Problem, max_fe
from saealib.evaluators import AsyncEvaluator, SerialEvaluator

problem = Problem(
    lambda x: float((x[0] - 1.0) ** 2),
    dim=1,
    n_obj=1,
    direction=[-1.0],
    lb=[-2.0],
    ub=[2.0],
)
optimizer = Optimizer(problem, termination=max_fe(12))
with optimizer.create_runtime(
    seed=0,
    evaluator=AsyncEvaluator(SerialEvaluator(), max_workers=2, max_pending=2),
) as runtime:
    runtime.run()
    result = runtime.result()
print(result.fe)
```

`RepeatedEvaluation` returns one `EvaluationPlan` request per replicate with stable candidate IDs.
The Runtime owns request capacity, budget, and lifecycle; `EvaluationLimits` exposes the limits an evaluator asks it to apply.
A failure covers its own row: rows a request already computed are kept with their candidate IDs, and only the remaining rows are retried and charged again. With `on_failure="skip"` or retries, later rows of the submission still run; with `on_failure="raise"` and `retry_limit=0`, evaluation stops at the first failing row. Only NaN is a failure, in an objective, raw constraint value or constraint violation; positive and negative infinity remain valid values. A custom evaluator keeps successful rows by returning them with their candidate IDs in a `PARTIAL` update or a terminal `FAILED` update carrying its error; a whole-request exception fails every row.

## Implementing a custom Evaluator

The following example is a synchronous Evaluator that implements `evaluate_batch()`.
For non-vector Genomes, define the payload passed to the evaluation function with `EvaluationAdapter`.

```python
import numpy as np
from saealib import EvaluationResult, Evaluator


class ReversedOrderEvaluator(Evaluator):
    """An Evaluator that evaluates candidates in reverse order, from the end."""

    def evaluate_batch(self, x, problem):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        n = len(x)
        f = np.empty((n, problem.n_obj), dtype=float)
        g = np.empty((n, problem.n_constraints), dtype=float)
        cv = np.zeros(n, dtype=float)
        for i in reversed(range(n)):
            g_i, cv_i = problem.evaluate_constraints(x[i])
            f[i] = problem.evaluate(x[i], g_i)
            g[i] = g_i
            cv[i] = cv_i
        return EvaluationResult(f=f, g=g, cv=cv)
```

Keep the order that calls `problem.evaluate_constraints(xi)` before `problem.evaluate(xi, g_i)`.
[ConstraintHandler](../problem_and_ranking/constraints.md) uses constraint values to correct the objective, so reversing this order applies the correction incorrectly.

## Related components

- [Problem](../problem_and_ranking/problem.md): Where the objective and constraint functions evaluated by `evaluate_batch` are defined
- [ConstraintHandler](../problem_and_ranking/constraints.md): Aggregates constraint violation and corrects the objective value inside `problem.evaluate`
- [Initializer](initialization.md): Proposes the initial candidates that the runtime evaluates
- [strategies](strategies.md): Uses the evaluation plan and the selected evaluator each step
- [Feedback](../observation_and_state/feedback.md): The Feedback structure that passes evaluation results to the Algorithm

## References

- {py:class}`saealib.Evaluator`
- {py:class}`saealib.SerialEvaluator`
- {py:class}`saealib.JoblibEvaluator`
- {py:class}`saealib.AsyncEvaluator`
- {py:class}`saealib.EvaluationRequest`
- {py:class}`saealib.EvaluationResult`
- {py:class}`saealib.EvaluationLimits`
