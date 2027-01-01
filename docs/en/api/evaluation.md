---
primary_layer: layer2
related_layers: [layer3, layer4]
page_type: reference
---

# Evaluation

## Evaluators and evaluation requests

An evaluator receives an `EvaluationRequest` whose payload is a `GenomeBatch` (or a dense array) and returns an `EvaluationResult`.
When `Problem.evaluation_adapter` is set, `sl.evaluator.Serial` calls `EvaluationAdapter.transform(genomes, request)` once per request in the calling process and passes the return value to `Problem.evaluate_batch()`, while `sl.evaluator.Joblib` calls it the same way and evaluates its rows in the workers. When it is unset and the payload is a `DenseVectorBatch`, `sl.evaluator.Serial` uses `DenseVectorBatch.array` as the payload.
`EvaluationResult` carries raw `f` and `g` (no `cv`) and requires their shape and row-count consistency; its rows must be in the request order, and when `candidate_ids` is provided it must be unique, match the result row count, and equal the request's candidate IDs in that order. When `sl.evaluator.Evaluator.submit` returns `candidate_ids`, they must exactly match the request's candidate IDs in order.

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.evaluator.Evaluator
   saealib.evaluator.Serial
   saealib.evaluator.Joblib
   saealib.evaluator.Async
   saealib.evaluator.EvaluationAdapter
   saealib.evaluator.EvaluationRequest
   saealib.evaluator.EvaluationResult
   saealib.evaluator.EvaluationHandle
   saealib.evaluator.EvaluationQuery
   saealib.evaluator.EvaluationUpdate
   saealib.evaluator.PendingEvaluation
   saealib.evaluator.EvaluationErrorInfo
   saealib.evaluator.EvaluationLimits
   saealib.evaluator.EvaluationStatus
```

`sl.evaluator.Async` wraps another evaluator (or evaluates through itself) and limits submitted work with `max_workers`, `max_pending`, `timeout`, `retry_limit`, and `on_failure`.
A failure covers its own row: rows a request already computed are kept with their candidate IDs, and only the remaining rows are retried and charged again. With `on_failure="skip"` or retries, later rows of the submission still run; with `on_failure="raise"` and `retry_limit=0`, `sl.evaluator.Serial` stops at the first failing row, while `sl.evaluator.Joblib` evaluates every row of the request, keeps the computed ones, and then raises the first failure in row order. A row with a wrong number of objective or constraint values fails with both evaluators. A NaN objective, raw constraint value or constraint violation fails its row, while positive and negative infinity remain valid values. A custom evaluator keeps successful rows by returning them with their candidate IDs in a `PARTIAL` update or a terminal `FAILED` update carrying its error; a whole-request exception fails every row. An infinite objective or raw constraint value is kept in feedback, archives, and results, and an objective infinite on its best side ranks best and becomes the answer when it satisfies the constraints and emits one `RuntimeWarning` per run; numeric training sets leave infinite targets out of learning and built-in acquisitions that derive archive references from objectives use only rows inside the bounds with finite objective values. A failed evaluation should therefore raise an exception, or return NaN together with `on_failure="skip"`, rather than return an infinity.

## Evaluation policies and plans

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.evaluation_planner.EvaluationPlanner
   saealib.evaluation_planner.EvaluationPlan
   saealib.evaluation_planner.EvaluateAll
   saealib.evaluation_planner.TopK
   saealib.evaluation_planner.Ratio
   saealib.evaluation_planner.Repeated
   saealib.evaluation_planner.ReplicateSummary
   saealib.evaluation_planner.aggregate_replicates
   saealib.evaluation_planner.Fidelity
   saealib.evaluation_planner.FidelityPromotion
```

`sl.evaluation_planner.Fidelity` and `sl.evaluation_planner.FidelityPromotion` remain exported so the refusal is reachable, but any configuration that contains them is refused before a run in this beta: a lower fidelity level could be returned as the answer, and a new way to name evaluation functions will replace them.
