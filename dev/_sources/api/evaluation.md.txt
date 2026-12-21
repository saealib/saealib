---
primary_layer: layer2
related_layers: [layer3, layer4]
page_type: reference
---

# Evaluation

## Evaluators and evaluation requests

An evaluator receives an `EvaluationRequest` whose payload is a `GenomeBatch` (or a dense array) and returns an `EvaluationResult`.
When `Problem.evaluation_adapter` is set, `Problem.evaluate_batch()` receives the return value of `EvaluationAdapter.transform(genomes, request)`. When it is unset and the payload is a `DenseVectorBatch`, `SerialEvaluator` uses `DenseVectorBatch.array` as the payload.
`EvaluationResult` requires shape and row-count consistency for `f`, `g`, and `cv`; when `candidate_ids` is provided, it must be unique and match the result row count. When `Evaluator.submit` returns `candidate_ids`, they must exactly match the request's candidate IDs.

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.Evaluator
   saealib.SerialEvaluator
   saealib.JoblibEvaluator
   saealib.AsyncEvaluator
   saealib.EvaluationAdapter
   saealib.EvaluationRequest
   saealib.EvaluationResult
   saealib.EvaluationHandle
   saealib.EvaluationQuery
   saealib.EvaluationUpdate
   saealib.PendingEvaluation
   saealib.EvaluationErrorInfo
   saealib.EvaluationLimits
```

`AsyncEvaluator` wraps another evaluator (or evaluates through itself) and limits submitted work with `max_workers`, `max_pending`, `timeout`, `retry_limit`, and `on_failure`.
A failure applies to the whole request: one failing row fails a batch, so with `SerialEvaluator` `on_failure="skip"` drops the rows that request computed.

## Evaluation policies and plans

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.EvaluationPlanner
   saealib.EvaluationPlan
   saealib.EvaluateAll
   saealib.TopKEvaluation
   saealib.RatioEvaluation
   saealib.RepeatedEvaluation
   saealib.FidelityEvaluation
   saealib.FidelityPromotion
   saealib.ReplicateSummary
   saealib.aggregate_replicates
```
