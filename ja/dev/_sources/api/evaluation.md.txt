---
primary_layer: layer2
related_layers: [layer3, layer4]
page_type: reference
---

# 評価

## Evaluatorと評価リクエスト

Evaluatorは、payloadが`GenomeBatch`（または密な配列）の`EvaluationRequest`を受け取り、`EvaluationResult`を返します。
`Problem.evaluation_adapter`が設定されている場合、`Problem.evaluate_batch()`は`EvaluationAdapter.transform(genomes, request)`の戻り値を受け取ります。未設定でpayloadが`DenseVectorBatch`の場合、`SerialEvaluator`は`DenseVectorBatch.array`をpayloadとして使います。
`EvaluationResult`では、`f`、`g`、`cv`の形状と行数が一致している必要があります。`candidate_ids`を指定した場合は一意で、結果の行数と一致しなければなりません。`Evaluator.submit`が`candidate_ids`を返す場合は、リクエストの候補IDと完全に一致しなければなりません。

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

`AsyncEvaluator`は別のEvaluatorを包む（または自身で評価する）ことができ、`max_workers`、`max_pending`、`timeout`、`retry_limit`、`on_failure`で送信する処理を制限します。
失敗はリクエスト全体に適用されます。1行の失敗がバッチを失敗させるため、`SerialEvaluator`では`on_failure="skip"`がそのリクエストの計算済みの行も破棄します。

## 評価ポリシーと計画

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
