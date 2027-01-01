---
primary_layer: layer2
related_layers: [layer3, layer4]
page_type: reference
---

# 評価

## Evaluatorと評価リクエスト

Evaluatorは、payloadが`GenomeBatch`（または密な配列）の`EvaluationRequest`を受け取り、`EvaluationResult`を返します。
`Problem.evaluation_adapter`が設定されている場合、`sl.evaluator.Serial`は呼び出し元プロセスでリクエストごとに1回`EvaluationAdapter.transform(genomes, request)`を呼んで戻り値を`Problem.evaluate_batch()`に渡し、`sl.evaluator.Joblib`も同じ呼び方で変換した行をワーカー内で評価します。未設定でpayloadが`DenseVectorBatch`の場合、`sl.evaluator.Serial`は`DenseVectorBatch.array`をpayloadとして使います。
`EvaluationResult`が持つのは生の`f`と`g`（`cv`なし）で、その形状と行数が一致している必要があります。行はリクエストの順序でなければならず、`candidate_ids`を指定した場合は一意で、結果の行数と一致し、リクエストの候補IDとその順序どおりに等しくなければなりません。`sl.evaluator.Evaluator.submit`が`candidate_ids`を返す場合は、リクエストの候補IDと順序どおりに完全一致しなければなりません。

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

`sl.evaluator.Async`は別のEvaluatorを包む（または自身で評価する）ことができ、`max_workers`、`max_pending`、`timeout`、`retry_limit`、`on_failure`で送信する処理を制限します。
失敗はその行に留まります。リクエストが計算済みの行は候補ID付きで保持され、残りの行だけが再試行・再課金されます。`on_failure="skip"`または再試行では提出内の後続行も実行され、`on_failure="raise"`かつ`retry_limit=0`では、`sl.evaluator.Serial`は最初の失敗行で停止し、`sl.evaluator.Joblib`はリクエストの全行を評価して計算済みの行を保持したうえで、行の順で最初の失敗を送出します。どちらの評価器でも、目的値または制約値の個数が合わない行は失敗になります。目的値、生の制約値、制約違反のいずれかのNaNがその行の失敗となり、正負の無限大は有効な値のままです。自作評価器が成功行を残すには、成功行を候補ID付きで`PARTIAL`更新、またはエラーを伴う終端`FAILED`更新として返します。リクエスト全体の例外は全行の失敗になります。無限大の目的値や生の制約値はフィードバック、アーカイブ、`Result`に値として保持され、最良側の無限大の目的値は最良として並び、制約を満たすときに答えとなり、実行ごとに1回`RuntimeWarning`を送出します。数値の学習データ集合は無限大の目的値を学習から除き、目的値からアーカイブの参照値を求める組み込み獲得関数は境界内にあり目的値が有限の行だけを使います。失敗した評価は無限大を返すのではなく、例外を送出するか、NaNを返して`on_failure="skip"`を使ってください。`on_failure="raise"`の失敗は`step()`または`run()`から送出され、もう一度呼ぶと最後に公開された観測から続行します。計算済みの行は保たれ、残りの行は再試行されて再課金されます。

## 評価ポリシーと計画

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

`sl.evaluation_planner.Fidelity`と`sl.evaluation_planner.FidelityPromotion`は拒否に到達できるよう公開されていますが、このベータではそれらを含む設定は実行前に拒否されます。低い忠実度の段の値が答えとして返る可能性があり、評価関数を指定する新しい方法がこれらを置き換える予定です。
