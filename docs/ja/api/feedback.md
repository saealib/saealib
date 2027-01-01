---
primary_layer: layer4
related_layers: [layer2, layer3]
page_type: reference
---

# フィードバックAPI

Feedback名前空間は、戦略がアルゴリズムの`tell()`呼び出しに渡す値と、その値を埋める観測を選ぶ方針を公開します。

## フィードバックビルダー

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.feedback.FeedbackBuilder
   saealib.feedback.TrueOnly
   saealib.feedback.Predicted
   saealib.feedback.Mixed
   saealib.feedback.NoFeedback
   saealib.feedback.ComparatorWorstFallback
```

`sl.feedback.TrueOnly`は真の評価だけを使い、`sl.feedback.Predicted`は各行の`evaluated_mask`をfalseにしてサロゲートによる目的値予測を使い、`sl.feedback.Mixed`は真の値を優先して不足する行を予測で埋め、`sl.feedback.NoFeedback`は空のフィードバック結果を返します。`sl.feedback.ComparatorWorstFallback`は別のビルダーを包み、利用できる値がない候補にフォールバック方針を適用します。

## 方針

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.feedback.SelectionPolicy
   saealib.feedback.FallbackPolicy
```

`SelectionPolicy`は同じ量に対する競合する観測レコードを、出所、忠実度、順序、状態、バッチ位置で順序付けます。`FallbackPolicy`は値が欠けた候補に使う出所ラベルとマスクを決めます。

## フィードバック結果

`FeedbackResult`は`sl.algorithm.Algorithm.tell()`に渡される密な値です。候補IDは一意で、`f`、`g`、`cv`、`evaluated_mask`、`source`、`artifacts`は同じ行数と形状の規則に従います。

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.FeedbackResult
```
