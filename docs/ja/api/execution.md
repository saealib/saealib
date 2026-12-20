---
primary_layer: layer4
related_layers: [layer3]
page_type: reference
---

# 実行API

実行APIは、評価器、初期化器、非同期評価スケジューラーを公開します。 `Runner` は内部実装であるため、この公開一覧には含めません。

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.execution.AsyncEvaluationScheduler
```

評価器、評価Request、初期化器の詳細は [Evaluation](evaluation.md) と [Initialization](initialization.md) を参照してください。
