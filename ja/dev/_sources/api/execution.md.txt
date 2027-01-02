---
primary_layer: layer4
related_layers: [layer3]
page_type: reference
---

# 実行API

実行APIは、ランタイムハンドル、Islands、履歴、コミットポイントで適用するコマンドと遷移を公開します。

評価器と初期化器は[Evaluation](evaluation.md)と[Initialization](initialization.md)、実行のライフサイクル、コントローラー登録、コミットポイントのコマンドは[Runtime](../framework/runtime.md)を参照してください。

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.Runtime
   saealib.execution.History
   saealib.SetParameter
   saealib.ReplaceComponent
   saealib.ReplaceInPopulation
   saealib.transition.Transition
   saealib.transition.TransitionContext
   saealib.transition.Chain
   saealib.transition.EvaluateRows
   saealib.transition.EvaluatedRows
   saealib.transition.StagedColumns
   saealib.execution.step_status.StepStatus
```
