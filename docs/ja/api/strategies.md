---
primary_layer: layer2
related_layers: [layer3]
page_type: reference
---

# 最適化戦略

組み込みStrategyは、候補生成、評価計画、Feedback、Population更新を構成します。
独自Strategyは`sl.strategy.OptimizationStrategy`を継承し、`propose()`と`apply_results()`を実装して、ランタイムの提案型を返し、受け取ります。

## 基底

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.strategy.OptimizationStrategy
```

## 実装

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.strategy.GenerationBased
   saealib.strategy.IndividualBased
   saealib.strategy.PreSelection
   saealib.strategy.Direct
   saealib.strategy.SteadyState
```

## Island実行

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.Islands
```

## 提案型

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.strategy.Progress
   saealib.strategy.Proposal
   saealib.strategy.ProposalResults
```
