---
primary_layer: layer2
related_layers: [layer3]
---

# 獲得関数

## 基底

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.acquisition.AcquisitionFunction
   saealib.AcquisitionResult
   saealib.acquisition.PointwiseAcquisition
```

## 実装

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.acquisition.ExpectedImprovement
   saealib.acquisition.BatchExpectedImprovement
   saealib.acquisition.LowerConfidenceBound
   saealib.acquisition.MaxUncertainty
   saealib.acquisition.MeanPrediction
   saealib.acquisition.CORSDistance
   saealib.acquisition.CORSReference
   saealib.acquisition.ProbabilityOfFeasibility
   saealib.acquisition.ProductOfFeasibility
   saealib.acquisition.EHVI
   saealib.acquisition.ParEGO
   saealib.acquisition.SMSEGO
   saealib.acquisition.Composite
   saealib.acquisition.InverseDensity
   saealib.acquisition.MaximinDistance
   saealib.acquisition.Novelty
   saealib.acquisition.WinRate
```

```{eval-rst}
.. autofunction:: saealib.gp_ucb_beta_schedule
```

## CORSDistance

`sl.acquisition.CORSDistance`は、予測平均のスコアにCORSの距離制約を課します。`prepare(archive, rng=None)`は`self.progress.decision_count`からbetaを選び、評価済み点と合わせて保持する`CORSReference`を返します。そのため最初の判断では探索パターンの先頭要素が使われ、以降の判断はパターンを巡回します。`evaluate()`は`prediction.x`があればそれを使い、なければ`evaluate()`に渡された候補座標を使います。`score()`を直接呼ぶ場合は`prediction.x`が必要です。原法に忠実な標準構成では、判断1回につき1点だけを真の評価に送ります。たとえば`sl.strategy.PreSelection(..., n_select=1)`や`sl.evaluation_planner.TopK(1)`を使います。

`delta=None`のとき、距離スケールは現在の候補プールから、評価済みアーカイブへの最小距離の最大値として近似されます。固定のスケールを使いたい場合は、有限の正の`delta`を、変換後の変数の単位（既定では上下限の幅が1）で渡します。
