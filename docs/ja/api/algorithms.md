---
primary_layer: layer2
related_layers: [layer3]
---

# アルゴリズム

## 基底

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.Algorithm
```

## 遺伝的アルゴリズム（GA）

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.GA
```

## Genome-native遺伝的アルゴリズム

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.GenomeGA
```

## 進化戦略（ES、CMA-ES）

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.ES
   saealib.algorithm.CMAES
   saealib.algorithm.es.Recombination
   saealib.algorithm.es.IntermediateRecombination
   saealib.algorithm.es.WeightedRecombination
   saealib.algorithm.es.DominantRecombination
   saealib.algorithm.es.StepSize
   saealib.algorithm.es.SelfAdaptationStepSize
   saealib.algorithm.es.OneFifthStepSize
   saealib.algorithm.es.CSAStepSize
   saealib.algorithm.es.Covariance
   saealib.algorithm.es.DiagonalCovariance
   saealib.algorithm.es.FullCovariance
```

## 粒子群最適化（PSO）

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.PSO
```

## pymoo / 外部ライブラリアダプター

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.Pymoo
   saealib.algorithm.DeapGenerateUpdate
```
