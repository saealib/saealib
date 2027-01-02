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

## 差分進化（DE）

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.DE
   saealib.algorithm.GDE3
   saealib.algorithm.EnsembleDE
   saealib.algorithm.de.Base
   saealib.algorithm.de.RandomBase
   saealib.algorithm.de.BestBase
   saealib.algorithm.de.CurrentToBestBase
   saealib.algorithm.de.CurrentToPBestBase
   saealib.algorithm.de.CurrentToRandomBase
   saealib.algorithm.de.RandomToBestBase
   saealib.algorithm.de.Replacement
   saealib.algorithm.de.OneToOneReplacement
   saealib.algorithm.de.DominanceReplacement
   saealib.algorithm.de.MutantRepair
   saealib.algorithm.de.MidpointToParentMutantRepair
   saealib.algorithm.de.Control
   saealib.algorithm.de.JDEControl
   saealib.algorithm.de.JADEControl
   saealib.algorithm.de.SHADEControl
   saealib.algorithm.de.CoDEControl
   saealib.algorithm.de.SaDEControl
   saealib.algorithm.de.Allocation
   saealib.algorithm.de.CoDEAllocation
   saealib.algorithm.de.SaDEAllocation
   saealib.algorithm.de.Variant
```

## Genome-native遺伝的アルゴリズム

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.GenomeGA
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
