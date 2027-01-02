---
primary_layer: layer2
related_layers: [layer3]
---

# 演算子

## Crossover

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.crossover.Crossover
   saealib.crossover.BLXAlpha
   saealib.crossover.SBX
   saealib.crossover.Uniform
   saealib.crossover.OnePoint
   saealib.crossover.TwoPoint
   saealib.crossover.IntegerSBX
   saealib.crossover.Categorical
   saealib.crossover.Deap
   saealib.crossover.Order
   saealib.crossover.Post
```

## Mutation

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.mutation.Mutation
   saealib.mutation.Uniform
   saealib.mutation.Polynomial
   saealib.mutation.Gaussian
   saealib.mutation.IntegerUniform
   saealib.mutation.Categorical
   saealib.mutation.Deap
   saealib.mutation.Post
   saealib.mutation.Sequence
   saealib.mutation.Swap
```

## 選択

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.parent_selection.ParentSelection
   saealib.parent_selection.Tournament
   saealib.parent_selection.Sequential
   saealib.parent_selection.LinearRank
   saealib.parent_selection.Roulette
   saealib.parent_selection.Random
   saealib.survivor_selection.SurvivorSelection
   saealib.survivor_selection.Truncation
   saealib.survivor_selection.RVEA
```

## 修復

```{eval-rst}
.. autofunction:: saealib.repair_clipping
```

## 重複排除

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.DuplicateElimination
```

## pymoo / 外部ライブラリアダプター

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.crossover.Pymoo
   saealib.mutation.Pymoo
```

