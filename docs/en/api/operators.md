---
primary_layer: layer2
related_layers: [layer3]
---

# Operators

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
   saealib.crossover.Binomial
   saealib.crossover.Exponential
   saealib.crossover.NoCrossover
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

## Selection

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.parent_selection.ParentSelection
   saealib.parent_selection.Tournament
   saealib.parent_selection.Sequential
   saealib.parent_selection.LinearRank
   saealib.survivor_selection.SurvivorSelection
   saealib.survivor_selection.Truncation
```

## Repair

```{eval-rst}
.. autofunction:: saealib.repair_clipping
```

## Duplicate Elimination

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.DuplicateElimination
```

## pymoo / External Library Adapters

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.crossover.Pymoo
   saealib.mutation.Pymoo
```
