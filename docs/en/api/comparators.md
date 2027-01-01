---
primary_layer: layer2
related_layers: [layer3]
---

# Comparators

## Base

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.comparator.Comparator
   saealib.comparator.constraint_rule.ConstraintRule
   saealib.comparator.constraint_rule.FeasibilityFirst
   saealib.comparator.constraint_rule.Penalty
   saealib.comparator.constraint_rule.StochasticRanking
```

## Implementations

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.comparator.SingleObjective
   saealib.comparator.WeightedSum
   saealib.comparator.Pareto
   saealib.comparator.Decomposition
   saealib.comparator.NSGA2
   saealib.comparator.NSGA3
   saealib.comparator.RNSGA2
   saealib.comparator.SPEA2
   saealib.comparator.Hypervolume
   saealib.comparator.EpsilonDominance
```

## Dominance

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.comparator.dominator.Dominator
   saealib.comparator.dominator.Pareto
   saealib.comparator.dominator.Epsilon
```

## Non-Dominated Sorting

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.NonDominatedSorter
```

```{eval-rst}
.. autofunction:: saealib.non_dominated_sort
```

```{eval-rst}
.. autofunction:: saealib.dda_non_dominated_sort
```

```{eval-rst}
.. autofunction:: saealib.crowding_distance
```

```{eval-rst}
.. autofunction:: saealib.crowding_distance_all_fronts
```

```{eval-rst}
.. autofunction:: saealib.spea2_fitness
```

```{eval-rst}
.. autofunction:: saealib.comparator.default_comparator
```
