---
primary_layer: layer2
related_layers: [layer3]
page_type: reference
---

# Optimization Strategies

Built-in Strategies compose candidate generation, evaluation planning, Feedback, and Population updates.
A custom Strategy subclasses `OptimizationStrategy` and implements `propose()` and `apply_results()`, which return and consume the runtime's proposal types.

## Base

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.OptimizationStrategy
```

## Implementations

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.GenerationBasedStrategy
   saealib.IndividualBasedStrategy
   saealib.PreSelectionStrategy
   saealib.DirectStrategy
   saealib.SteadyStateStrategy
```

## Island execution

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.Islands
```
