---
primary_layer: layer2
related_layers: [layer3]
page_type: reference
---

# Optimization Strategies

Built-in Strategies compose candidate generation, evaluation planning, Feedback, and Population updates.
A custom Strategy subclasses `sl.strategy.OptimizationStrategy` and implements `propose()` and `apply_results()`, which return and consume the runtime's proposal types.

## Base

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.strategy.OptimizationStrategy
```

## Implementations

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

## Island execution

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.Islands
```

## Proposal types

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.strategy.Progress
   saealib.strategy.Proposal
   saealib.strategy.ProposalResults
```
