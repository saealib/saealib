---
primary_layer: layer2
related_layers: [layer3]
---

# Algorithms

## Base

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.Algorithm
```

## Genetic Algorithm (GA)

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.GA
```

## Differential Evolution (DE)

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.DE
   saealib.algorithm.GDE3
   saealib.algorithm.de.Base
   saealib.algorithm.de.RandomBase
   saealib.algorithm.de.BestBase
   saealib.algorithm.de.CurrentToBestBase
   saealib.algorithm.de.CurrentToPBestBase
   saealib.algorithm.de.Replacement
   saealib.algorithm.de.OneToOneReplacement
   saealib.algorithm.de.DominanceReplacement
   saealib.algorithm.de.MutantRepair
   saealib.algorithm.de.MidpointToParentMutantRepair
   saealib.algorithm.de.Control
```

## Genome-native Genetic Algorithm

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.GenomeGA
```

## Particle Swarm Optimization (PSO)

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.PSO
```

## pymoo / External Library Adapters

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.algorithm.Pymoo
   saealib.algorithm.DeapGenerateUpdate
```
