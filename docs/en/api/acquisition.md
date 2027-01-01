---
primary_layer: layer2
related_layers: [layer3]
---

# Acquisition Functions

## Base

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.acquisition.AcquisitionFunction
   saealib.AcquisitionResult
   saealib.acquisition.PointwiseAcquisition
```

## Implementations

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

`sl.acquisition.CORSDistance` applies the CORS distance constraint to predicted-mean scores.
`prepare(archive, rng=None)` selects the beta value from
`self.progress.decision_count` and returns a `CORSReference` carrying it alongside
the evaluated points, so the first decision uses the first search-pattern entry
and later decisions repeat the pattern cyclically. `evaluate()` uses
`prediction.x` when present and otherwise the candidate coordinates passed to
`evaluate()`; a direct `score()` call requires `prediction.x`. The canonical
source-faithful configuration sends one candidate to true evaluation per
decision, for example with `sl.strategy.PreSelection(..., n_select=1)` or
`sl.evaluation_planner.TopK(1)`.

With `delta=None`, the distance scale is approximated from the current
candidate pool as the maximum minimum distance to the evaluated archive. A
finite positive `delta` can be supplied for a fixed scale, in the units of the
transformed variables (by default 1 is the width of the bounds).
