---
primary_layer: layer2
related_layers: [layer3]
---

# Surrogate Models

## Base

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.Surrogate
   saealib.RegressionSurrogate
   saealib.ComparisonSurrogate
   saealib.SurrogatePrediction
```

## Surrogate Managers

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.SurrogateManager
   saealib.GlobalSurrogateManager
   saealib.LocalSurrogateManager
   saealib.surrogate.manager.SingleSurrogateManager
   saealib.CompositeSurrogateManager
   saealib.PairwiseSurrogateManager
   saealib.product_combine
   saealib.rank_weighted_combine
```

## RBF Surrogate

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.RBFSurrogate
```

## RBF Kernels

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.RBFKernel
   saealib.GaussianKernel
   saealib.ThinPlateSplineKernel
   saealib.LinearKernel
   saealib.CubicKernel
   saealib.MultiquadricKernel
   saealib.MaternKernel
```

## Scikit-learn / External Library Adapters

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.SklearnSurrogate
   saealib.SklearnGPRSurrogate
   saealib.SklearnRFRSurrogate
   saealib.SklearnSVMSurrogate
   saealib.SklearnNNSurrogate
   saealib.SklearnXGBSurrogate
   saealib.SklearnLGBMSurrogate
   saealib.SklearnClassificationSurrogate
   saealib.SklearnRFCClassificationSurrogate
   saealib.SklearnSVCClassificationSurrogate
   saealib.TorchSurrogate
```

## Per-Objective Surrogate

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.PerObjectiveSurrogate
```

## Prediction Targets, Rows, and Fit Scopes

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.surrogate.training_set.Data
   saealib.surrogate.training_set.PredictionTarget
   saealib.surrogate.rows.RowSelector
   saealib.surrogate.fit_scope.FitScope
   saealib.surrogate.rows.AllRows
   saealib.surrogate.rows.PopulationRows
   saealib.surrogate.rows.NearestRows
   saealib.surrogate.fit_scope.Shared
   saealib.surrogate.fit_scope.PerCandidate
```

## Training Sets

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.TrainingData
   saealib.TrainingSet
   saealib.ArchiveObjectiveSet
   saealib.ConstraintObjectiveSet
   saealib.FeasibilityClassificationSet
   saealib.KNNObjectiveSet
   saealib.KNNConstraintObjectiveSet
   saealib.LevelBasedSet
   saealib.PairwiseComparisonSet
   saealib.ReferencePointComparisonSet
   saealib.TopKBipartitionSet
```

## Surrogate Switching

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.AccuracyBasedSurrogateSwitcher
   saealib.GenCtrlSwitcher
   saealib.ManagerSwitcher
   saealib.StrategySwitcher
```

## Accuracy Evaluation

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.AccuracyEvaluator
   saealib.HeldOutAccuracyEvaluator
   saealib.KFoldAccuracyEvaluator
   saealib.LOOAccuracyEvaluator
   saealib.SurrogateAccuracy
   saealib.SurrogateAccuracyMetric
   saealib.RMSE
   saealib.R2Score
   saealib.SpearmanCorrelation
```
