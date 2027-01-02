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

   saealib.surrogate.Surrogate
   saealib.surrogate.RegressionSurrogate
   saealib.surrogate.ComparisonSurrogate
   saealib.SurrogatePrediction
   saealib.surrogate.PostFitComparison
   saealib.surrogate.PostFitSurrogate
   saealib.PredictedQuantity
```

## Surrogate Managers

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.surrogate.manager.SurrogateManager
   saealib.surrogate.manager.Global
   saealib.surrogate.manager.Local
   saealib.surrogate.manager.Single
   saealib.surrogate.manager.Composite
   saealib.surrogate.manager.Pairwise
   saealib.product_combine
   saealib.rank_weighted_combine
```

## RBF Surrogate

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.surrogate.RBF
```

## Kriging and Quadratic Surrogates

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.surrogate.Kriging
   saealib.surrogate.Quadratic
```

## RBF Kernels

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.surrogate.rbf_kernel.RBFKernel
   saealib.surrogate.rbf_kernel.Gaussian
   saealib.surrogate.rbf_kernel.ThinPlateSpline
   saealib.surrogate.rbf_kernel.Linear
   saealib.surrogate.rbf_kernel.Cubic
   saealib.surrogate.rbf_kernel.Multiquadric
   saealib.surrogate.rbf_kernel.Matern
```

## Scikit-learn / External Library Adapters

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.surrogate.SklearnSurrogate
   saealib.surrogate.SklearnGPR
   saealib.surrogate.SklearnRFR
   saealib.surrogate.SklearnSVM
   saealib.surrogate.SklearnNN
   saealib.surrogate.SklearnXGB
   saealib.surrogate.SklearnLGBM
   saealib.surrogate.SklearnClassificationSurrogate
   saealib.surrogate.SklearnRFCClassification
   saealib.surrogate.SklearnSVCClassification
   saealib.surrogate.Torch
```

## Per-Objective Surrogate

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.surrogate.PerObjective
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
   saealib.surrogate.rows.Nearest
   saealib.surrogate.fit_scope.Shared
   saealib.surrogate.fit_scope.PerCandidate
```

## Training Sets

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.TrainingData
   saealib.surrogate.training_set.TrainingSet
   saealib.surrogate.training_set.ArchiveObjective
   saealib.surrogate.training_set.ConstraintObjective
   saealib.surrogate.training_set.FeasibilityClassification
   saealib.surrogate.training_set.KNNObjective
   saealib.surrogate.training_set.KNNConstraintObjective
   saealib.surrogate.training_set.LevelBased
   saealib.surrogate.training_set.PairwiseComparison
   saealib.surrogate.training_set.ReferencePointComparison
   saealib.surrogate.training_set.TopKBipartition
   saealib.surrogate.training_set.F
   saealib.surrogate.training_set.G
```

## Surrogate Switching

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.surrogate.switcher.AccuracyBasedSurrogateSwitcher
   saealib.surrogate.switcher.GenCtrl
   saealib.surrogate.switcher.Manager
   saealib.surrogate.switcher.Strategy
```

## Accuracy Evaluation

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   saealib.surrogate.accuracy_evaluator.AccuracyEvaluator
   saealib.surrogate.accuracy_evaluator.HeldOut
   saealib.surrogate.accuracy_evaluator.KFold
   saealib.surrogate.accuracy_evaluator.LOO
   saealib.SurrogateAccuracy
   saealib.surrogate.metric.SurrogateAccuracyMetric
   saealib.surrogate.metric.RMSE
   saealib.surrogate.metric.R2Score
   saealib.surrogate.metric.SpearmanCorrelation
```
