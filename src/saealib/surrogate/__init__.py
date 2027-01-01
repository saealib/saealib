"""Surrogate models and their prediction results."""

import saealib.surrogate.accuracy_evaluator as accuracy_evaluator
import saealib.surrogate.fit_scope as fit_scope
import saealib.surrogate.manager as manager
import saealib.surrogate.metric as metric
import saealib.surrogate.rbf_kernel as rbf_kernel
import saealib.surrogate.rows as rows
import saealib.surrogate.switcher as switcher
import saealib.surrogate.training_set as training_set
from saealib.surrogate.base import (
    ComparisonSurrogate,
    PostFitComparisonSurrogate,
    PostFitSurrogate,
    RegressionSurrogate,
    Surrogate,
)
from saealib.surrogate.per_objective import PerObjectiveSurrogate
from saealib.surrogate.prediction import PredictionChannel, SurrogatePrediction
from saealib.surrogate.rbf import RBFSurrogate
from saealib.surrogate.sklearn_surrogate import (
    SklearnClassificationSurrogate,
    SklearnGPRSurrogate,
    SklearnLGBMSurrogate,
    SklearnNNSurrogate,
    SklearnRFCClassificationSurrogate,
    SklearnRFRSurrogate,
    SklearnSurrogate,
    SklearnSVCClassificationSurrogate,
    SklearnSVMSurrogate,
    SklearnXGBSurrogate,
)
from saealib.surrogate.torch_surrogate import TorchSurrogate

__all__ = [
    "ComparisonSurrogate",
    "PerObjectiveSurrogate",
    "PostFitComparisonSurrogate",
    "PostFitSurrogate",
    "PredictionChannel",
    "RBFSurrogate",
    "RegressionSurrogate",
    "SklearnClassificationSurrogate",
    "SklearnGPRSurrogate",
    "SklearnLGBMSurrogate",
    "SklearnNNSurrogate",
    "SklearnRFCClassificationSurrogate",
    "SklearnRFRSurrogate",
    "SklearnSVCClassificationSurrogate",
    "SklearnSVMSurrogate",
    "SklearnSurrogate",
    "SklearnXGBSurrogate",
    "Surrogate",
    "SurrogatePrediction",
    "TorchSurrogate",
]
