"""Surrogate models and their prediction results."""

import saealib.surrogate.accuracy_evaluator as accuracy_evaluator
import saealib.surrogate.fit_scope as fit_scope
import saealib.surrogate.manager as manager
import saealib.surrogate.metric as metric
import saealib.surrogate.rbf_kernel as rbf_kernel
import saealib.surrogate.rows as rows
import saealib.surrogate.switcher as switcher
import saealib.surrogate.training_set as training_set
from saealib.surrogate._kriging import Kriging
from saealib.surrogate._per_objective import PerObjective
from saealib.surrogate._prediction import PredictedQuantity, SurrogatePrediction
from saealib.surrogate._quadratic import Quadratic
from saealib.surrogate._rbf import RBF
from saealib.surrogate._sklearn_surrogate import (
    SklearnClassificationSurrogate,
    SklearnGPR,
    SklearnLGBM,
    SklearnNN,
    SklearnRFCClassification,
    SklearnRFR,
    SklearnSurrogate,
    SklearnSVCClassification,
    SklearnSVM,
    SklearnXGB,
)
from saealib.surrogate._torch_surrogate import Torch
from saealib.surrogate.base import (
    ComparisonSurrogate,
    PostFitComparison,
    PostFitSurrogate,
    RegressionSurrogate,
    Surrogate,
)

__all__ = [
    "RBF",
    "ComparisonSurrogate",
    "Kriging",
    "PerObjective",
    "PostFitComparison",
    "PostFitSurrogate",
    "PredictedQuantity",
    "Quadratic",
    "RegressionSurrogate",
    "SklearnClassificationSurrogate",
    "SklearnGPR",
    "SklearnLGBM",
    "SklearnNN",
    "SklearnRFCClassification",
    "SklearnRFR",
    "SklearnSVCClassification",
    "SklearnSVM",
    "SklearnSurrogate",
    "SklearnXGB",
    "Surrogate",
    "SurrogatePrediction",
    "Torch",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
