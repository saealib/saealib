"""
Acquisition functions package.

Provides acquisition (infill criterion) functions for surrogate-assisted
optimization. These functions convert surrogate predictions into scalar
scores used to rank candidates for true evaluation.
"""

from saealib.acquisition._archive_based import (
    InverseDensity,
    MaximinDistance,
    Novelty,
)
from saealib.acquisition._batch import BatchExpectedImprovement
from saealib.acquisition._ehvi import EHVI
from saealib.acquisition._ei import ExpectedImprovement
from saealib.acquisition._lcb import LowerConfidenceBound, gp_ucb_beta_schedule
from saealib.acquisition._mean import CORSDistance, CORSReference, MeanPrediction
from saealib.acquisition._parego import ParEGO
from saealib.acquisition._pof import ProbabilityOfFeasibility, ProductOfFeasibility
from saealib.acquisition._smsego import SMSEGO
from saealib.acquisition._uncertainty import MaxUncertainty
from saealib.acquisition._winrate import WinRate
from saealib.acquisition.base import (
    AcquisitionFunction,
    AcquisitionResult,
    Composite,
    PointwiseAcquisition,
)

__all__ = [
    "EHVI",
    "SMSEGO",
    "AcquisitionFunction",
    "AcquisitionResult",
    "BatchExpectedImprovement",
    "CORSDistance",
    "CORSReference",
    "Composite",
    "ExpectedImprovement",
    "InverseDensity",
    "LowerConfidenceBound",
    "MaxUncertainty",
    "MaximinDistance",
    "MeanPrediction",
    "Novelty",
    "ParEGO",
    "PointwiseAcquisition",
    "ProbabilityOfFeasibility",
    "ProductOfFeasibility",
    "WinRate",
    "gp_ucb_beta_schedule",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
