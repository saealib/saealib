from __future__ import annotations

import pytest

from saealib.policies.evaluation import (
    EvaluateAll,
    FidelityEvaluation,
    FidelityPromotion,
    RatioEvaluation,
    RepeatedEvaluation,
    TopKEvaluation,
    _RequestPlanner,
)
from saealib.policies.feedback import ComparatorWorstFallback, MixedFeedback
from saealib.surrogate.training_set import (
    ArchiveObjectiveSet,
    KNNObjectiveSet,
    LevelBasedSet,
    PairwiseComparisonSet,
    ReferencePointComparisonSet,
    TopKBipartitionSet,
)


def test_concrete_planners_inherit_the_request_planner_contract() -> None:
    assert "contract" not in vars(EvaluateAll)
    assert "contract" not in vars(TopKEvaluation)
    assert "contract" not in vars(RatioEvaluation)
    assert "contract" not in vars(RepeatedEvaluation)
    assert "contract" not in vars(FidelityEvaluation)
    assert "contract" not in vars(FidelityPromotion)
    assert isinstance(EvaluateAll(), _RequestPlanner)


def test_comparator_worst_fallback_declares_no_write() -> None:
    builder = ComparatorWorstFallback(MixedFeedback())
    assert set(builder.contract().state.writes) == set()


@pytest.mark.parametrize(
    "set_class",
    [
        TopKBipartitionSet,
        LevelBasedSet,
        PairwiseComparisonSet,
        ReferencePointComparisonSet,
    ],
    ids=lambda value: value.__name__,
)
def test_comparator_using_training_sets_require_comparison_service(set_class) -> None:
    instance = (
        set_class(n_pairs=3) if set_class is PairwiseComparisonSet else set_class()
    )
    requirements = {
        requirement.name for requirement in instance.contract().required_services
    }
    assert "ComparisonService" in requirements


def test_sets_without_comparator_use_require_no_comparison_service() -> None:
    for set_class in (ArchiveObjectiveSet, KNNObjectiveSet):
        requirements = {
            requirement.name for requirement in set_class().contract().required_services
        }
        assert "ComparisonService" not in requirements
