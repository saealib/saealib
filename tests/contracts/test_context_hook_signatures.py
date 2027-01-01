"""Role signatures and required comparator inputs."""

import inspect
from typing import cast

import pytest

import saealib
from saealib.evaluation_planner import (
    EvaluateAll,
    EvaluationPlanner,
    FidelityEvaluation,
    FidelityPromotion,
    RatioEvaluation,
    RepeatedEvaluation,
    TopKEvaluation,
)
from saealib.exceptions import ValidationError
from saealib.parent_selection import (
    LinearRankSelection,
    ParentSelection,
    SequentialSelection,
    TournamentSelection,
)
from saealib.population import Archive, Population
from saealib.surrogate.manager import (
    CompositeSurrogateManager,
    GlobalSurrogateManager,
    LocalSurrogateManager,
    PairwiseSurrogateManager,
    SurrogateManager,
)
from saealib.surrogate.training_set import (
    ArchiveObjectiveSet,
    ConstraintObjectiveSet,
    FeasibilityClassificationSet,
    KNNConstraintObjectiveSet,
    KNNObjectiveSet,
    LevelBasedSet,
    PairwiseComparisonSet,
    ReferencePointComparisonSet,
    TopKBipartitionSet,
    TrainingSet,
)
from saealib.survivor_selection import (
    SurvivorSelection,
    TruncationSelection,
)

# (hook owner class, hook method name) pairs for every built-in override.
HOOK_OWNERS: list[tuple[type, str]] = [
    (EvaluationPlanner, "plan"),
    (EvaluateAll, "plan"),
    (TopKEvaluation, "plan"),
    (RatioEvaluation, "plan"),
    (RepeatedEvaluation, "plan"),
    (FidelityEvaluation, "plan"),
    (FidelityPromotion, "plan"),
    (TrainingSet, "build"),
    (ArchiveObjectiveSet, "build"),
    (KNNObjectiveSet, "build"),
    (ConstraintObjectiveSet, "build"),
    (KNNConstraintObjectiveSet, "build"),
    (FeasibilityClassificationSet, "build"),
    (TopKBipartitionSet, "build"),
    (LevelBasedSet, "build"),
    (PairwiseComparisonSet, "build"),
    (ReferencePointComparisonSet, "build"),
    (SurrogateManager, "fit"),
    (GlobalSurrogateManager, "fit"),
    (LocalSurrogateManager, "fit"),
    (CompositeSurrogateManager, "fit"),
    (PairwiseSurrogateManager, "fit"),
    (SurrogateManager, "predict"),
    (GlobalSurrogateManager, "predict"),
    (LocalSurrogateManager, "predict"),
    (CompositeSurrogateManager, "predict"),
    (PairwiseSurrogateManager, "predict"),
]


@pytest.mark.parametrize(("owner", "hook"), HOOK_OWNERS, ids=lambda value: value)
def test_role_methods_omit_context(owner, hook):
    assert "ctx" not in inspect.signature(getattr(owner, hook)).parameters


def test_selection_context_protocol_is_not_public():
    assert not hasattr(saealib, "_SelectionContext")
    for owner, hook in HOOK_OWNERS:
        signature = inspect.signature(getattr(owner, hook))
        for parameter in signature.parameters.values():
            assert "_SelectionContext" not in str(parameter.annotation)
    assert "_SelectionContext" not in dir(saealib)


def _call_dynamic(fn, *args, **kwargs):
    """Call a hook so wrong-argument shapes stay outside static checking."""
    return fn(*args, **kwargs)


def test_target_hooks_reject_context():
    pop = cast(Population, object())
    arc = cast(Archive, object())
    with pytest.raises(TypeError):
        _call_dynamic(EvaluateAll().plan, pop, None, pop)
    with pytest.raises(TypeError):
        _call_dynamic(ArchiveObjectiveSet().build, arc, None, ctx=arc)


def test_selections_take_a_required_keyword_only_comparator():
    pop = cast(Population, object())
    truncation = TruncationSelection()
    with pytest.raises(TypeError):
        _call_dynamic(TournamentSelection(2).select, pop, 1, 1)
    with pytest.raises(TypeError):
        _call_dynamic(SequentialSelection().select, pop, 1, 1)
    with pytest.raises(TypeError):
        _call_dynamic(LinearRankSelection().select, pop, 1, 1)
    with pytest.raises(TypeError):
        _call_dynamic(truncation.select, pop, 1)
    with pytest.raises(TypeError):
        _call_dynamic(truncation.select, pop, pop, 1)
    for owner in (
        ParentSelection,
        TournamentSelection,
        SequentialSelection,
        LinearRankSelection,
        SurvivorSelection,
        TruncationSelection,
    ):
        signature = inspect.signature(owner.select)
        comparator = signature.parameters["comparator"]
        assert comparator.kind is inspect.Parameter.KEYWORD_ONLY
        assert comparator.default is inspect.Parameter.empty
        assert "ctx" not in signature.parameters


def test_training_sets_keep_their_required_comparator_rejections():
    archive = object()
    with pytest.raises(
        ValidationError, match="TopKBipartitionSet requires a comparator"
    ):
        _call_dynamic(TopKBipartitionSet().build, archive, None)
    with pytest.raises(ValidationError, match="LevelBasedSet requires a comparator"):
        _call_dynamic(LevelBasedSet().build, archive, None)
    with pytest.raises(
        ValidationError, match="PairwiseComparisonSet requires a comparator"
    ):
        _call_dynamic(PairwiseComparisonSet().build, archive, None)
    with pytest.raises(
        ValidationError, match="ReferencePointComparisonSet requires a comparator"
    ):
        _call_dynamic(ReferencePointComparisonSet().build, archive, None)


def test_optimization_state_stays_exported():
    assert "OptimizationState" in saealib._LAZY_EXPORTS
