"""Role signatures and required comparator inputs."""

import inspect
from typing import cast

import pytest

import saealib
from saealib.evaluation_planner import (
    EvaluateAll,
    EvaluationPlanner,
    Fidelity,
    FidelityPromotion,
    Ratio,
    Repeated,
    TopK,
)
from saealib.exceptions import ValidationError
from saealib.parent_selection import (
    LinearRank,
    ParentSelection,
    Sequential,
    Tournament,
)
from saealib.population import Archive, Population
from saealib.surrogate.manager import (
    Composite,
    Global,
    Local,
    Pairwise,
    SurrogateManager,
)
from saealib.surrogate.training_set import (
    ArchiveObjective,
    ConstraintObjective,
    FeasibilityClassification,
    KNNConstraintObjective,
    KNNObjective,
    LevelBased,
    PairwiseComparison,
    ReferencePointComparison,
    TopKBipartition,
    TrainingSet,
)
from saealib.survivor_selection import (
    SurvivorSelection,
    Truncation,
)

# (hook owner class, hook method name) pairs for every built-in override.
HOOK_OWNERS: list[tuple[type, str]] = [
    (EvaluationPlanner, "plan"),
    (EvaluateAll, "plan"),
    (TopK, "plan"),
    (Ratio, "plan"),
    (Repeated, "plan"),
    (Fidelity, "plan"),
    (FidelityPromotion, "plan"),
    (TrainingSet, "build"),
    (ArchiveObjective, "build"),
    (KNNObjective, "build"),
    (ConstraintObjective, "build"),
    (KNNConstraintObjective, "build"),
    (FeasibilityClassification, "build"),
    (TopKBipartition, "build"),
    (LevelBased, "build"),
    (PairwiseComparison, "build"),
    (ReferencePointComparison, "build"),
    (SurrogateManager, "fit"),
    (Global, "fit"),
    (Local, "fit"),
    (Composite, "fit"),
    (Pairwise, "fit"),
    (SurrogateManager, "predict"),
    (Global, "predict"),
    (Local, "predict"),
    (Composite, "predict"),
    (Pairwise, "predict"),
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
        _call_dynamic(ArchiveObjective().build, arc, None, ctx=arc)


def test_selections_take_a_required_keyword_only_comparator():
    pop = cast(Population, object())
    truncation = Truncation()
    with pytest.raises(TypeError):
        _call_dynamic(Tournament(2).select, pop, 1, 1)
    with pytest.raises(TypeError):
        _call_dynamic(Sequential().select, pop, 1, 1)
    with pytest.raises(TypeError):
        _call_dynamic(LinearRank().select, pop, 1, 1)
    with pytest.raises(TypeError):
        _call_dynamic(truncation.select, pop, 1)
    with pytest.raises(TypeError):
        _call_dynamic(truncation.select, pop, pop, 1)
    for owner in (
        ParentSelection,
        Tournament,
        Sequential,
        LinearRank,
        SurvivorSelection,
        Truncation,
    ):
        signature = inspect.signature(owner.select)
        comparator = signature.parameters["comparator"]
        assert comparator.kind is inspect.Parameter.KEYWORD_ONLY
        assert comparator.default is inspect.Parameter.empty
        assert "ctx" not in signature.parameters


def test_training_sets_keep_their_required_comparator_rejections():
    archive = object()
    with pytest.raises(ValidationError, match="TopKBipartition requires a comparator"):
        _call_dynamic(TopKBipartition().build, archive, None)
    with pytest.raises(ValidationError, match="LevelBased requires a comparator"):
        _call_dynamic(LevelBased().build, archive, None)
    with pytest.raises(
        ValidationError, match="PairwiseComparison requires a comparator"
    ):
        _call_dynamic(PairwiseComparison().build, archive, None)
    with pytest.raises(
        ValidationError, match="ReferencePointComparison requires a comparator"
    ):
        _call_dynamic(ReferencePointComparison().build, archive, None)


def test_optimization_state_is_public_from_core():
    assert "OptimizationState" in saealib.core.__all__
    assert "OptimizationState" not in saealib._LAZY_EXPORTS
    assert "OptimizationState" not in saealib.__all__
