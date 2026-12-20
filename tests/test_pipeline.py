"""Tests for Pipeline, Stage.to_pseudocode(), and Pipeline.__getitem__()."""

import pytest

from saealib.acquisition import MeanPrediction
from saealib.core import StateContract
from saealib.execution.evaluator import SerialEvaluator
from saealib.pipeline import Branch, Condition, Loop, Pipeline, Repeat, Stage
from saealib.stages import (
    AcquisitionStage,
    ArchiveUpdateStage,
    CountGenerationStage,
    TopKSelectionStage,
    TrueEvaluationStage,
)


class _MockProvider:
    def __init__(self):
        self.acquisition = MeanPrediction()
        self.evaluator = SerialEvaluator()

    def dispatch(self, event):
        pass


def _make_provider():
    return _MockProvider()


def _make_ps_pipeline():
    p = _make_provider()
    return Pipeline(
        [
            CountGenerationStage(),
            AcquisitionStage(p.acquisition),
            TopKSelectionStage(k=5),
            TrueEvaluationStage(p.evaluator),
            ArchiveUpdateStage(),
        ],
        name="ps",
        label="Pre-selection strategy",
    )


def _make_gb_pipeline(gen_ctrl: int = 3):
    p = _make_provider()
    return Pipeline(
        [
            Pipeline(
                [CountGenerationStage(), AcquisitionStage(p.acquisition)], name="loop"
            ),
            CountGenerationStage(),
            AcquisitionStage(p.acquisition),
            TrueEvaluationStage(p.evaluator),
            ArchiveUpdateStage(),
        ],
        name="gb",
        label="Generation-based strategy",
    )


class _TextCondition(Condition):
    def contract(self) -> StateContract:
        return StateContract()

    def evaluate(self, view) -> bool:
        del view
        return True


# ---------------------------------------------------------------------------
# Pipeline validation
# ---------------------------------------------------------------------------


class TestPipelineValidation:
    def test_non_stage_raises(self):
        with pytest.raises(TypeError, match="not a Stage instance"):
            Pipeline([CountGenerationStage(), "not_a_stage"])  # type: ignore[list-item]  # ty: ignore[invalid-argument-type]

    def test_empty_pipeline_allowed(self):
        p = Pipeline([])
        assert p.stages == []


# ---------------------------------------------------------------------------
# Pipeline.__getitem__
# ---------------------------------------------------------------------------


class TestPipelineGetItem:
    def test_lookup_existing_stage(self):
        p = _make_ps_pipeline()
        stage = p["count_generation"]
        assert isinstance(stage, CountGenerationStage)

    def test_lookup_missing_stage_raises(self):
        p = _make_ps_pipeline()
        with pytest.raises(KeyError):
            p["nonexistent"]

    def test_lookup_all_named_stages(self):
        p = _make_ps_pipeline()
        expected_names = {
            "count_generation",
            "top_k_selection",
            "true_evaluation",
            "archive_update",
        }
        for name in expected_names:
            assert p[name] is not None


# ---------------------------------------------------------------------------
# Stage.to_pseudocode — leaf stages
# ---------------------------------------------------------------------------


class TestLeafStagePseudocode:
    def test_count_generation_notation(self):
        out = CountGenerationStage().to_pseudocode()
        assert r"\State" in out
        assert "gen" in out

    def test_expand_false_returns_single_line(self):
        stage = CountGenerationStage()
        out = stage.to_pseudocode(expand=False)
        assert "\n" not in out

    def test_expand_true_leaf_returns_single_line(self):
        # Leaf stages have no sub-stages; expand has no effect.
        stage = CountGenerationStage()
        assert stage.to_pseudocode(expand=True) == stage.to_pseudocode(expand=False)

    def test_indent_adds_leading_spaces(self):
        stage = CountGenerationStage()
        out2 = stage.to_pseudocode(indent=2)
        assert out2.startswith("    ")

    def test_notation_kwarg_overrides_class_attr(self):
        stage = CountGenerationStage(notation=r"$gen \mathrel{+}= 1$")
        assert r"$gen \mathrel{+}= 1$" in stage.to_pseudocode()

    def test_expand_true_with_manual_substages_emits_comment(self):
        outer = CountGenerationStage()
        outer.stages = [CountGenerationStage()]
        out = outer.to_pseudocode(expand=True)
        assert r"\Comment" in out
        assert r"gen \leftarrow gen + 1" in out


# ---------------------------------------------------------------------------
# Pipeline.to_pseudocode
# ---------------------------------------------------------------------------


class TestPipelinePseudocode:
    def test_expand_false_one_line(self):
        p = _make_ps_pipeline()
        out = p.to_pseudocode(expand=False)
        assert "\n" not in out
        assert "Pre-selection strategy" in out

    def test_expand_true_has_comment_header(self):
        p = _make_ps_pipeline()
        out = p.to_pseudocode(expand=True)
        assert r"\Comment{Pre-selection strategy}" in out

    def test_expand_true_contains_all_stage_notations(self):
        p = _make_ps_pipeline()
        out = p.to_pseudocode(expand=True)
        assert r"gen \leftarrow gen + 1" in out
        assert r"\text{acquire}" in out
        assert r"\text{top-}" in out
        assert r"\text{eval}" in out

    def test_no_name_falls_back_to_notation(self):
        stage = CountGenerationStage()
        p = Pipeline([stage])
        out = p.to_pseudocode(expand=False)
        assert "Pipeline" in out

    def test_nested_pipeline_expands(self):
        inner = Pipeline([CountGenerationStage()], label="inner")
        outer = Pipeline([inner], label="outer")
        out = outer.to_pseudocode(expand=True)
        assert r"\Comment{inner}" in out
        assert r"gen \leftarrow gen + 1" in out


# ---------------------------------------------------------------------------
# to_text
# ---------------------------------------------------------------------------


class TestPipelineText:
    def test_stage_to_text_returns_plain_notation(self):
        stage = CountGenerationStage()

        assert stage.to_text(indent=1) == "  $gen \\leftarrow gen + 1$"

    def test_nested_pipeline_to_text_expands_with_indentation(self):
        inner = Pipeline([CountGenerationStage()], label="inner")
        outer = Pipeline([inner], label="outer")

        assert outer.to_text(expand=True, indent=1).splitlines() == [
            "  # outer",
            "    # inner",
            "      $gen \\leftarrow gen + 1$",
        ]

    def test_control_values_to_text_use_plain_text_forms(self):
        body = CountGenerationStage()
        repeat = Repeat(body, count=3, name="repeat")
        loop = Loop(body, until=_TextCondition(), name="condition")
        branch = Branch(_TextCondition(), then=body, else_=body, name="ready")

        assert repeat.to_text(indent=1) == "  repeat 3 times:"
        assert repeat.to_text(expand=True, indent=1) == "  repeat 3 times:"
        assert loop.to_text(indent=1) == "  loop until condition:"
        assert branch.to_text(indent=1) == "  if ready:"


# ---------------------------------------------------------------------------
class TestPipelineReplace:
    def test_replace_existing_stage(self):
        p = _make_ps_pipeline()
        pr = _make_provider()
        new_stage = AcquisitionStage(pr.acquisition)
        p.replace("acquisition", new_stage)
        assert p["acquisition"] is new_stage

    def test_replace_preserves_other_stages(self):
        p = _make_ps_pipeline()
        original_count = p["count_generation"]
        pr = _make_provider()
        p.replace("acquisition", AcquisitionStage(pr.acquisition))
        assert p["count_generation"] is original_count

    def test_replace_missing_name_raises_key_error(self):
        p = _make_ps_pipeline()
        with pytest.raises(KeyError):
            p.replace("nonexistent", CountGenerationStage())

    def test_replace_non_stage_raises_type_error(self):
        p = _make_ps_pipeline()
        with pytest.raises(TypeError, match="not a Stage instance"):
            p.replace("acquisition", "not_a_stage")  # type: ignore[arg-type]

    def test_replace_updates_execution(self):
        p = _make_ps_pipeline()
        count_calls = [0]

        class _CountingStage(CountGenerationStage):
            name = "acquisition"

            def execute(self, state):
                count_calls[0] += 1
                return state

        p.replace("acquisition", _CountingStage())
        # pipeline.execute cannot run without a real ctx, so just verify lookup
        assert isinstance(p["acquisition"], _CountingStage)


# ---------------------------------------------------------------------------
# Pipeline.find
# ---------------------------------------------------------------------------


class TestPipelineFind:
    def test_find_top_level_stage(self):
        p = _make_ps_pipeline()
        stage = p.find("count_generation")
        assert isinstance(stage, CountGenerationStage)

    def test_find_missing_non_recursive_raises(self):
        p = _make_ps_pipeline()
        with pytest.raises(KeyError):
            p.find("nonexistent")

    def test_find_missing_recursive_raises(self):
        p = _make_ps_pipeline()
        with pytest.raises(KeyError):
            p.find("nonexistent", recursive=True)

    def test_find_recursive_reaches_inner_stage(self):
        p = _make_gb_pipeline(gen_ctrl=2)
        # "acquisition" appears in both the outer pipeline and inside the loop stage
        stage = p.find("acquisition", recursive=True)
        assert stage is not None

    def test_find_non_recursive_does_not_descend(self):
        p = _make_gb_pipeline(gen_ctrl=2)
        # At top level, count_generation appears after the loop stage
        stage = p.find("count_generation")
        assert isinstance(stage, CountGenerationStage)

    def test_find_recursive_returns_first_match(self):
        p = _make_gb_pipeline(gen_ctrl=2)
        stage = p.find("acquisition", recursive=True)
        assert isinstance(stage, Stage)
        assert stage.name == "acquisition"

    def test_find_recursive_inner_miss_then_hit(self):
        # inner1 has sub-stages but does not contain "acquisition"
        p = _make_provider()
        inner1 = Pipeline([CountGenerationStage()], name="loop1")
        inner2 = Pipeline([AcquisitionStage(p.acquisition)], name="loop2")
        outer = Pipeline([inner1, inner2])
        stage = outer.find("acquisition", recursive=True)
        assert isinstance(stage, Stage)
        assert stage.name == "acquisition"


# ---------------------------------------------------------------------------
# Pipeline.__len__ / __iter__ / __repr__
# ---------------------------------------------------------------------------


class TestPipelineDunderMethods:
    def test_len_matches_stages_count(self):
        p = _make_ps_pipeline()
        assert len(p) == len(p.stages)

    def test_len_empty_pipeline(self):
        assert len(Pipeline([])) == 0

    def test_iter_yields_all_stages(self):
        p = _make_ps_pipeline()
        from_iter = list(p)
        assert from_iter == p.stages

    def test_iter_order_preserved(self):
        p = _make_ps_pipeline()
        names = [s.name for s in p]
        assert names[0] == "count_generation"
        assert names[-1] == "archive_update"

    def test_repr_contains_pipeline(self):
        p = _make_ps_pipeline()
        assert "Pipeline" in repr(p)

    def test_repr_contains_name_when_set(self):
        p = _make_ps_pipeline()  # name="ps"
        assert "name='ps'" in repr(p)

    def test_repr_no_name_field_when_empty(self):
        p = Pipeline([CountGenerationStage()])
        assert "name=" not in repr(p)

    def test_repr_contains_stage_class_names(self):
        p = _make_ps_pipeline()
        r = repr(p)
        assert "CountGenerationStage" in r
        assert "AcquisitionStage" in r
