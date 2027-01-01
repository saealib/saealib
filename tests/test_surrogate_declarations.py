"""Declarations for fitting models and acquisition prediction requests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from saealib.acquisition import PointwiseAcquisition
from saealib.exceptions import ConfigurationError
from saealib.surrogate import (
    ComparisonSurrogate,
    PerObjectiveSurrogate,
    PostFitSurrogate,
    RBFSurrogate,
    RegressionSurrogate,
    SklearnClassificationSurrogate,
    SklearnGPRSurrogate,
    SurrogatePrediction,
    TorchSurrogate,
)
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import Data


def _target(name: str = "f[0]", levels: Any = None) -> SimpleNamespace:
    return SimpleNamespace(name=name, levels=levels)


def _data(targets: tuple[Any, ...]) -> Data:
    return Data(n_features=2, targets=targets)


class PlainModel(RegressionSurrogate):
    def fit(self, train_x: Any, train_y: Any) -> None:
        del train_x, train_y

    def predict(self, test_x: Any) -> SurrogatePrediction:
        rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
        return SurrogatePrediction.objective(value=np.zeros((rows, 1)))


def test_default_check_fit_is_unknown_and_accepts_data() -> None:
    data = _data((_target(),))
    assert PlainModel().check_fit(data) is None
    assert data.targets[0].name == "f[0]"
    assert data.targets[0].levels is None


def test_rbf_check_fit_accepts_real_targets_and_reports_labels() -> None:
    model = RBFSurrogate(GaussianKernel())
    assert model.check_fit(_data((_target("f[0]"), _target("g[0]")))) is True
    reason = model.check_fit(_data((_target("f[0]", (0, 1)),)))
    assert isinstance(reason, str) and reason


def test_sklearn_regression_check_fit_accepts_real_targets_and_reports_labels() -> None:
    pytest.importorskip("sklearn")
    model = SklearnGPRSurrogate()
    assert model.check_fit(_data((_target("f[0]"),))) is True
    reason = model.check_fit(_data((_target("f[0]", (0, 1)),)))
    assert isinstance(reason, str) and reason


def test_classification_check_fit_accepts_one_label_column() -> None:
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    model = SklearnClassificationSurrogate(LogisticRegression())
    assert model.check_fit(_data((_target("label", (0, 1)),))) is True
    for targets in (
        (_target("label", (0, 1)), _target("other", (0, 1))),
        (_target("f[0]"),),
        (),
    ):
        reason = model.check_fit(_data(targets))
        assert isinstance(reason, str) and reason


def test_per_objective_check_fit_counts_the_children() -> None:
    model = PerObjectiveSurrogate(
        [RBFSurrogate(GaussianKernel()), RBFSurrogate(GaussianKernel())]
    )
    assert model.check_fit(_data((_target("f[0]"), _target("f[1]")))) is True
    reason = model.check_fit(_data((_target("f[0]"),)))
    assert isinstance(reason, str) and "1" in reason
    reason = model.check_fit(_data((_target(), _target(), _target())))
    assert isinstance(reason, str) and "2" in reason


def test_torch_check_fit_is_unknown_and_post_fit_forwards_inner() -> None:
    pytest.importorskip("torch")
    import torch

    torch_model = TorchSurrogate(torch.nn.Linear(2, 1))
    assert torch_model.check_fit(_data((_target(),))) is None
    assert torch_model.check_fit(_data((_target("label", (0, 1)),))) is None
    assert isinstance(torch_model.check_fit(_data((_target(), _target()))), str)
    two = TorchSurrogate(
        torch.nn.Sequential(
            torch.nn.Linear(2, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2)
        )
    )
    assert two.check_fit(_data((_target(), _target()))) is None
    assert isinstance(two.check_fit(_data((_target(),))), str)
    inner = RBFSurrogate(GaussianKernel())
    wrapped = PostFitSurrogate(inner)
    data = _data((_target(),))
    assert wrapped.check_fit(data) is True
    assert wrapped.check_fit(data) == inner.check_fit(data)


def test_fit_override_drops_bundled_check_fit_answers() -> None:
    class Keeps(RBFSurrogate):
        pass

    class Overrides(RBFSurrogate):
        def fit(self, train_x: Any, train_y: Any) -> None:
            return super().fit(train_x, train_y)

    class Grandchild(Keeps):
        def fit(self, train_x: Any, train_y: Any) -> None:
            return super().fit(train_x, train_y)

    class AnswersAgain(Overrides):
        def check_fit(self, data: Any) -> bool | str | None:
            return super().check_fit(data)

    data = _data((_target(),))
    assert Keeps(GaussianKernel()).check_fit(data) is True
    assert Overrides(GaussianKernel()).check_fit(data) is None
    assert Grandchild(GaussianKernel()).check_fit(data) is None
    assert AnswersAgain(GaussianKernel()).check_fit(data) is True

    class OverridesPerObjective(PerObjectiveSurrogate):
        def fit(self, train_x: Any, train_y: Any) -> None:
            return super().fit(train_x, train_y)

    two = _data((_target(), _target()))
    assert (
        OverridesPerObjective(
            [RBFSurrogate(GaussianKernel()), RBFSurrogate(GaussianKernel())]
        ).check_fit(two)
        is None
    )


def test_torch_check_fit_reads_only_linear_or_sequential_ending_in_linear() -> None:
    pytest.importorskip("torch")
    import torch.nn as nn

    class RegisteredFirst(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(2, 1)
            self.body = nn.Linear(2, 8)

        def forward(self, values: Any) -> Any:
            return self.head(values)

    class ColumnMean(nn.Module):
        def forward(self, values: Any) -> Any:
            return values.mean(dim=1, keepdim=True)

    class DerivedLinear(nn.Linear):
        pass

    class DerivedSequential(nn.Sequential):
        pass

    two = _data((_target(), _target()))
    one = _data((_target(),))
    assert isinstance(TorchSurrogate(nn.Linear(2, 1)).check_fit(two), str)
    assert (
        TorchSurrogate(nn.Sequential(nn.Linear(2, 4), nn.Linear(4, 2))).check_fit(two)
        is None
    )
    assert isinstance(
        TorchSurrogate(nn.Sequential(nn.Linear(2, 4), nn.Linear(4, 2))).check_fit(one),
        str,
    )
    assert TorchSurrogate(RegisteredFirst()).check_fit(two) is None
    assert TorchSurrogate(RegisteredFirst()).check_fit(one) is None
    assert (
        TorchSurrogate(nn.Sequential(nn.Linear(2, 8), ColumnMean())).check_fit(two)
        is None
    )
    assert TorchSurrogate(DerivedLinear(2, 1)).check_fit(two) is None
    assert TorchSurrogate(DerivedSequential(nn.Linear(2, 1))).check_fit(two) is None


def test_torch_check_fit_drops_width_when_predict_is_overridden() -> None:
    pytest.importorskip("torch")
    import torch.nn as nn

    class OverridesPredict(TorchSurrogate):
        def predict(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(
                value=np.zeros((rows, 1)), std=np.ones((rows, 1))
            )

    model = nn.Sequential(nn.Linear(2, 8), nn.Linear(8, 2))
    one = _data((_target(),))
    two = _data((_target(), _target()))
    assert isinstance(TorchSurrogate(model).check_fit(one), str)
    assert TorchSurrogate(model).check_fit(two) is None
    overridden = OverridesPredict(model)
    assert overridden.check_fit(one) is None
    assert overridden.check_fit(two) is None


def test_sklearn_fit_override_drops_check_fit_answers() -> None:
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    class RegressionOverride(SklearnGPRSurrogate):
        def fit(self, train_x: Any, train_y: Any) -> None:
            return super().fit(train_x, train_y)

    class ClassificationOverride(SklearnClassificationSurrogate):
        def fit(self, train_x: Any, train_y: Any) -> None:
            return super().fit(train_x, train_y)

    assert SklearnGPRSurrogate().check_fit(_data((_target(),))) is True
    assert RegressionOverride().check_fit(_data((_target(),))) is None
    label = _data((_target("label", (0, 1)),))
    assert SklearnClassificationSurrogate(LogisticRegression()).check_fit(label) is True
    assert ClassificationOverride(LogisticRegression()).check_fit(label) is None


def _methods() -> dict[str, Any]:
    return {
        "compute_reference": lambda self, archive, rng=None: None,
        "score": lambda self, prediction, reference=None, rng=None: prediction.value[
            :, 0
        ],
    }


def test_accepts_and_channels_declare_the_prediction_contract() -> None:
    class TwoChannels(PointwiseAcquisition):
        channels = ("objective", "constraint")
        accepts = cast(
            Any,
            {
                "objective": ("objective",),
                "constraint": ("constraint",),
            },
        )
        requires_uncertainty = ("objective",)
        compute_reference = _methods()["compute_reference"]
        score = _methods()["score"]

    two = TwoChannels()
    assert two.accepts == {
        "objective": ("objective",),
        "constraint": ("constraint",),
    }
    assert two.channels == ("objective", "constraint")
    assert two.requires_uncertainty == ("objective",)

    class ConstraintOnly(PointwiseAcquisition):
        channels = ("constraint",)
        accepts = ("constraint",)
        requires_uncertainty = True
        compute_reference = _methods()["compute_reference"]
        score = _methods()["score"]

    constraint = ConstraintOnly()
    assert constraint.accepts == ("constraint",)
    assert constraint.channels == ("constraint",)
    assert constraint.requires_uncertainty is True


def test_accepts_is_not_inherited_when_scoring_is_replaced() -> None:
    class Base(PointwiseAcquisition):
        accepts = ("objective",)
        requires_uncertainty = False
        compute_reference = _methods()["compute_reference"]
        score = _methods()["score"]

    class Inherits(Base):
        pass

    class ReplacesScore(Base):
        accepts = ("score",)
        requires_uncertainty = False

        def score(self, prediction: Any, reference: Any = None, rng: Any = None) -> Any:
            del reference, rng
            return prediction.value[:, 0]

    assert Inherits().accepts == ("objective",)
    assert ReplacesScore().accepts == ("score",)


def test_an_acquisition_with_explicit_accepts_keeps_it() -> None:
    class ExplicitReads(PointwiseAcquisition):
        accepts = ("objective",)
        requires_uncertainty = False
        compute_reference = _methods()["compute_reference"]
        score = _methods()["score"]

    acquisition = ExplicitReads()
    assert acquisition.accepts == ("objective",)
    assert acquisition.requires_uncertainty is False


def test_retired_acquisition_attributes_are_refused() -> None:
    for name, value in (
        ("reads", ("objective",)),
        ("reads_targets", ("objective",)),
        ("channel", "objective"),
    ):
        with pytest.raises(ConfigurationError, match=name) as refusal:
            type(
                "Retired",
                (PointwiseAcquisition,),
                {
                    name: value,
                    "accepts": ("objective",),
                    "requires_uncertainty": False,
                    **_methods(),
                },
            )
        assert refusal.value.code == "unknown_declared_value"


def test_accepts_requires_uncertainty_and_scoring_definition() -> None:
    with pytest.raises(ConfigurationError, match="requires_uncertainty"):

        class MissingRequirement(PointwiseAcquisition):
            accepts = ("objective",)
            compute_reference = _methods()["compute_reference"]
            score = _methods()["score"]


@pytest.mark.parametrize(
    "value",
    [
        ("objective", "objective"),
        ("missing",),
        ("objective", 1),
        "objective",
        ["objective"],
        {},
    ],
)
def test_invalid_accepts_are_refused(value: Any) -> None:
    with pytest.raises(ConfigurationError, match="accepts"):
        type(
            "BadReads",
            (PointwiseAcquisition,),
            {
                "accepts": value,
                "requires_uncertainty": False,
                **_methods(),
            },
        )


@pytest.mark.parametrize(
    ("channels", "accepts"),
    [
        (("objective",), {"objective": ("objective",), "other": ("score",)}),
        (("objective", "constraint"), {"objective": ("objective",)}),
    ],
)
def test_accepts_mapping_must_match_channels(
    channels: tuple[str, ...], accepts: dict[str, tuple[str, ...]]
) -> None:
    with pytest.raises(ConfigurationError, match="accepts"):
        type(
            "Mismatched",
            (PointwiseAcquisition,),
            {
                "channels": channels,
                "accepts": accepts,
                "requires_uncertainty": False,
                **_methods(),
            },
        )


@pytest.mark.parametrize(
    "channels",
    [
        (),
        ("objective", "objective"),
        ("",),
        ("objective", 1),
        "objective",
        ["objective"],
    ],
)
def test_invalid_channels_are_refused(channels: Any) -> None:
    with pytest.raises(ConfigurationError, match="channels"):
        type(
            "BadChannels",
            (PointwiseAcquisition,),
            {
                "channels": channels,
                "accepts": ("objective",),
                "requires_uncertainty": False,
                **_methods(),
            },
        )


@pytest.mark.parametrize(
    ("accepts", "requires"),
    [
        (("objective", "constraint"), ()),
        (("objective", "constraint"), ("objective", "objective")),
        (("objective",), ("constraint",)),
        (("objective",), ("objective", "constraint")),
        (("objective",), ("missing",)),
        (("objective",), "objective"),
        (("objective",), ["objective"]),
    ],
)
def test_invalid_uncertainty_name_lists_are_refused(
    accepts: tuple[str, ...], requires: Any
) -> None:
    with pytest.raises(ConfigurationError, match="requires_uncertainty"):
        type(
            "BadRequirement",
            (PointwiseAcquisition,),
            {
                "accepts": accepts,
                "requires_uncertainty": requires,
                **_methods(),
            },
        )


def test_uncertainty_names_can_use_names_declared_by_accepts() -> None:
    class ReadsObjective(PointwiseAcquisition):
        accepts = ("objective",)
        requires_uncertainty = ("objective",)
        compute_reference = _methods()["compute_reference"]
        score = _methods()["score"]

    assert ReadsObjective().requires_uncertainty == ("objective",)


def test_comparison_surrogate_base_declares_the_label_request() -> None:
    class ComparisonModel(ComparisonSurrogate):
        def fit(self, train_x: Any, train_y: Any) -> None:
            del train_x, train_y

        def predict_proba(self, test_x: Any) -> SurrogatePrediction:
            rows = len(np.atleast_2d(np.asarray(test_x, dtype=float)))
            return SurrogatePrediction.objective(value=np.zeros((rows, 1)))

    class RepeatsDeclaration(ComparisonModel):
        check_fit = ComparisonSurrogate.check_fit

    declared = RepeatsDeclaration()
    assert declared.check_fit(_data((_target("label", (0, 1)),))) is True
    for targets in (
        (_target("f[0]"),),
        (_target("a", (0, 1)), _target("b", (0, 1))),
    ):
        reason = declared.check_fit(_data(targets))
        assert isinstance(reason, str) and reason
    assert ComparisonModel().check_fit(_data((_target("label", (0, 1)),))) is None
