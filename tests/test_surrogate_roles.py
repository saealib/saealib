"""The roles the surrogate and constraint-handler bases carry.

An unbound call passes what its role declares, so a copy, a pickle and a
registry spec of a fitted surrogate keep working outside a run.
"""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

from saealib.component.bindings import _binding_of
from saealib.component.roles import ParameterKind, role_method, roles_of
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.problem.constraint import (
    ConstraintHandler,
    EpsilonConstraintHandler,
    GradientRepairHandler,
    InequalityConstraint,
    StaticToleranceHandler,
)
from saealib.registry import build, to_spec
from saealib.surrogate.base import ComparisonSurrogate, RegressionSurrogate, Surrogate
from saealib.surrogate.per_objective import PerObjectiveSurrogate
from saealib.surrogate.rbf import RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel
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

X = np.array(
    [
        [-1.0, -1.0],
        [-1.0, 1.0],
        [0.0, 0.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [0.5, 0.25],
        [0.25, -0.5],
        [-0.5, 0.25],
    ]
)
Y = np.sum(X**2, axis=1)[:, None]
LABELS = np.array([0, 1, 0, 1, 0, 1, 0, 1])
TEST = np.array([[0.1, 0.2], [0.3, 0.4]])


def _constraint(x: np.ndarray) -> float:
    return float(np.sum(x) - 0.5)


def _epsilon(gen: int) -> float:
    return 0.1 / (gen + 1)


def test_each_base_carries_its_role() -> None:
    assert [role.name for role in roles_of(Surrogate)] == ["surrogate"]
    assert [method.name for method in roles_of(Surrogate)[0].methods] == [
        "fit",
        "predict",
    ]
    assert [role.name for role in roles_of(ConstraintHandler)] == ["constraint_handler"]
    assert [method.name for method in roles_of(ConstraintHandler)[0].methods] == [
        "repair",
        "compute_cv",
        "augment_objective",
        "on_generation_end",
    ]
    assert [role.name for role in roles_of(RegressionSurrogate)] == ["surrogate"]
    assert [role.name for role in roles_of(PerObjectiveSurrogate)] == ["surrogate"]
    assert [role.name for role in roles_of(StaticToleranceHandler)] == [
        "constraint_handler"
    ]


def test_a_comparison_surrogate_carries_a_second_role_before_the_surrogate() -> None:
    carried = roles_of(ComparisonSurrogate)
    assert [role.name for role in carried] == ["comparison_surrogate", "surrogate"]
    assert [method.name for method in carried[0].methods] == ["predict_proba"]
    assert [method.name for method in carried[1].methods] == ["fit", "predict"]
    assert [role.name for role in roles_of(SklearnClassificationSurrogate)] == [
        "comparison_surrogate",
        "surrogate",
    ]


def test_the_role_parameters_are_the_arrays_the_bases_take() -> None:
    fit = role_method(Surrogate, "fit")
    assert fit is not None
    assert fit.parameter_names == ("train_x", "train_y")
    for parameter in fit.parameters:
        assert parameter.kind is ParameterKind.POSITIONAL_OR_KEYWORD
        assert not parameter.has_default
    assert role_method(Surrogate, "predict").parameter_names == ("test_x",)
    assert role_method(ComparisonSurrogate, "predict_proba").parameter_names == (
        "test_x",
    )
    assert role_method(ConstraintHandler, "repair").parameter_names == (
        "x",
        "constraints",
        "lb",
        "ub",
    )
    assert role_method(ConstraintHandler, "compute_cv").parameter_names == (
        "constraints",
        "x",
        "g",
    )
    assert role_method(ConstraintHandler, "augment_objective").parameter_names == (
        "f",
        "constraints",
        "x",
        "g",
    )
    assert role_method(ConstraintHandler, "on_generation_end").parameter_names == (
        "gen",
        "population",
    )


def test_methods_outside_the_role_table_are_not_role_methods() -> None:
    assert role_method(Surrogate, "post_fit") is None
    assert role_method(Surrogate, "contract") is None
    assert role_method(ConstraintHandler, "feasibility_threshold") is None


def test_an_unbound_surrogate_and_handler_run_with_the_role_arguments() -> None:
    rbf = RBFSurrogate(GaussianKernel())
    rbf.fit(X, Y)
    prediction = rbf.predict(TEST)
    classifier = SklearnSVCClassificationSurrogate(random_state=7)
    classifier.fit(X, LABELS)
    handler = StaticToleranceHandler()
    constraints = [InequalityConstraint(_constraint)]
    point = np.array([1.0, 1.0])
    raw = np.array([_constraint(point)])
    bounds = (np.full(2, -2.0), np.full(2, 2.0))
    assert prediction.value.shape == (2, 1)
    np.testing.assert_array_equal(
        classifier.predict(TEST).value, classifier.predict_proba(TEST).value
    )
    np.testing.assert_array_equal(handler.repair(point, constraints, *bounds), point)
    assert handler.compute_cv(constraints, point, raw) == pytest.approx(
        _constraint(point)
    )
    np.testing.assert_array_equal(
        handler.augment_objective(np.array([2.0]), constraints, point, raw),
        np.array([2.0]),
    )
    assert handler.on_generation_end(1, None) is None
    assert _binding_of(rbf) is None
    assert _binding_of(handler) is None


def test_an_override_with_trailing_kwargs_is_accepted() -> None:
    class RepairWithKeyword(StaticToleranceHandler):
        def repair(self, x, constraints, lb, ub, **kwargs):
            return super().repair(x, constraints, lb, ub)

    result = RepairWithKeyword().repair(
        np.array([2.0]), [], np.array([-1.0]), np.array([1.0])
    )
    np.testing.assert_array_equal(result, np.array([1.0]))


def test_a_renamed_surrogate_parameter_is_refused() -> None:
    with pytest.raises(ConfigurationError) as refused:

        class Renamed(Surrogate):
            def fit(self, renamed, train_y):
                return None

            def predict(self, test_x):
                return None

    assert refused.value.code == "role_signature_mismatch"
    assert "Renamed.fit" in str(refused.value)


def test_a_renamed_handler_parameter_is_refused() -> None:
    with pytest.raises(ConfigurationError) as refused:

        class Renamed(ConstraintHandler):
            def compute_cv(self, constraints, x, g):
                return 0.0

            def repair(self, point, constraints, lb, ub):
                return point

    assert refused.value.code == "role_signature_mismatch"
    assert "Renamed.repair" in str(refused.value)


def test_the_base_repair_refuses_an_undeclared_keyword() -> None:
    bounds = (np.array([-1.0]), np.array([1.0]))
    with pytest.raises(TypeError):
        StaticToleranceHandler().repair(
            np.array([2.0]), [], *bounds, parent=np.array([0.0])
        )
    repaired = GradientRepairHandler().repair(
        np.array([2.0]),
        [InequalityConstraint(_constraint)],
        np.full(2, -2.0),
        np.full(2, 2.0),
        parent=np.zeros(2),
    )
    assert repaired.shape == (2,)


def _sklearn_surrogate():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LinearRegression

    return SklearnSurrogate(LinearRegression())


def _sklearn_nn():
    pytest.importorskip("sklearn")
    return SklearnNNSurrogate(hidden_layer_sizes=(4,), max_iter=4, random_state=7)


def _sklearn_rfr():
    pytest.importorskip("sklearn")
    return SklearnRFRSurrogate(n_estimators=3, random_state=7, n_jobs=1)


def _sklearn_gpr():
    pytest.importorskip("sklearn")
    return SklearnGPRSurrogate(optimizer=None, random_state=7)


def _sklearn_xgb():
    pytest.importorskip("xgboost")
    return SklearnXGBSurrogate(n_estimators=2, max_depth=2, random_state=7, n_jobs=1)


def _sklearn_lgbm():
    pytest.importorskip("lightgbm")
    return SklearnLGBMSurrogate(
        n_estimators=2,
        min_child_samples=1,
        verbosity=-1,
        random_state=7,
        n_jobs=1,
    )


def _sklearn_classification():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    return SklearnClassificationSurrogate(LogisticRegression(random_state=7))


def _per_objective():
    return PerObjectiveSurrogate(
        [RBFSurrogate(GaussianKernel()), RBFSurrogate(GaussianKernel())]
    )


def _torch():
    pytest.importorskip("torch")
    import torch

    torch.manual_seed(31)
    return TorchSurrogate(
        torch.nn.Sequential(
            torch.nn.Linear(2, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1)
        ),
        epochs=2,
    )


SERIALIZABLE_SURROGATES = [
    pytest.param(lambda: RBFSurrogate(GaussianKernel()), id="rbf"),
    pytest.param(_sklearn_surrogate, id="sklearn"),
    pytest.param(lambda: SklearnSVMSurrogate(), id="svm"),
    pytest.param(_sklearn_nn, id="nn"),
    pytest.param(_sklearn_rfr, id="rfr"),
    pytest.param(_sklearn_gpr, id="gpr"),
    pytest.param(_sklearn_xgb, id="xgb"),
    pytest.param(_sklearn_lgbm, id="lgbm"),
    pytest.param(_sklearn_classification, id="classification"),
    pytest.param(lambda: SklearnSVCClassificationSurrogate(random_state=7), id="svc"),
    pytest.param(
        lambda: SklearnRFCClassificationSurrogate(
            n_estimators=3, random_state=7, n_jobs=1
        ),
        id="rfc",
    ),
    pytest.param(_per_objective, id="per-objective"),
]

SURROGATES = [
    *SERIALIZABLE_SURROGATES,
    pytest.param(_torch, id="torch"),
]

HANDLER_FACTORIES = {
    "static": StaticToleranceHandler,
    "epsilon": lambda: EpsilonConstraintHandler(_epsilon),
    "gradient": lambda: GradientRepairHandler(max_iter=2),
}

SERIALIZABLE_HANDLERS = ["static", "gradient"]


def _fitted(surrogate) -> None:
    if isinstance(surrogate, PerObjectiveSurrogate):
        surrogate.fit(X, np.column_stack([Y, Y + 1]))
    elif isinstance(surrogate, ComparisonSurrogate):
        surrogate.fit(X, LABELS)
    else:
        surrogate.fit(X, Y)


@pytest.mark.parametrize("factory", SURROGATES)
def test_a_fitted_surrogate_copy_and_pickle_keep_its_prediction(factory) -> None:
    surrogate = factory()
    _fitted(surrogate)
    expected = surrogate.predict(TEST).value
    for clone in (
        copy.copy(surrogate),
        copy.deepcopy(surrogate),
        pickle.loads(pickle.dumps(surrogate)),
    ):
        np.testing.assert_array_equal(clone.predict(TEST).value, expected)
        assert _binding_of(clone) is None


@pytest.mark.parametrize("factory", SERIALIZABLE_SURROGATES)
def test_a_fitted_surrogate_serializes_and_rebuilds(factory) -> None:
    surrogate = factory()
    _fitted(surrogate)
    expected = surrogate.predict(TEST).value
    spec = to_spec(surrogate)
    rebuilt = build(spec)
    assert to_spec(rebuilt) == spec
    _fitted(rebuilt)
    np.testing.assert_array_equal(rebuilt.predict(TEST).value, expected)


def test_a_torch_surrogate_is_refused_by_the_registry() -> None:
    surrogate = _torch()
    with pytest.raises(
        ValidationError,
        match="no attribute 'args' matching required constructor parameter",
    ):
        to_spec(surrogate)


@pytest.mark.parametrize("name", HANDLER_FACTORIES)
def test_a_handler_copy_and_pickle_keep_its_violation(name: str) -> None:
    handler = HANDLER_FACTORIES[name]()
    constraints = [InequalityConstraint(_constraint)]
    point = np.array([1.0, 1.0])
    expected = handler.compute_cv(constraints, point, np.array([_constraint(point)]))
    for clone in (
        copy.copy(handler),
        copy.deepcopy(handler),
        pickle.loads(pickle.dumps(handler)),
    ):
        assert clone.compute_cv(
            constraints, point, np.array([_constraint(point)])
        ) == pytest.approx(expected)
        assert _binding_of(clone) is None


@pytest.mark.parametrize("name", SERIALIZABLE_HANDLERS)
def test_a_handler_serializes_and_rebuilds(name: str) -> None:
    handler = HANDLER_FACTORIES[name]()
    constraints = [InequalityConstraint(_constraint)]
    point = np.array([1.0, 1.0])
    expected = handler.compute_cv(constraints, point, np.array([_constraint(point)]))
    spec = to_spec(handler)
    rebuilt = build(spec)
    assert to_spec(rebuilt) == spec
    assert rebuilt.compute_cv(
        constraints, point, np.array([_constraint(point)])
    ) == pytest.approx(expected)


def test_an_epsilon_handler_is_refused_by_the_registry() -> None:
    handler = EpsilonConstraintHandler(_epsilon)
    with pytest.raises(
        ValidationError,
        match="no attribute 'schedule' matching required constructor parameter",
    ):
        to_spec(handler)


def _two_objective_problem():
    from saealib import Problem

    return Problem(
        func=lambda x: np.array(
            [
                float(np.sum(np.asarray(x) ** 2)),
                float(np.sum((np.asarray(x) - 0.3) ** 2)),
            ]
        ),
        dim=2,
        n_obj=2,
        direction=[-1, -1],
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


def test_one_surrogate_instance_at_two_positions_of_one_configuration_runs() -> None:
    from saealib import (
        GA,
        RandomInitializer,
        Termination,
        TournamentSelection,
        TruncationSelection,
        max_gen,
    )
    from saealib.acquisition import MeanPrediction
    from saealib.operators import CrossoverSBX, MutationUniform
    from saealib.optimizer import Optimizer
    from saealib.strategies import PreSelectionStrategy
    from saealib.surrogate.manager import GlobalSurrogateManager

    shared = RBFSurrogate(GaussianKernel())
    model = PerObjectiveSurrogate([shared, shared])
    optimizer = (
        Optimizer(_two_objective_problem(), seed=5)
        .set_algorithm(
            GA(
                CrossoverSBX(0.9, eta=20.0),
                MutationUniform(0.8, prob_var=0.3),
                TournamentSelection(2),
                TruncationSelection(),
            )
        )
        .set_initializer(RandomInitializer(8, 6))
        .set_surrogate_manager(GlobalSurrogateManager(model))
        .set_acquisition(MeanPrediction())
        .set_strategy(PreSelectionStrategy(8, 2))
        .set_termination(Termination(max_gen(2)))
    )
    state = optimizer.run()
    assert state.gen >= 1
    assert optimizer.surrogate_manager.surrogate is model
    assert model.surrogates[0] is shared
    assert model.surrogates[1] is shared
    assert _binding_of(shared) is None
    assert shared.predict(TEST).value.shape == (2, 1)


def test_a_plain_assignment_to_an_unbound_surrogate_and_handler_takes_effect() -> None:
    surrogate = RBFSurrogate(GaussianKernel())
    surrogate.fit(X, Y)
    surrogate.n_obj = 3
    assert surrogate.n_obj == 3
    assert surrogate.predict(TEST).value.shape == (2, 1)
    surrogate.alpha = 1e-5
    assert surrogate.alpha == 1e-5
    assert surrogate.n_features_in_ is None
    surrogate.fit(X, Y)
    assert surrogate.predict(TEST).value.shape == (2, 1)
    handler = GradientRepairHandler(max_iter=2)
    handler.max_iter = 3
    handler.epsilon = 1e-8
    assert handler.max_iter == 3
    assert handler.epsilon == 1e-8
    for target in (surrogate, handler):
        for name in ("rng", "problem", "pending"):
            with pytest.raises(ConfigurationError) as refused:
                setattr(target, name, object())
            assert refused.value.code == "reserved_attribute"
