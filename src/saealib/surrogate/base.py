"""Abstract base class for surrogate models."""

from __future__ import annotations

import copy
from abc import abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from saealib.component.base import Component
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.core.contracts import (
    MANY,
    ComponentContract,
    DataSpec,
    PortContract,
    PortDirection,
    PortSpec,
    StateContract,
)
from saealib.core.state import SURROGATES_DEFAULT
from saealib.space.representation import Var
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.wrappers import (
    _copy_declarations,
    _fit_hooks,
    _SurrogateHook,
    _wrapper_copy,
    _wrapper_deepcopy,
    _wrapper_state,
)

if TYPE_CHECKING:
    from saealib.context import OptimizationState


class Surrogate(Component):
    """Base class for surrogate models."""

    # GP implementation will override this with True.
    provides_uncertainty: bool = False

    def contract(self) -> ComponentContract:
        """Return the surrogate model contract."""
        feature_schema = Var(name="F")
        objective_schema = Var(name="O")
        return ComponentContract(
            ports={
                "fitter": PortContract(
                    inputs=(
                        PortSpec(
                            name="train_features",
                            direction=PortDirection.INPUT,
                            data=DataSpec(
                                kind="FeatureBatch",
                                bindings={"feature_schema": feature_schema},
                            ),
                            cardinality=MANY,
                        ),
                        PortSpec(
                            name="train_targets",
                            direction=PortDirection.INPUT,
                            data=DataSpec(
                                kind="FeatureBatch",
                                bindings={"objective_schema": objective_schema},
                            ),
                            cardinality=MANY,
                        ),
                    ),
                ),
                "predictor": PortContract(
                    inputs=(
                        PortSpec(
                            name="test_features",
                            direction=PortDirection.INPUT,
                            data=DataSpec(
                                kind="FeatureBatch",
                                bindings={"feature_schema": feature_schema},
                            ),
                            cardinality=MANY,
                        ),
                    ),
                    outputs=(
                        PortSpec(
                            name="prediction",
                            direction=PortDirection.OUTPUT,
                            data=DataSpec(
                                kind="SurrogatePrediction",
                                bindings={"objective_schema": objective_schema},
                            ),
                            cardinality=MANY,
                        ),
                    ),
                ),
            },
            state=StateContract(exports=(SURROGATES_DEFAULT,)),
        )

    @abstractmethod
    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        """
        Fit the surrogate model.

        Parameters
        ----------
        train_x : np.ndarray
            Training input data. shape: (n_samples, n_features)
        train_y : np.ndarray
            Training output data. shape: (n_samples, n_obj)
            For n_obj == 1, shape (n_samples,) is also accepted.

        Returns
        -------
        None
        """
        pass

    @abstractmethod
    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        """
        Predict using the surrogate model.

        Parameters
        ----------
        test_x : np.ndarray
            Input data for prediction. shape: (n_samples, n_features)

        Returns
        -------
        SurrogatePrediction
            prediction.value shape: (n_samples, n_obj)
            prediction.std  shape: (n_samples, n_obj) or None
        """
        pass

    def post_fit(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        ctx: OptimizationState | None = None,
    ) -> None:
        """Post-fit lifecycle hook; override to inject custom processing.

        Parameters
        ----------
        train_x : np.ndarray
            Training input data used for this fit. shape: (n_samples, n_features)
        train_y : np.ndarray
            Training output data used for this fit. shape: (n_samples, n_obj)
        ctx : OptimizationState or None, optional
            Current optimization context.
        """

    def with_post_fit(
        self,
        fn: Callable[[np.ndarray, np.ndarray, OptimizationState | None], None],
    ) -> Surrogate:
        """Return a copy of this surrogate with ``fn`` appended to the post-fit hook.

        Parameters
        ----------
        fn : callable
            ``fn(train_x, train_y, ctx) -> None``

        Returns
        -------
        Surrogate
            Shallow copy with the hook registered.
        """
        new = copy.copy(self)
        prev = self.post_fit

        def _hook(train_x: np.ndarray, train_y: np.ndarray, ctx=None) -> None:
            prev(train_x, train_y, ctx)
            fn(train_x, train_y, ctx)

        new.post_fit = _hook  # type: ignore  # hook callable; slot type stricter than inferred function signature
        return new


register_role(
    Surrogate,
    Role(
        name="surrogate",
        methods=(
            RoleMethod(
                name="fit",
                parameters=(
                    ParameterSpec("train_x"),
                    ParameterSpec("train_y"),
                ),
                returns="nothing; the model is fitted in place",
            ),
            RoleMethod(
                name="predict",
                parameters=(ParameterSpec("test_x"),),
                returns="one prediction per test row",
            ),
        ),
    ),
)


class RegressionSurrogate(Surrogate):
    """Marker base class for absolute-fitness (regression) surrogates.

    Subclass this when ``train_y`` represents real-valued objective outputs
    and ``predict().value`` is a continuous fitness estimate.
    """


class ComparisonSurrogate(Surrogate):
    """Base class for relative-fitness (comparison) surrogates.

    Subclass this when ``train_y`` holds binary comparison labels ``{0, 1}``
    and predictions are win-probability estimates in ``[0, 1]``.

    ``predict_proba`` is the primary interface; ``predict`` delegates to it
    by default so that managers designed for ``Surrogate`` still work.
    """

    @abstractmethod
    def predict_proba(self, test_x: np.ndarray) -> SurrogatePrediction:
        """Return win-probability estimates.

        Parameters
        ----------
        test_x : np.ndarray
            Input data. shape: (n_samples, n_features)

        Returns
        -------
        SurrogatePrediction
            ``value`` shape: ``(n_samples, 1)``, values in ``[0, 1]``.
            ``std`` is ``None`` unless the model supports uncertainty.
        """

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        """Delegate to ``predict_proba``."""
        return self.predict_proba(test_x)


register_role(
    ComparisonSurrogate,
    Role(
        name="comparison_surrogate",
        methods=(
            RoleMethod(
                name="predict_proba",
                parameters=(ParameterSpec("test_x"),),
                returns="one win probability per test row",
            ),
        ),
    ),
)


class PostFitSurrogate(Surrogate):
    """Surrogate that applies hooks after each fit.

    Parameters
    ----------
    inner : Surrogate
        Surrogate whose fit and predictions are delegated.
    hooks : sequence of callable, optional
        ``fn(train_x, train_y, rng) -> None`` applied in order after ``fit``.
    """

    _required_importable_parameters = ("hooks",)

    def __init__(
        self,
        inner: Surrogate,
        hooks: Sequence[_SurrogateHook] = (),
    ) -> None:
        self.inner = inner
        self.hooks = tuple(hooks)
        _copy_declarations(self, inner)

    @property
    def provides_uncertainty(self) -> bool:
        """Return whether the wrapped surrogate provides prediction uncertainty."""
        return self.inner.provides_uncertainty

    def contract(self) -> ComponentContract:
        """Return the wrapped surrogate's contract."""
        return self.inner.contract()

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        """Fit the wrapped surrogate and run the hooks."""
        self.inner.fit(train_x, train_y)
        _fit_hooks(self, train_x, train_y)

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        """Return the wrapped surrogate's prediction."""
        return self.inner.predict(test_x)

    def post_fit(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        ctx: Any = None,
    ) -> None:
        """Delegate to the wrapped surrogate's post-fit hook."""
        self.inner.post_fit(train_x, train_y, ctx)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state pickle carries."""
        return _wrapper_state(self)

    def __copy__(self) -> PostFitSurrogate:
        """Return a shallow copy that keeps the hooks."""
        return _wrapper_copy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> PostFitSurrogate:
        """Return a deep copy that keeps the hooks."""
        return _wrapper_deepcopy(self, memo)


class PostFitComparisonSurrogate(PostFitSurrogate, ComparisonSurrogate):
    """Comparison surrogate that applies hooks after each fit.

    Parameters
    ----------
    inner : ComparisonSurrogate
        Comparison surrogate whose fit and predictions are delegated.
    hooks : sequence of callable, optional
        ``fn(train_x, train_y, rng) -> None`` applied in order after ``fit``.
    """

    def __init__(
        self,
        inner: ComparisonSurrogate,
        hooks: Sequence[_SurrogateHook] = (),
    ) -> None:
        super().__init__(inner, hooks)

    def predict_proba(self, test_x: np.ndarray) -> SurrogatePrediction:
        """Return the wrapped surrogate's win-probability prediction."""
        return cast(ComparisonSurrogate, self.inner).predict_proba(test_x)
