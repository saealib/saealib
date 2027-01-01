"""Abstract base class for surrogate models."""

from __future__ import annotations

import copy
from abc import abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from saealib._public_module import _publish_public_module
from saealib._wrappers import (
    _copy_declarations,
    _fit_hooks,
    _SurrogateHook,
    _wrapper_copy,
    _wrapper_deepcopy,
    _wrapper_state,
)
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.surrogate._prediction import SurrogatePrediction

if TYPE_CHECKING:
    from saealib.strategy import Progress


class Surrogate(Component):
    """Base class for surrogate models."""

    # GP implementation will override this with True.
    provides_uncertainty: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if (
            "fit" in cls.__dict__
            and "independent_outputs" not in cls.__dict__
            and getattr(cls, "independent_outputs", False)
        ):
            cls.independent_outputs = False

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

    def _check_training_rows(
        self, train_x: np.ndarray, n_columns: int
    ) -> bool | str | None:
        """Return whether this model can fit these rows.

        ``True`` or ``None`` means the model has no objection to the rows; a
        non-empty reason string says why it cannot fit them.  Wrappers delegate
        the question to their children.
        """
        del train_x, n_columns
        return True

    def check_fit(self, data: Any) -> bool | str | None:
        """Return whether this model can fit the described target columns.

        Parameters
        ----------
        data : Data
            Read-only fit description with ``n_features`` and ``targets``;
            ``n_features`` is the encoded width, or ``None`` when unknown;
            each target has ``name`` and ``levels``.

        Returns
        -------
        bool or str or None
            ``True`` when the columns can be fitted, a non-empty reason string
            when they cannot, and ``None`` when it is unknown.
        """
        del data
        return None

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
        ctx: Progress | None = None,
    ) -> None:
        """Post-fit lifecycle hook; override to inject custom processing.

        Parameters
        ----------
        train_x : np.ndarray
            Training input data used for this fit. shape: (n_samples, n_features)
        train_y : np.ndarray
            Training output data used for this fit. shape: (n_samples, n_obj)
        ctx : Progress or None, optional
            Progress at the time of fitting.
        """

    def with_post_fit(
        self,
        fn: Callable[[np.ndarray, np.ndarray, Progress | None], None],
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

        new.post_fit = _hook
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


def _definition_index(cls: type, name: str) -> int:
    for index, base in enumerate(cls.__mro__):
        if name in vars(base):
            return index
    return len(cls.__mro__)


def _fit_answer(model: Any, answer: bool | str | None) -> bool | str | None:
    cls = type(model)
    if _definition_index(cls, "fit") < _definition_index(cls, "check_fit"):
        return None
    return answer


def _target_levels(target: Any) -> Any:
    return getattr(target, "levels", None)


def _regression_targets_check(data: Any) -> bool | str:
    if all(_target_levels(target) is None for target in data.targets):
        return True
    return "regression surrogate supports real targets only"


def _label_column_check(data: Any) -> bool | str:
    targets = tuple(data.targets)
    if len(targets) == 1 and _target_levels(targets[0]) is not None:
        return True
    return "expected one label column"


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

    def check_fit(self, data: Any) -> bool | str | None:
        """Return whether the target columns are one label column."""
        return _fit_answer(self, _label_column_check(data))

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
    def provides_uncertainty(self) -> bool:  # ty: ignore[incompatible-property-override]
        """Return whether the wrapped surrogate provides prediction uncertainty."""
        return self.inner.provides_uncertainty

    def _check_training_rows(
        self, train_x: np.ndarray, n_columns: int
    ) -> bool | str | None:
        """Return the wrapped surrogate's answer about these rows."""
        return self.inner._check_training_rows(train_x, n_columns)

    def check_fit(self, data: Any) -> bool | str | None:
        """Return the wrapped surrogate's answer about the fit description."""
        return _fit_answer(self, self.inner.check_fit(data))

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
        ctx: Progress | None = None,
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


class PostFitComparison(PostFitSurrogate, ComparisonSurrogate):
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


_publish_public_module(
    "saealib.surrogate",
    [
        ComparisonSurrogate,
        PostFitComparison,
        PostFitSurrogate,
        RegressionSurrogate,
        Surrogate,
    ],
)


def __getattr__(name: str) -> object:
    if name == "__path__":
        return []
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
