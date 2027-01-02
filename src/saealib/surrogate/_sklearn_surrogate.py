"""Scikit-learn surrogate adapter and convenience classes."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from saealib._component_names import _class_path
from saealib.component._bindings import _binding_of
from saealib.component.config import _ExternalRebuild
from saealib.surrogate._prediction import SurrogatePrediction
from saealib.surrogate.base import (
    ComparisonSurrogate,
    RegressionSurrogate,
    _fit_answer,
    _label_column_check,
    _regression_targets_check,
)
from saealib.transform import StandardScaling


def _estimator_params(value: Any, *, deep: bool) -> Mapping[str, Any] | None:
    """Return the parameters of a configurable object, or ``None``."""
    get_params = getattr(value, "get_params", None)
    if not callable(get_params):
        return None
    try:
        params = get_params(deep=deep)
    except Exception:
        return None
    return params if isinstance(params, Mapping) else None


def _unset_random_state_params(value: Any) -> tuple[str, ...]:
    """Return sorted unset ``random_state`` parameter names, including nested ones."""
    params = _estimator_params(value, deep=True)
    if params is None:
        return ()
    unset = []
    for name, item in params.items():
        if not isinstance(name, str) or item is not None:
            continue
        prefix, _, parameter = name.rpartition("__")
        if parameter != "random_state":
            continue
        # Deep parameters also include step names, including disabled steps.
        owner = params.get(prefix) if prefix else value
        declared = _estimator_params(owner, deep=False)
        if declared is not None and parameter in declared:
            unset.append(name)
    return tuple(sorted(unset))


def _external_parts(value: Any, active: set[int]) -> tuple[Any, Any]:
    """Return the comparison and rebuild values of one estimator parameter."""
    identifier = id(value)
    if identifier in active:
        return value, value
    params = _estimator_params(value, deep=False)
    if params is not None:
        active.add(identifier)
        try:
            return _describe_estimator(value, params, active)
        finally:
            active.discard(identifier)
    value_type = type(value)
    if value_type is dict:
        active.add(identifier)
        try:
            comparison = {}
            rebuild = {}
            for key, item in dict.items(value):
                comparison_key, rebuild_key = _external_parts(key, active)
                comparison_item, rebuild_item = _external_parts(item, active)
                comparison[comparison_key] = comparison_item
                rebuild[rebuild_key] = rebuild_item
            return comparison, rebuild
        except TypeError:
            return value, value
        finally:
            active.discard(identifier)
    if value_type is list:
        active.add(identifier)
        try:
            pairs = [_external_parts(item, active) for item in value]
            return [pair[0] for pair in pairs], [pair[1] for pair in pairs]
        finally:
            active.discard(identifier)
    if value_type is tuple:
        active.add(identifier)
        try:
            pairs = [_external_parts(item, active) for item in value]
            return (
                tuple(pair[0] for pair in pairs),
                tuple(pair[1] for pair in pairs),
            )
        finally:
            active.discard(identifier)
    return value, value


def _describe_estimator(
    value: Any, params: Mapping[str, Any], active: set[int]
) -> tuple[dict[str, Any], _ExternalRebuild]:
    """Return the comparison and rebuild descriptor of one estimator."""
    identity = _class_path(type(value))
    comparison_params: dict[str, Any] = {}
    rebuild_params: dict[str, Any] = {}
    for name, param in params.items():
        comparison, rebuild = _external_parts(param, active)
        comparison_params[name] = comparison
        rebuild_params[name] = rebuild
    return (
        {"type": identity, "params": comparison_params},
        _ExternalRebuild(identity, rebuild_params),
    )


def _external_configuration_of(name: str, value: Any) -> tuple[Any, Any] | None:
    """Return the comparison and rebuild pair of an estimator argument."""
    if name != "estimator":
        return None
    params = _estimator_params(value, deep=False)
    if params is None:
        return None
    return _describe_estimator(value, params, set())


class SklearnSurrogate(RegressionSurrogate):
    """
    Surrogate adapter for scikit-learn compatible estimators.

    Wraps any estimator that implements ``fit(X, y)`` and ``predict(X)``.
    Multi-objective problems are handled by fitting one cloned estimator
    per objective, following the same pattern as ``RBF``.

    Parameters
    ----------
    estimator : sklearn estimator
        A scikit-learn compatible regressor instance (e.g. ``SVR()``). It is
        a template and is never fitted: the first ``fit`` clones it once per
        objective, and each later ``fit`` deep-copies the working models from
        the last fit per objective.

    Notes
    -----
    Tested with scikit-learn 1.7 and 1.8, and XGBoost 3.2 and LightGBM 4.6
    through the scikit-learn wrapper. The template estimator is never fitted:
    each fit builds new working models and assigns them only after every model
    has fitted. A fit raises when the estimator cannot be cloned or copied. A
    component spec refuses an estimator whose parameters contain a value
    without a plain rebuild descriptor, such as a ``RandomState`` instance or
    a callable that cannot be imported.

    On a bound component, a fit seeds every parameter named ``random_state``
    or ending in ``__random_state`` whose template value is ``None`` in
    ``get_params(deep=True)``: one draw per unset parameter per working model
    per fit, in objective order and sorted parameter-name order. Explicit
    values are kept unchanged, and an estimator with no unset parameter draws
    nothing. An unbound fit draws nothing.

    Raises
    ------
    ImportError
        If scikit-learn is not installed.
    """

    def __init__(self, estimator: object) -> None:
        try:
            import sklearn  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "scikit-learn is required for surrogate.SklearnSurrogate. "
                "Install it with: pip install saealib[sklearn]"
            ) from e
        self.estimator = estimator
        self._models: list | None = None
        self.n_obj: int | None = None

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        return _external_configuration_of(name, value)

    def check_fit(self, data: Any) -> bool | str | None:
        """Return whether the target columns are all real-valued."""
        return _fit_answer(self, _regression_targets_check(data))

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        """
        Fit the surrogate model.

        Parameters
        ----------
        train_x : np.ndarray
            Training input data. shape: (n_samples, n_features)
        train_y : np.ndarray
            Training output data. shape: (n_samples, n_obj) or (n_samples,).
        """
        from sklearn.base import clone

        arr = np.asarray(train_y, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_obj = arr.shape[1]

        if self._models is None or n_obj != self.n_obj:
            working = [clone(self.estimator) for _ in range(n_obj)]
        else:
            working = [copy.deepcopy(model) for model in self._models]

        unset = (
            _unset_random_state_params(self.estimator)
            if _binding_of(self) is not None
            else ()
        )
        if unset:
            from saealib.execution._random_streams import _external_seed

        for i, model in enumerate(working):
            if unset:
                model.set_params(**{name: _external_seed(self.rng) for name in unset})
            model.fit(train_x, arr[:, i])

        self._models = working
        self.n_obj = n_obj

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        """
        Predict using the surrogate model.

        Parameters
        ----------
        test_x : np.ndarray
            Input data. shape: (n_samples, n_features) or (n_features,)

        Returns
        -------
        SurrogatePrediction
            prediction.value shape: (n_samples, n_obj)
            prediction.std is None
        """
        test = np.asarray(test_x)
        if test.ndim == 1:
            test = test.reshape(1, -1)
        assert self._models is not None
        preds = [m.predict(test) for m in self._models]
        value = np.column_stack(preds)
        return SurrogatePrediction.objective(value=value)


class SklearnSVM(SklearnSurrogate):
    """
    Support Vector Regression surrogate.

    Convenience wrapper around ``SklearnSurrogate`` using
    ``sklearn.svm.SVR``.

    Parameters
    ----------
    **kwargs
        Keyword arguments forwarded to ``sklearn.svm.SVR``.
    """

    def __init__(self, **kwargs: object) -> None:
        from sklearn.svm import SVR

        self.kwargs = kwargs
        super().__init__(SVR(**kwargs))


class SklearnNN(SklearnSurrogate):
    """
    Multi-layer Perceptron surrogate.

    Convenience wrapper around ``SklearnSurrogate`` using
    ``sklearn.neural_network.MLPRegressor``.

    Parameters
    ----------
    **kwargs
        Keyword arguments forwarded to ``sklearn.neural_network.MLPRegressor``.
    """

    def __init__(self, **kwargs: object) -> None:
        from sklearn.neural_network import MLPRegressor

        self.kwargs = kwargs
        super().__init__(MLPRegressor(**kwargs))


class SklearnRFR(SklearnSurrogate):
    """
    Random Forest Regressor surrogate.

    Convenience wrapper around ``SklearnSurrogate`` using
    ``sklearn.ensemble.RandomForestRegressor``.

    Parameters
    ----------
    **kwargs
        Keyword arguments forwarded to
        ``sklearn.ensemble.RandomForestRegressor``.
    """

    def __init__(self, **kwargs: object) -> None:
        from sklearn.ensemble import RandomForestRegressor

        self.kwargs = kwargs
        super().__init__(RandomForestRegressor(**kwargs))


class SklearnGPR(SklearnSurrogate):
    """
    Gaussian Process Regressor surrogate.

    Convenience wrapper around ``SklearnSurrogate`` using
    ``sklearn.gaussian_process.GaussianProcessRegressor``.
    Provides uncertainty estimates via ``SurrogatePrediction.std``,
    enabling compatibility with acquisition functions such as EI, LCB,
    PoF, and MaxUncertainty.

    When ``kernel`` is omitted, the default is the fixed kernel
    ``ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed")``.  The inputs are
    scaled by the variable bounds, and training a free kernel on the few rows
    of a typical start can collapse its length scale and make every prediction
    the same value.  Pass a ``kernel`` with free bounds to train the kernel,
    or ``kernel=None`` for scikit-learn's own default; an explicit kernel and
    an explicit ``kernel=None`` pass through unchanged.

    Parameters
    ----------
    **kwargs
        Keyword arguments forwarded to
        ``sklearn.gaussian_process.GaussianProcessRegressor``
        (e.g. ``kernel``, ``alpha``, ``n_restarts_optimizer``).

    References
    ----------
    :cite:`sacks1989dace`: Sacks, J., Welch, W. J., Mitchell, T. J., & Wynn,
    H. P. (1989). Design and analysis of computer experiments. *Statistical
    Science*, 4(4), 409-423.

    :cite:`rasmussen2006gpml`: Rasmussen, C. E., & Williams, C. K. I.
    (2006). *Gaussian Processes for Machine Learning*. MIT Press.
    """

    provides_uncertainty: bool = True
    independent_outputs: bool = True
    default_transform: ClassVar = {"f": StandardScaling()}

    def __init__(self, **kwargs: object) -> None:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel

        self.kwargs = kwargs
        options = dict(kwargs)
        if "kernel" not in options:
            options["kernel"] = ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed")
        super().__init__(GaussianProcessRegressor(**options))

    def predict(self, test_x: np.ndarray) -> SurrogatePrediction:
        """
        Predict mean and standard deviation using the GP models.

        Parameters
        ----------
        test_x : np.ndarray
            Input data. shape: (n_samples, n_features) or (n_features,)

        Returns
        -------
        SurrogatePrediction
            prediction.value shape: (n_samples, n_obj)
            prediction.std  shape: (n_samples, n_obj)
        """
        test = np.asarray(test_x)
        if test.ndim == 1:
            test = test.reshape(1, -1)
        assert self._models is not None
        means, stds = [], []
        for m in self._models:
            mu, sigma = m.predict(test, return_std=True)
            means.append(mu)
            stds.append(sigma)
        value = np.column_stack(means)
        std = np.column_stack(stds)
        return SurrogatePrediction.objective(value=value, std=std)


class SklearnXGB(SklearnSurrogate):
    """
    XGBoost surrogate.

    Convenience wrapper around ``SklearnSurrogate`` using
    ``xgboost.XGBRegressor``.

    Parameters
    ----------
    **kwargs
        Keyword arguments forwarded to ``xgboost.XGBRegressor``.

    Raises
    ------
    ImportError
        If xgboost is not installed.
    """

    def __init__(self, **kwargs: object) -> None:
        try:
            from xgboost import XGBRegressor
        except ImportError as e:
            raise ImportError(
                "xgboost is required for surrogate.SklearnXGB. "
                "Install it with: pip install saealib[xgboost]"
            ) from e
        self.kwargs = kwargs
        super().__init__(XGBRegressor(**kwargs))


class SklearnLGBM(SklearnSurrogate):
    """
    LightGBM surrogate.

    Convenience wrapper around ``SklearnSurrogate`` using
    ``lightgbm.LGBMRegressor``.

    Parameters
    ----------
    **kwargs
        Keyword arguments forwarded to ``lightgbm.LGBMRegressor``.

    Raises
    ------
    ImportError
        If lightgbm is not installed.
    """

    def __init__(self, **kwargs: object) -> None:
        try:
            from lightgbm import LGBMRegressor
        except ImportError as e:
            raise ImportError(
                "lightgbm is required for surrogate.SklearnLGBM. "
                "Install it with: pip install saealib[lightgbm]"
            ) from e
        self.kwargs = kwargs
        super().__init__(LGBMRegressor(**kwargs))  # type: ignore  # LightGBM stubs mistype __init__ kwargs

    def _check_training_rows(
        self, train_x: np.ndarray, n_columns: int
    ) -> bool | str | None:
        """Return whether there are enough rows for LightGBM to fit."""
        del n_columns
        if len(train_x) < 2:
            return _fit_answer(self, "LGBMRegressor requires at least 2 training rows")
        return _fit_answer(self, True)


class SklearnClassificationSurrogate(ComparisonSurrogate):
    """
    Surrogate adapter for scikit-learn compatible binary classifiers.

    Wraps any estimator that implements ``fit(X, y)`` and
    ``predict_proba(X)``.  ``train_y`` must be binary labels ``{0, 1}``.

    Parameters
    ----------
    estimator : sklearn estimator
        A scikit-learn compatible classifier with ``predict_proba`` support
        (e.g. ``SVC(probability=True)`` or ``RandomForestClassifier()``). It is
        a template and is never fitted: the first ``fit`` clones it into a
        working model, and each later ``fit`` deep-copies the working model
        from the last fit.

    Notes
    -----
    On a bound component, a fit seeds the working estimator at every parameter
    whose name is ``random_state`` or ends in ``__random_state`` and whose
    template value is ``None`` in ``get_params(deep=True)``, drawing one seed
    per unset parameter from the
    component's position stream in sorted parameter-name order. Explicit values
    are kept unchanged, and an estimator with no unset parameter draws nothing.
    An unbound fit draws nothing.

    Raises
    ------
    ImportError
        If scikit-learn is not installed.
    """

    def __init__(self, estimator: object) -> None:
        try:
            import sklearn  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "scikit-learn is required for "
                "surrogate.SklearnClassificationSurrogate. "
                "Install it with: pip install saealib[sklearn]"
            ) from e
        self.estimator = estimator
        self._model: Any = None
        self._labels: np.ndarray | None = None

    @classmethod
    def _external_configuration(cls, name: str, value: Any) -> tuple[Any, Any] | None:
        return _external_configuration_of(name, value)

    def check_fit(self, data: Any) -> bool | str | None:
        """Return whether the target columns are one label column."""
        return _fit_answer(self, _label_column_check(data))

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> None:
        """
        Fit the classifier, or remember the label when there is only one.

        Parameters
        ----------
        train_x : np.ndarray
            Training input data. shape: (n_samples, n_features)
        train_y : np.ndarray
            Binary labels. shape: (n_samples,), values in ``{0, 1}``.
            Labels with more levels, larger is better, are accepted too.
        """
        from sklearn.base import clone

        labels = np.asarray(train_y, dtype=float).ravel()
        if self._model is None:
            working = clone(self.estimator)
        else:
            working = copy.deepcopy(self._model)

        unset = (
            _unset_random_state_params(self.estimator)
            if _binding_of(self) is not None
            else ()
        )
        if unset:
            from saealib.execution._random_streams import _external_seed

            working.set_params(**{name: _external_seed(self.rng) for name in unset})
        distinct = np.unique(labels)
        if len(distinct) > 1:
            working.fit(train_x, labels)
            self._model = working
        self._labels = distinct

    def predict_proba(self, test_x: np.ndarray) -> SurrogatePrediction:
        """
        Return the probability of the larger of two labels.

        After a fit on one label the value is that label for every row, and
        with three or more levels it is the expected label.

        Parameters
        ----------
        test_x : np.ndarray
            Input data. shape: (n_samples, n_features) or (n_features,)

        Returns
        -------
        SurrogatePrediction
            ``value`` shape: ``(n_samples, 1)``, values in ``[0, 1]`` for
            labels in ``{0, 1}``.
        """
        test = np.asarray(test_x)
        if test.ndim == 1:
            test = test.reshape(1, -1)
        labels = self._labels
        if labels is not None and len(labels) == 1:
            return SurrogatePrediction.objective(
                value=np.full((len(test), 1), labels[0])
            )
        assert self._model is not None
        proba = self._model.predict_proba(test)
        if labels is not None and len(labels) > 2:
            return SurrogatePrediction.objective(value=(proba @ labels)[:, None])
        return SurrogatePrediction.objective(value=proba[:, 1:2])


class SklearnSVCClassification(SklearnClassificationSurrogate):
    """
    Support Vector Classification surrogate.

    Convenience wrapper around ``SklearnClassificationSurrogate`` using
    ``sklearn.svm.SVC(probability=True)``.

    Parameters
    ----------
    **kwargs
        Keyword arguments forwarded to ``sklearn.svm.SVC``.
        ``probability=True`` is always set.
    """

    def __init__(self, **kwargs: object) -> None:
        from sklearn.svm import SVC

        kwargs["probability"] = True
        self.kwargs = kwargs
        super().__init__(SVC(**kwargs))


class SklearnRFCClassification(SklearnClassificationSurrogate):
    """
    Random Forest Classification surrogate.

    Convenience wrapper around ``SklearnClassificationSurrogate`` using
    ``sklearn.ensemble.RandomForestClassifier``.

    Parameters
    ----------
    **kwargs
        Keyword arguments forwarded to
        ``sklearn.ensemble.RandomForestClassifier``.
    """

    def __init__(self, **kwargs: object) -> None:
        from sklearn.ensemble import RandomForestClassifier

        self.kwargs = kwargs
        super().__init__(RandomForestClassifier(**kwargs))
