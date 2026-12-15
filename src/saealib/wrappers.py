"""Components that apply hooks after the wrapped component's default processing."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np

from saealib.component.config import _picklable_value
from saealib.core.contracts import ComponentContract
from saealib.operators.crossover import Crossover
from saealib.operators.mutation import Mutation
from saealib.surrogate.base import ComparisonSurrogate, Surrogate
from saealib.surrogate.prediction import SurrogatePrediction

_CrossoverHook = Callable[
    [np.ndarray, np.ndarray, np.random.Generator],
    np.ndarray,
]
_MutationHook = Callable[
    [np.ndarray, tuple, np.random.Generator],
    np.ndarray,
]
_SurrogateHook = Callable[
    [np.ndarray, np.ndarray, np.random.Generator],
    None,
]
_DECLARATION_NAMES = (
    "_assumptions",
    "_required_runtime_capabilities",
    "_offered_runtime_capabilities",
    "_representation_requirement",
)
_NO_DECLARATION = object()


def _wrapper_state(wrapper: Any) -> dict[str, Any]:
    """Return the pickled state of a wrapper, dropping an unpicklable hook tuple."""
    state = dict(vars(wrapper))
    hooks = state.get("hooks")
    if type(hooks) is tuple and any(not _picklable_value(hook) for hook in hooks):
        state["hooks"] = ()
    return state


def _wrapper_copy(wrapper: Any) -> Any:
    """Return a shallow copy of a wrapper that keeps its hooks."""
    clone = type(wrapper).__new__(type(wrapper))
    clone.__dict__.update(vars(wrapper))
    return clone


def _wrapper_deepcopy(wrapper: Any, memo: dict[int, Any]) -> Any:
    """Return a deep copy of a wrapper that keeps its hooks."""
    clone = type(wrapper).__new__(type(wrapper))
    memo[id(wrapper)] = clone
    for name, value in vars(wrapper).items():
        object.__setattr__(clone, name, copy.deepcopy(value, memo))
    return clone


def _crossover_rng(wrapper: Any, rng: np.random.Generator | None) -> Any:
    return wrapper.rng if rng is None else rng


def _mutation_rng(wrapper: Any, rng: np.random.Generator | None) -> Any:
    return wrapper.rng if rng is None else rng


def _copy_declarations(wrapper: Any, inner: Any) -> None:
    for name in _DECLARATION_NAMES:
        value = getattr(inner, name, _NO_DECLARATION)
        if value is not _NO_DECLARATION:
            setattr(wrapper, name, value)


def _fit_hooks(
    wrapper: Any,
    train_x: np.ndarray,
    train_y: np.ndarray,
) -> None:
    if not wrapper.hooks:
        return
    rng = wrapper.rng
    for hook in wrapper.hooks:
        hook(train_x, train_y, rng)


class _PostCrossover(Crossover):
    """Crossover that applies hooks to each parent group's offspring.

    Parameters
    ----------
    inner : Crossover
        Crossover whose output the hooks post-process.
    hooks : sequence of callable, optional
        ``fn(offspring, parents, rng) -> numpy.ndarray`` applied in order to
        each parent group.  ``offspring`` has shape ``(n_children, dim)`` and
        ``parents`` has shape ``(n_parents, dim)``.
    """

    _required_importable_parameters = ("hooks",)

    def __init__(
        self,
        inner: Crossover,
        hooks: Sequence[_CrossoverHook] = (),
    ) -> None:
        self.inner = inner
        self.hooks = tuple(hooks)
        _copy_declarations(self, inner)

    @property
    def n_parents(self) -> int:
        """Return the parent count of the wrapped crossover."""
        return self.inner.n_parents

    @property
    def n_children(self) -> int:
        """Return the child count of the wrapped crossover."""
        return self.inner.n_children

    @property
    def prob(self) -> float:
        """Return the crossover probability of the wrapped crossover."""
        return self.inner.prob

    def contract(self) -> ComponentContract:
        """Return the wrapped crossover's contract."""
        return self.inner.contract()

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return the wrapped batch with hooks applied to each parent group."""
        result = self.inner.crossover_batch(parents_batch, bounds, rng)
        if not self.hooks or len(result) == 0:
            return result
        hook_rng = _crossover_rng(self, rng)
        output = np.empty_like(result)
        for index in range(len(result)):
            offspring = result[index]
            for hook in self.hooks:
                offspring = np.asarray(hook(offspring, parents_batch[index], hook_rng))
            output[index] = offspring
        return output

    def crossover(
        self,
        parent: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return the wrapped offspring with hooks applied to one parent group."""
        result = self.inner.crossover(parent, bounds, rng)
        if not self.hooks:
            return result
        hook_rng = _crossover_rng(self, rng)
        for hook in self.hooks:
            result = np.asarray(hook(result, parent, hook_rng))
        return result

    def __getstate__(self) -> dict[str, Any]:
        """Return the state pickle carries."""
        return _wrapper_state(self)

    def __copy__(self) -> _PostCrossover:
        """Return a shallow copy that keeps the hooks."""
        return _wrapper_copy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> _PostCrossover:
        """Return a deep copy that keeps the hooks."""
        return _wrapper_deepcopy(self, memo)


class _PostMutation(Mutation):
    """Mutation that applies hooks to each mutated individual.

    Parameters
    ----------
    inner : Mutation
        Mutation whose output the hooks post-process.
    hooks : sequence of callable, optional
        ``fn(offspring, mutate_range, rng) -> numpy.ndarray`` applied in order
        to each individual.
    """

    _required_importable_parameters = ("hooks",)

    def __init__(
        self,
        inner: Mutation,
        hooks: Sequence[_MutationHook] = (),
    ) -> None:
        self.inner = inner
        self.hooks = tuple(hooks)
        _copy_declarations(self, inner)

    @property
    def prob(self) -> float:
        """Return the mutation probability of the wrapped mutation."""
        return self.inner.prob

    @property
    def prob_var(self) -> float | None:
        """Return the per-variable mutation probability of the wrapped mutation."""
        return self.inner.prob_var

    def contract(self) -> ComponentContract:
        """Return the wrapped mutation's contract."""
        return self.inner.contract()

    def mutate_batch(
        self,
        candidates_batch: np.ndarray,
        mutate_range: tuple,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return the wrapped batch with hooks applied to each individual."""
        result = self.inner.mutate_batch(candidates_batch, mutate_range, rng)
        if not self.hooks or len(result) == 0:
            return result
        hook_rng = _mutation_rng(self, rng)
        output = np.empty_like(result)
        for index in range(len(result)):
            offspring = result[index]
            for hook in self.hooks:
                offspring = np.asarray(hook(offspring, mutate_range, hook_rng))
            output[index] = offspring
        return output

    def mutate(
        self,
        p: np.ndarray,
        mutate_range: tuple,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return the wrapped mutant with hooks applied to one individual."""
        result = self.inner.mutate(p, mutate_range, rng)
        if not self.hooks:
            return result
        hook_rng = _mutation_rng(self, rng)
        for hook in self.hooks:
            result = np.asarray(hook(result, mutate_range, hook_rng))
        return result

    def __getstate__(self) -> dict[str, Any]:
        """Return the state pickle carries."""
        return _wrapper_state(self)

    def __copy__(self) -> _PostMutation:
        """Return a shallow copy that keeps the hooks."""
        return _wrapper_copy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> _PostMutation:
        """Return a deep copy that keeps the hooks."""
        return _wrapper_deepcopy(self, memo)


class _PostFitSurrogate(Surrogate):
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

    def __copy__(self) -> _PostFitSurrogate:
        """Return a shallow copy that keeps the hooks."""
        return _wrapper_copy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> _PostFitSurrogate:
        """Return a deep copy that keeps the hooks."""
        return _wrapper_deepcopy(self, memo)


class _PostFitComparisonSurrogate(_PostFitSurrogate, ComparisonSurrogate):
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
        self.inner = inner
        self.hooks = tuple(hooks)
        _copy_declarations(self, inner)

    def predict_proba(self, test_x: np.ndarray) -> SurrogatePrediction:
        """Return the wrapped surrogate's win-probability prediction."""
        return cast(ComparisonSurrogate, self.inner).predict_proba(test_x)
