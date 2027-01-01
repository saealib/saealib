"""What a driven run publishes and when it stops.

An :class:`OptimizationState` is the value a driven run hands to termination
conditions, to its step iterator, and to later observers.  It is built once per
publication from the working state and holds read-only views of the published
collections, frozen copies of the seed and the problem facts, and the random
stream record of that publication, so it never changes when the run publishes
again and a caller cannot change the published values through it.

Protection covers the values the runtime owns and a caller cannot reach
otherwise: the published population, archive, and Pareto archive, the arrays
of those collections, and object-column cells returned from a collection read.
Not protected, and therefore not a defect of this module: the space and the
objects it holds, components, comparators, the elements of object genomes,
in-place changes inside containers those objects hold, and private names such
as the name-mangled backing slot of a view.  The problem is exposed through
:class:`ProblemView`.
"""

from __future__ import annotations

import copy
import numbers
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.component.position import Position
from saealib.exceptions import ValidationError
from saealib.execution._random_streams import _DERIVATION_VERSION
from saealib.population import Population
from saealib.problem._view import (
    ProblemView,
    _fresh,
    _frozen_array,
)
from saealib.problem._view import (
    _read_only_value as _read_only_array_value,
)
from saealib.termination import Termination

__all__ = ["OptimizationState"]


class OptimizationState:
    """Read-only value of the last publication of a driven run.

    A run rebuilds it after every publication.  It holds read-only views of the
    published collections and frozen copies of the seed and the problem facts,
    so an observation keeps the values of its own step while the run goes on and
    a caller cannot change published values or the seed through it.  Only `data`
    is writable, and a write takes effect at once.

    Attributes
    ----------
    step : int
        Last published step number; ``0`` after the first publication.
    gen : int
        Generations the run counted, the sum of the ``generations`` of every
        published proposal from step 1 on.
    fe : int
        Rows charged to the optimization's problem at publication, including
        the rows of step 0.  The observation handed to the stop test carries
        the current ledger count at decision time instead.
    remaining_fe : int or None
        Smallest remaining budget over the problem's source chain, or ``None``
        when no problem of the chain has a budget.  The observation handed to
        the stop test carries the current remaining budget at decision time.
    decision_count : int
        Evaluated plans the run published.
    population : Population
        Published population, read-only.
    archive : Archive
        Published archive, read-only.
    pareto_archive : ParetoArchive
        Published Pareto archive, read-only.
    archives : Mapping
        Read-only mapping from archive names to read-only collection views.
        The library archives are ``main``, ``pareto``, and ``evaluations``;
        declared method archives follow their names.
    problem : ProblemView
        Read-only view of the problem the run evaluates.
    direction : numpy.ndarray
        Frozen copy of the problem's objective directions.
    n_obj : int
        Number of objectives of the problem.
    comparator : Comparator
        Comparator the optimization ranks with, as reported by the
        comparison component it uses.
    tree : ComponentTree
        Read-only component tree of the optimization, with run-tree positions.
    surrogate_accuracy : Mapping
        Read-only mapping from the position string of each component that
        reports a surrogate accuracy to that component's last accuracy, or
        ``None`` before its first report.
    entropy : int or tuple of int
        Root entropy of the run's stream table, also for an unseeded run.
    seed : int, tuple of int, numpy.ndarray, or None
        Immutable value of the seed the run was given; ``None`` when it drew
        fresh entropy.
    derivation_version : int
        Version of the stream derivation used by the run.
    explicit_seeds : Mapping
        Read-only mapping from component position text to the explicit seed
        recorded for that position.
    data : dict
        User data of the run; the only writable member.
    resumed : bool
        Whether the run continued from saved state.
    finish_reason : str or None
        Reason the run finished, or ``None`` while it runs.
    position : Position
        Position of the optimization the observation belongs to.
    key : str, int, or None
        Key of the ``branch`` or ``solve`` call that made this copy, or ``None``
        for an optimization that lives for the whole run.
    """

    __slots__ = (
        "_archive",
        "_archives",
        "_comparator",
        "_data",
        "_decision_count",
        "_derivation_version",
        "_direction",
        "_entropy",
        "_explicit_seeds",
        "_fe",
        "_finish_reason",
        "_gen",
        "_key",
        "_n_obj",
        "_pareto_archive",
        "_population",
        "_position",
        "_problem",
        "_remaining_fe",
        "_resumed",
        "_seed",
        "_step",
        "_surrogate_accuracy",
        "_tree",
    )

    _step: int
    _gen: int
    _fe: int
    _remaining_fe: int | None
    _decision_count: int
    _population: Any
    _archive: Any
    _archives: Any
    _comparator: Any
    _key: Any
    _surrogate_accuracy: Any
    _tree: Any
    _pareto_archive: Any
    _position: Position
    _problem: Any
    _direction: Any
    _n_obj: int
    _entropy: Any
    _seed: Any
    _derivation_version: int
    _explicit_seeds: Mapping[str, Any]
    _data: dict[str, Any]
    _resumed: bool
    _finish_reason: str | None

    def __init__(
        self,
        *,
        step: int,
        gen: int,
        fe: int,
        remaining_fe: int | None,
        decision_count: int,
        population: Any,
        archive: Any,
        pareto_archive: Any,
        archives: Mapping[str, Any] | None = None,
        problem: Any,
        direction: Any,
        n_obj: int,
        entropy: Any,
        seed: Any,
        derivation_version: int = _DERIVATION_VERSION,
        explicit_seeds: Any = (),
        data: dict[str, Any],
        position: Any,
        comparator: Any = None,
        surrogate_accuracy: Mapping[str, Any] | None = None,
        key: Any = None,
        tree: Any = None,
    ) -> None:
        direction = _frozen_array(direction)
        named = {"main": archive, "pareto": pareto_archive}
        if archives is not None:
            named.update(archives)
        views = MappingProxyType(
            {name: _read_only_collection_value(value) for name, value in named.items()}
        )
        setters = (
            ("_step", int(step)),
            ("_gen", int(gen)),
            ("_fe", int(fe)),
            (
                "_remaining_fe",
                None if remaining_fe is None else int(remaining_fe),
            ),
            ("_decision_count", int(decision_count)),
            ("_population", _read_only_collection_value(population)),
            ("_archive", views["main"]),
            ("_pareto_archive", views["pareto"]),
            ("_archives", views),
            ("_position", position),
            (
                "_problem",
                problem if isinstance(problem, ProblemView) else ProblemView(problem),
            ),
            ("_direction", direction),
            ("_n_obj", int(n_obj)),
            ("_comparator", comparator),
            ("_key", key),
            ("_tree", tree),
            (
                "_surrogate_accuracy",
                MappingProxyType(dict(surrogate_accuracy or {})),
            ),
            ("_entropy", _immutable_value(entropy)),
            ("_seed", _immutable_value(seed)),
            ("_derivation_version", _immutable_value(derivation_version)),
            ("_explicit_seeds", _explicit_seed_map(explicit_seeds)),
            ("_data", data),
            ("_resumed", False),
            ("_finish_reason", None),
        )
        for name, value in setters:
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"read-only value; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"read-only value; cannot delete {name!r}")

    def __repr__(self) -> str:
        return (
            f"OptimizationState(step={self._step}, gen={self._gen}, "
            f"fe={self._fe}, decision_count={self._decision_count}, "
            f"finish_reason={self._finish_reason!r})"
        )

    def _with_finish_reason(self, reason: str) -> OptimizationState:
        """Return an instance of this observation that carries ``reason``."""
        clone = object.__new__(OptimizationState)
        for name in OptimizationState.__slots__:
            object.__setattr__(clone, name, object.__getattribute__(self, name))
        object.__setattr__(clone, "_finish_reason", reason)
        return clone

    def _with_population(self, population: Any) -> OptimizationState:
        """Return an instance of this observation that shows ``population``."""
        clone = object.__new__(OptimizationState)
        for name in OptimizationState.__slots__:
            object.__setattr__(clone, name, object.__getattribute__(self, name))
        object.__setattr__(
            clone, "_population", _read_only_collection_value(population)
        )
        return clone

    def _with_pareto_archive(self, pareto_archive: Any) -> OptimizationState:
        """Return an instance of this observation with a replaced Pareto archive."""
        clone = object.__new__(OptimizationState)
        for name in OptimizationState.__slots__:
            object.__setattr__(clone, name, object.__getattribute__(self, name))
        view = _read_only_collection_value(pareto_archive)
        object.__setattr__(clone, "_pareto_archive", view)
        named = dict(object.__getattribute__(self, "_archives"))
        named["pareto"] = view
        object.__setattr__(clone, "_archives", MappingProxyType(named))
        return clone

    def _with_collections(
        self, *, population: Any, archive: Any, pareto_archive: Any
    ) -> OptimizationState:
        """Return an instance of this observation showing replaced collections."""
        clone = object.__new__(OptimizationState)
        for name in OptimizationState.__slots__:
            object.__setattr__(clone, name, object.__getattribute__(self, name))
        archive_view = _read_only_collection_value(archive)
        pareto_view = _read_only_collection_value(pareto_archive)
        object.__setattr__(
            clone, "_population", _read_only_collection_value(population)
        )
        object.__setattr__(clone, "_archive", archive_view)
        object.__setattr__(clone, "_pareto_archive", pareto_view)
        named = dict(object.__getattribute__(self, "_archives"))
        named["main"] = archive_view
        named["pareto"] = pareto_view
        object.__setattr__(clone, "_archives", MappingProxyType(named))
        return clone

    def _with_evaluation_counts(
        self, fe: int, remaining_fe: int | None
    ) -> OptimizationState:
        """Return an instance of this observation with current evaluation counts."""
        clone = object.__new__(OptimizationState)
        for name in OptimizationState.__slots__:
            object.__setattr__(clone, name, object.__getattribute__(self, name))
        object.__setattr__(clone, "_fe", int(fe))
        object.__setattr__(
            clone, "_remaining_fe", None if remaining_fe is None else int(remaining_fe)
        )
        return clone

    def _with_merged_archive(
        self,
        archive: Any,
        fe: int,
        representative: OptimizationState,
    ) -> OptimizationState:
        """Return an instance of this observation with a merged archive and fe."""
        clone = object.__new__(OptimizationState)
        for name in OptimizationState.__slots__:
            object.__setattr__(clone, name, object.__getattribute__(self, name))
        view = _read_only_collection_value(archive)
        object.__setattr__(clone, "_archive", view)
        named = dict(object.__getattribute__(self, "_archives"))
        named["main"] = view
        object.__setattr__(clone, "_archives", MappingProxyType(named))
        object.__setattr__(clone, "_fe", int(fe))
        object.__setattr__(clone, "_problem", representative.problem)
        object.__setattr__(clone, "_direction", representative.direction)
        object.__setattr__(clone, "_n_obj", representative.n_obj)
        return clone

    @property
    def step(self) -> int:
        """Return the last published step number."""
        return self._step

    @property
    def gen(self) -> int:
        """Return the generations the run counted."""
        return self._gen

    @property
    def fe(self) -> int:
        """Return the rows charged to the problem at publication."""
        return self._fe

    @property
    def remaining_fe(self) -> int | None:
        """Return the smallest remaining budget over the problem's chain."""
        return self._remaining_fe

    @property
    def decision_count(self) -> int:
        """Return the evaluated plans the run published."""
        return self._decision_count

    @property
    def population(self) -> Any:
        """Return the published population, read-only."""
        return self._population

    @property
    def archive(self) -> Any:
        """Return the published archive, read-only."""
        return self._archive

    @property
    def pareto_archive(self) -> Any:
        """Return the published Pareto archive, read-only."""
        return self._pareto_archive

    @property
    def archives(self) -> Mapping[str, Any]:
        """Return the published named archives as read-only views."""
        return self._archives

    @property
    def problem(self) -> Any:
        """Return the read-only view of the problem."""
        return self._problem

    @property
    def direction(self) -> Any:
        """Return a fresh read-only view of the frozen objective directions."""
        return _fresh(self._direction)

    @property
    def n_obj(self) -> int:
        """Return the number of objectives of the problem."""
        return self._n_obj

    @property
    def comparator(self) -> Any:
        """Return the Comparator the optimization ranks with."""
        return self._comparator

    @property
    def tree(self) -> Any:
        """Return the read-only component tree of the optimization."""
        return self._tree

    @property
    def surrogate_accuracy(self) -> Mapping[str, Any]:
        """Return a read-only mapping of positions to reported accuracies."""
        return self._surrogate_accuracy

    @property
    def key(self) -> Any:
        """Return the branch or solve key of this optimization, or ``None``."""
        return self._key

    @property
    def entropy(self) -> Any:
        """Return the root entropy of the run's stream table."""
        return self._entropy

    @property
    def seed(self) -> Any:
        """Return a fresh read-only view of the immutable seed."""
        return _fresh(self._seed)

    @property
    def derivation_version(self) -> int:
        """Return the version of the stream derivation used by the run."""
        return self._derivation_version

    @property
    def explicit_seeds(self) -> Mapping[str, Any]:
        """Return a read-only mapping of component positions to explicit seeds."""
        return self._explicit_seeds

    @property
    def data(self) -> dict[str, Any]:
        """Return the user data of the run."""
        return self._data

    @property
    def resumed(self) -> bool:
        """Return whether the run continued from saved state."""
        return self._resumed

    @property
    def finish_reason(self) -> str | None:
        """Return the reason the run finished, or ``None`` while it runs."""
        return self._finish_reason

    @property
    def position(self) -> Position:
        """Return the position of the optimization this observation belongs to."""
        return self._position


class _StopPredicate:
    """A termination condition evaluated against one observation.

    Parameters
    ----------
    termination : TerminationCondition, Termination, callable, or None
        Condition the run stops on.  ``None`` never stops the run.
    """

    __slots__ = ("_evaluate",)

    def __init__(self, termination: Any) -> None:
        if termination is None:
            self._evaluate = None
            return
        if isinstance(termination, Termination):
            self._evaluate = termination.is_terminated
            return
        if not callable(termination):
            raise ValidationError(
                "termination must be a termination condition, a "
                "termination.Termination, a callable that takes the observation, "
                "or None, not "
                f"{_component_name(termination)}"
            )
        self._evaluate = termination

    def holds(self, observation: OptimizationState) -> bool:
        """Return whether the condition holds on ``observation``.

        Parameters
        ----------
        observation : OptimizationState
            Value a publication left behind.

        Returns
        -------
        bool
            Whether the run should stop.

        Raises
        ------
        BaseException
            Whatever the condition or its truth conversion raises; the caller
            decides what that leaves unchanged.
        """
        if self._evaluate is None:
            return False
        return bool(self._evaluate(observation))


class _ReadOnlyCollection:
    """Read-only view of a published population, archive, or Pareto archive.

    Every reading member is defined here and reads the captured snapshot of
    the collection when it is called, so no bound method of the backing
    collection and no closure holding it is returned.  Iteration and indexing
    are refused because they hand out row proxies that write to the collection.
    Private names are not part of the protection, as the module docstring
    states.
    """

    __slots__ = ("__collection", "__rows")

    def __init__(self, collection: Any) -> None:
        snapshot = (
            collection._snapshot() if hasattr(collection, "_snapshot") else collection
        )
        object.__setattr__(self, "_ReadOnlyCollection__collection", snapshot)
        object.__setattr__(self, "_ReadOnlyCollection__rows", len(snapshot))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"read-only value; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"read-only value; cannot delete {name!r}")

    def __repr__(self) -> str:
        backing = _backing(self)
        name = getattr(backing, "_type_name", type(backing).__name__)
        return f"read-only {name}({len(backing)} rows)"

    def __len__(self) -> int:
        return int(object.__getattribute__(self, "_ReadOnlyCollection__rows"))

    def _slice(self, value: Any) -> Any:
        rows = len(self)
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] != rows:
            return value[:rows]
        return value

    def __iter__(self):
        raise TypeError(
            "a published collection is read-only; read a column with get_array()"
        )

    def __getitem__(self, index: object) -> Any:
        raise TypeError(
            "a published collection is read-only; read a column with get_array()"
        )

    def __getstate__(self) -> Any:
        raise TypeError(
            "a published collection view cannot be copied or pickled; read its "
            "values instead"
        )

    def __reduce__(self) -> Any:
        raise TypeError(
            "a published collection view cannot be copied or pickled; read its "
            "values instead"
        )

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("_") and name in _backing(self).schema:
            return self.get_array(name)
        raise AttributeError(f"a published collection view has no attribute {name!r}")

    def get_array(self, key: str) -> Any:
        """Return a frozen read of one column of the published collection."""
        return _read_only_archive_value(self._slice(_backing(self).get_array(key)))

    def get(self, key: str, default: Any = None) -> Any:
        """Return a frozen read of one column, or ``default`` when it is absent."""
        return _read_only_archive_value(self._slice(_backing(self).get(key, default)))

    def _snapshot(self) -> Any:
        return _backing(self)

    def extract(self, indices: Any) -> Any:
        """Return an independent copy of the selected rows."""
        return self._snapshot().extract(indices)

    def resolve(self, ids: Any) -> Any:
        """Return the retained row IDs for candidate IDs of the collection."""
        return self._snapshot().resolve(ids)

    @property
    def candidate_ids(self) -> Any:
        """Return a frozen read of the candidate IDs."""
        return _read_only_collection_value(self._slice(_backing(self).candidate_ids))

    @property
    def columns(self) -> Any:
        """Return a read-only mapping of frozen column arrays."""
        columns = {
            key: self._slice(value) for key, value in _backing(self).columns.items()
        }
        return _read_only_archive_value(columns)

    @property
    def schema(self) -> Any:
        """Return a read-only mapping of the collection's column declarations."""
        return _read_only_collection_value(_backing(self).schema)

    @property
    def direction(self) -> Any:
        """Return a frozen read of the collection's objective directions."""
        return _read_only_collection_value(_backing(self).direction)

    @property
    def value_version(self) -> int:
        """Return the value-version counter of the published collection."""
        return int(_backing(self).value_version)

    @property
    def structure_version(self) -> int:
        """Return the structure-version counter of the published collection."""
        return int(_backing(self).structure_version)


def _backing(view: _ReadOnlyCollection) -> Any:
    """Return the collection one read-only view wraps."""
    return object.__getattribute__(view, "_ReadOnlyCollection__collection")


def _explicit_seed_map(entries: Any) -> Mapping[str, Any]:
    """Return a read-only mapping from position text to explicit seed."""
    return MappingProxyType(
        {str(entry["position"]): _immutable_value(entry["seed"]) for entry in entries}
    )


def _immutable_value(value: Any) -> Any:
    """Return an immutable copy of a seed or an entropy."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _immutable_value(value.item())
        if value.dtype.hasobject:
            return tuple(_immutable_value(item) for item in value.tolist())
        return _frozen_array(value)
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (list, tuple)):
        return tuple(_immutable_value(item) for item in value)
    return value


def _collection_view(value: Any) -> Any:
    """Return the read-only collection view when ``value`` is a collection."""
    if isinstance(value, Population):
        return _ReadOnlyCollection(value)
    return value


def _read_only_collection_value(value: Any) -> Any:
    """Return a read-only view of a value a published collection returns."""
    return _read_only_array_value(value, collection=_collection_view)


def _read_only_archive_value(value: Any) -> Any:
    """Return a frozen read with object-column cells isolated from the backing."""
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        try:
            copied = copy.deepcopy(value)
        except Exception as error:
            raise ValidationError(
                "object column values in a published collection must be copyable "
                f"({type(error).__name__}: {error})"
            ) from error
        frozen = np.array(copied, copy=True, subok=False)
        frozen.setflags(write=False)
        return frozen
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _read_only_archive_value(item) for key, item in value.items()}
        )
    return _read_only_collection_value(value)


def problem_facts(problem: Any) -> tuple[np.ndarray, int]:
    """Return the frozen problem facts a run reports from now on.

    Parameters
    ----------
    problem : Problem
        Problem of the run.

    Returns
    -------
    tuple
        Frozen objective directions and the number of objectives.
    """
    return _frozen_array(problem.direction), int(problem.n_obj)


def immutable_seed(seed: Any) -> Any:
    """Return the immutable form of a seed a run was given.

    Parameters
    ----------
    seed : int, sequence of int, numpy.ndarray, or None
        Seed of the run.

    Returns
    -------
    int, tuple, numpy.ndarray, or None
        An integer stays an integer, a sequence becomes a tuple, an object
        array becomes a tuple, and a numeric array becomes a frozen copy.
    """
    return _immutable_value(seed)


_publish_public_module("saealib.core", [OptimizationState])
