"""What a driven run publishes and when it stops.

An :class:`OptimizationState` is the value a driven run hands to termination
conditions, to its step iterator, and to later observers.  It is built once per
publication from the working state and holds read-only views of the published
collections and frozen copies of the seed and the problem facts, so it never
changes when the run publishes again and a caller cannot change the published
values through it.

Protection covers the values the runtime owns and a caller cannot reach
otherwise: the published population, archive, and Pareto archive, and the arrays
of those collections.  Not protected, and therefore not a defect of this
module: the problem, the space, components, comparators, the elements of object
genomes and object columns, in-place changes inside containers those objects
hold, and private names such as the name-mangled backing slot of a view.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from saealib.component.position import Position
from saealib.exceptions import ValidationError
from saealib.population import Population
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
        the rows of step 0.
    remaining_fe : int or None
        Smallest remaining budget over the problem's source chain, or ``None``
        when no problem of the chain has a budget.
    decision_count : int
        Evaluated plans the run published.
    population : Population
        Published population, read-only.
    archive : Archive
        Published archive, read-only.
    pareto_archive : ParetoArchive
        Published Pareto archive, read-only.
    problem : Problem
        Read-only view of the problem the run evaluates.
    direction : numpy.ndarray
        Frozen copy of the problem's objective directions.
    n_obj : int
        Number of objectives of the problem.
    comparator : Comparator
        Comparator the problem carries.
    entropy : int or tuple of int
        Root entropy of the run's stream table, also for an unseeded run.
    seed : int, tuple of int, numpy.ndarray, or None
        Immutable value of the seed the run was given; ``None`` when it drew
        fresh entropy.
    data : dict
        User data of the run; the only writable member.
    resumed : bool
        Whether the run continued from saved state.
    finish_reason : str or None
        Reason the run finished, or ``None`` while it runs.
    position : Position
        Position of the optimization the observation belongs to.
    """

    __slots__ = (
        "_archive",
        "_data",
        "_decision_count",
        "_direction",
        "_entropy",
        "_fe",
        "_finish_reason",
        "_gen",
        "_n_obj",
        "_pareto_archive",
        "_population",
        "_position",
        "_problem",
        "_remaining_fe",
        "_resumed",
        "_seed",
        "_step",
    )

    _step: int
    _gen: int
    _fe: int
    _remaining_fe: int | None
    _decision_count: int
    _population: Any
    _archive: Any
    _pareto_archive: Any
    _position: Position
    _problem: Any
    _direction: Any
    _n_obj: int
    _entropy: Any
    _seed: Any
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
        problem: Any,
        direction: Any,
        n_obj: int,
        entropy: Any,
        seed: Any,
        data: dict[str, Any],
        position: Any,
    ) -> None:
        direction = _frozen_array(direction)
        setters = (
            ("_step", int(step)),
            ("_gen", int(gen)),
            ("_fe", int(fe)),
            (
                "_remaining_fe",
                None if remaining_fe is None else int(remaining_fe),
            ),
            ("_decision_count", int(decision_count)),
            ("_population", _read_only_value(population)),
            ("_archive", _read_only_value(archive)),
            ("_pareto_archive", _read_only_value(pareto_archive)),
            ("_position", position),
            ("_problem", _ReadOnlyProblem(problem, direction, int(n_obj))),
            ("_direction", direction),
            ("_n_obj", int(n_obj)),
            ("_entropy", _immutable_value(entropy)),
            ("_seed", _immutable_value(seed)),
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
        object.__setattr__(clone, "_population", _read_only_value(population))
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
        """Return the comparator the problem carries."""
        return getattr(self._problem, "comparator", None)

    @property
    def entropy(self) -> Any:
        """Return the root entropy of the run's stream table."""
        return self._entropy

    @property
    def seed(self) -> Any:
        """Return a fresh read-only view of the immutable seed."""
        return _fresh(self._seed)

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
                "termination must be a termination condition, a Termination, a "
                "callable that takes the observation, or None, not "
                f"{type(termination).__name__}"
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


class _ReadOnlyProblem:
    """Read-only view of the problem a run evaluates.

    The elements of the problem and the objects it holds are not protected;
    only the view's attributes and its objective facts are.

    Parameters
    ----------
    problem : Problem
        Problem of the run.
    direction : numpy.ndarray
        Frozen copy of the problem's objective directions.
    n_obj : int
        Number of objectives the run reported.
    """

    __slots__ = ("_direction", "_n_obj", "_problem")

    def __init__(self, problem: Any, direction: np.ndarray, n_obj: int) -> None:
        object.__setattr__(self, "_problem", problem)
        object.__setattr__(self, "_direction", direction)
        object.__setattr__(self, "_n_obj", n_obj)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"read-only value; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"read-only value; cannot delete {name!r}")

    def __repr__(self) -> str:
        return f"read-only {type(self._problem).__name__} view"

    def __getattr__(self, name: str) -> Any:
        if name == "direction":
            return _fresh(self._direction)
        if name == "n_obj":
            return self._n_obj
        return _read_only_value(getattr(self._problem, name))


class _ReadOnlyCollection:
    """Read-only view of a published population, archive, or Pareto archive.

    Every reading member is defined here and reads the backing collection when
    it is called, so no bound method of the backing collection and no closure
    holding it is returned.  Iteration and indexing are refused because they
    hand out row proxies that write to the collection.  Private names are not
    part of the protection, as the module docstring states.
    """

    __slots__ = ("__collection",)

    def __init__(self, collection: Any) -> None:
        object.__setattr__(self, "_ReadOnlyCollection__collection", collection)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"read-only value; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"read-only value; cannot delete {name!r}")

    def __repr__(self) -> str:
        return f"read-only {type(_backing(self)).__name__}({len(_backing(self))} rows)"

    def __len__(self) -> int:
        return len(_backing(self))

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
        return _read_only_value(_backing(self).get_array(key))

    def get(self, key: str, default: Any = None) -> Any:
        """Return a frozen read of one column, or ``default`` when it is absent."""
        return _read_only_value(_backing(self).get(key, default))

    def extract(self, indices: Any) -> Any:
        """Return an independent copy of the selected rows."""
        return _backing(self).extract(indices)

    @property
    def candidate_ids(self) -> Any:
        """Return a frozen read of the candidate IDs."""
        return _read_only_value(_backing(self).candidate_ids)

    @property
    def columns(self) -> Any:
        """Return a read-only mapping of frozen column arrays."""
        return _read_only_value(_backing(self).columns)

    @property
    def schema(self) -> Any:
        """Return a read-only mapping of the collection's column declarations."""
        return _read_only_value(_backing(self).schema)

    @property
    def direction(self) -> Any:
        """Return a frozen read of the collection's objective directions."""
        return _read_only_value(_backing(self).direction)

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


def _frozen_array(value: Any) -> np.ndarray:
    """Return a detached copy that no base in its chain can make writable.

    Object dtypes, including structured dtypes with object fields, cannot be
    reconstructed from a raw buffer; they are returned as read-only copies.
    """
    array = np.asarray(value)
    if array.dtype.hasobject:
        frozen = np.array(array, copy=True, subok=False)
        frozen.setflags(write=False)
        return frozen
    contiguous = np.ascontiguousarray(array)
    frozen = np.frombuffer(contiguous.tobytes(), dtype=contiguous.dtype)
    return frozen.reshape(array.shape)


def _fresh(value: Any) -> Any:
    """Return a fresh read of a stored value so its metadata is not shared."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return _frozen_array(value)
        return value.view()
    return value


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


def _read_only_value(value: Any) -> Any:
    """Return a read-only view of a value a published collection returns."""
    if isinstance(value, np.ndarray):
        return _frozen_array(value)
    if isinstance(value, Population):
        return _ReadOnlyCollection(value)
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _read_only_value(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_read_only_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_read_only_value(item) for item in value)
    return value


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
