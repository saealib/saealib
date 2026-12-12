"""Deterministic random streams derived from a run's entropy.

Every position of a component tree gets its own stream.  A stream's key is built
from the derivation version, the enclosing branch path, the position, and the
replacement number of every prefix of the position, so two positions never share
a stream and replacing a component re-keys that component and everything below
it.  The key is hashed into eight 32-bit words that seed a NumPy ``PCG64``
generator, which makes the derivation reproducible across processes.

`_RandomStreams` owns the streams of one run.  It creates a generator on first
request, so the order in which components ask for their streams does not matter,
and it prepares a replacement attempt with `_RandomStreams.stage`; the caller
commits the attempt once it knows which positions received a different instance.
A rejected attempt rolls the streams back to the moment `stage` was called.

An explicit per-component seed is the second source of a stream.  Such a stream
depends on the seed alone, so the same explicit seed at two positions gives
identical draws, and it is recorded for its key so that requesting the key with
another seed is refused until a replacement re-keys the position.

This module is where a run, and a standalone call that is given no seed, draw
their fresh entropy.
"""

from __future__ import annotations

import hashlib
import numbers
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, cast

import numpy as np

from saealib.component.position import (
    Attribute,
    Index,
    Key,
    Position,
    _decimal,
    _parse_decimal,
)
from saealib.exceptions import ConfigurationError, ValidationError

_DERIVATION_VERSION: Final = 1
_HASH_DIGEST_SIZE: Final = 32
_HASH_PERSON: Final = b"saealib-rng"
_LENGTH_BYTES: Final = 8
_EXTERNAL_SEED_LIMIT: Final = 2**32

_INVALID_BRANCH_ID: Final = "invalid_branch_id"
_INVALID_SEED: Final = "invalid_seed"
_INVALID_STREAM_POSITION: Final = "invalid_stream_position"
_EXPLICIT_SEED_CHANGED: Final = "explicit_seed_changed"
_STAGE_CLOSED: Final = "random_streams_stage_closed"
_STAGE_OPEN: Final = "random_streams_stage_open"
_STATE_MISMATCH: Final = "random_streams_state_mismatch"
_UNSUPPORTED_DERIVATION_VERSION: Final = "unsupported_derivation_version"
_STREAM_SPAWNED: Final = "random_stream_spawned"

_TAG_DERIVATION_VERSION: Final = b"V"
_TAG_BRANCH_STEP: Final = b"b"
_TAG_POSITION: Final = b"P"
_TAG_NUMBER: Final = b"n"
_TAG_ATTRIBUTE: Final = b"A"
_TAG_INDEX: Final = b"I"
_TAG_STRING_KEY: Final = b"K"
_TAG_INTEGER_KEY: Final = b"J"
_TAG_STRING_BRANCH: Final = b"S"
_TAG_INTEGER_BRANCH: Final = b"N"


@dataclass(frozen=True)
class _BranchStep:
    """One branch below a position of an enclosing namespace.

    Attributes
    ----------
    parent : Position
        Position of the branch inside the enclosing namespace: the run's tree
        for the first step, or the preceding branch for a later step.
    branch_id : str or int
        Identifier of the branch at that parent.  String and integer ids stay
        distinct.
    """

    parent: Position
    branch_id: str | int

    def __post_init__(self) -> None:
        if type(self.parent) is not Position:
            raise ValidationError("A branch step parent must be a Position")
        if type(self.branch_id) is not str and type(self.branch_id) is not int:
            raise ValidationError("A branch id must be a string or an integer")
        if isinstance(self.branch_id, str):
            try:
                self.branch_id.encode("utf-8")
            except UnicodeEncodeError as error:
                raise ConfigurationError(
                    "A string branch id must be encodable as UTF-8",
                    code=_INVALID_BRANCH_ID,
                ) from error


_BranchPath = tuple[_BranchStep, ...]
_NumberSource = Callable[[_BranchPath, Position], int]
_Seed = int | tuple[int, ...]
_SeedInput = _Seed | list[int] | np.ndarray


def _fresh_entropy() -> int:
    """Return a run entropy drawn from the operating system.

    Returns
    -------
    int
        Entropy of a fresh NumPy seed sequence.
    """
    return cast(int, np.random.SeedSequence().entropy)


def _standalone_generator() -> np.random.Generator:
    """Return a generator seeded from fresh operating-system entropy.

    Returns
    -------
    numpy.random.Generator
        Generator in the initial state of fresh entropy.
    """
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(_fresh_entropy()))
    )


def _prefixes(position: Position) -> tuple[Position, ...]:
    """Return the position and every prefix of it, from the root down."""
    parts = position.parts
    return tuple(Position(*parts[:count]) for count in range(len(parts) + 1))


def _write_field(buffer: bytearray, tag: bytes, payload: bytes) -> None:
    """Append a type tag, the payload length, and the payload."""
    buffer += tag
    buffer += len(payload).to_bytes(_LENGTH_BYTES, "big")
    buffer += payload


def _write_decimal(buffer: bytearray, tag: bytes, value: int) -> None:
    """Append a signed decimal integer with its type tag and length."""
    _write_field(buffer, tag, _decimal(value).encode("ascii"))


def _write_text(buffer: bytearray, tag: bytes, value: str) -> None:
    """Append UTF-8 text with its type tag and length.

    A position segment is persisted in its escaped text form, which keeps lone
    surrogates distinct through a JSON round trip; a branch id is validated as
    UTF-8 by `_BranchStep` before it reaches this encoding.
    """
    _write_field(buffer, tag, value.encode("utf-8", "surrogatepass"))


def _write_segment(buffer: bytearray, segment: Attribute | Index | Key) -> None:
    """Append one position segment with its kind tag and length."""
    if isinstance(segment, Attribute):
        _write_text(buffer, _TAG_ATTRIBUTE, segment.name)
    elif isinstance(segment, Index):
        _write_decimal(buffer, _TAG_INDEX, segment.value)
    elif isinstance(segment.value, str):
        _write_text(buffer, _TAG_STRING_KEY, segment.value)
    else:
        _write_decimal(buffer, _TAG_INTEGER_KEY, segment.value)


def _write_position(
    buffer: bytearray,
    position: Position,
    branch: _BranchPath,
    numbers: _NumberSource,
) -> None:
    """Append a position interleaved with the numbers of its prefixes."""
    prefixes = _prefixes(position)
    buffer += _TAG_POSITION
    buffer += len(prefixes).to_bytes(_LENGTH_BYTES, "big")
    _write_decimal(buffer, _TAG_NUMBER, numbers(branch, prefixes[0]))
    for segment, prefix in zip(position.parts, prefixes[1:]):
        _write_segment(buffer, segment)
        _write_decimal(buffer, _TAG_NUMBER, numbers(branch, prefix))


def _canonical_bytes(
    branch: _BranchPath,
    position: Position,
    numbers: _NumberSource,
) -> bytes:
    """Return the canonical encoding of one derivation key.

    Parameters
    ----------
    branch : tuple of _BranchStep
        Branch path that encloses ``position``.
    position : Position
        Position inside that branch.
    numbers : callable
        Returns the replacement number of one branch path and position; a
        missing number counts as zero.

    Returns
    -------
    bytes
        Every field type-tagged and length-prefixed, so distinct keys never
        share an encoding and the encoding never depends on ``hash`` or
        ``repr``.
    """
    buffer = bytearray()
    _write_decimal(buffer, _TAG_DERIVATION_VERSION, _DERIVATION_VERSION)
    enclosing: _BranchPath = ()
    for step in branch:
        buffer += _TAG_BRANCH_STEP
        if isinstance(step.branch_id, str):
            _write_text(buffer, _TAG_STRING_BRANCH, step.branch_id)
        else:
            _write_decimal(buffer, _TAG_INTEGER_BRANCH, step.branch_id)
        _write_position(buffer, step.parent, enclosing, numbers)
        enclosing = (*enclosing, step)
    _write_position(buffer, position, branch, numbers)
    return bytes(buffer)


def _stream_key(
    branch: _BranchPath,
    position: Position,
    numbers: _NumberSource,
) -> tuple[int, ...]:
    """Return the entropy-independent key words of one stream.

    Parameters
    ----------
    branch : tuple of _BranchStep
        Branch path that encloses ``position``.  An empty path names the run's
        own tree.
    position : Position
        Position inside that branch.
    numbers : callable
        Returns the replacement number of one branch path and position.  Every
        prefix number participates, so bumping an ancestor re-keys its
        descendants.

    Returns
    -------
    tuple of int
        Eight unsigned 32-bit words of the key digest.
    """
    digest = hashlib.blake2b(
        _canonical_bytes(branch, position, numbers),
        digest_size=_HASH_DIGEST_SIZE,
        person=_HASH_PERSON,
    ).digest()
    return tuple(
        int.from_bytes(digest[offset : offset + 4], "big")
        for offset in range(0, _HASH_DIGEST_SIZE, 4)
    )


def _derive_generator(
    entropy: _Seed, key_words: tuple[int, ...]
) -> np.random.Generator:
    """Return a generator seeded by a run entropy and a stream key.

    Two calls with the same arguments return separate generators in identical
    state, which is how streams share common random numbers.

    Parameters
    ----------
    entropy : int or tuple of int
        Root entropy of the run.
    key_words : tuple of int
        Spawn key of the stream.

    Returns
    -------
    numpy.random.Generator
        Generator in the initial state of the stream.
    """
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(entropy=entropy, spawn_key=key_words))
    )


def _explicit_generator(seed: object) -> np.random.Generator:
    """Return a generator that depends on an explicit seed only.

    Parameters
    ----------
    seed : object
        Explicit seed accepted by the shared seed rule.

    Returns
    -------
    numpy.random.Generator
        Generator in the initial state of the seed.

    Raises
    ------
    ConfigurationError
        If the seed is not accepted; the error carries the ``invalid_seed``
        code.
    """
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(_normalize_seed(seed)))
    )


def _external_seed(generator: np.random.Generator) -> int:
    """Draw one integer seed for a library that requires an integer state.

    Parameters
    ----------
    generator : numpy.random.Generator
        Generator to draw from.

    Returns
    -------
    int
        A value in ``[0, 2**32 - 1]``.
    """
    return int(generator.integers(0, _EXTERNAL_SEED_LIMIT))


def _invalid_seed(message: str) -> ConfigurationError:
    """Return the configuration error of an unusable seed."""
    return ConfigurationError(message, code=_INVALID_SEED)


def _seed_integer(value: numbers.Integral) -> int:
    """Return one integral seed as a plain non-negative Python integer."""
    try:
        integer = int(value)
    except (TypeError, ValueError) as error:
        raise _invalid_seed("A seed must be an integer") from error
    if integer < 0:
        raise _invalid_seed("A seed must not be negative")
    return integer


def _seed_element(value: object) -> int:
    """Return one element of a seed sequence as a plain non-negative integer."""
    if isinstance(value, (bool, np.bool_)):
        raise _invalid_seed("A seed element must not be a boolean")
    if not isinstance(value, numbers.Integral):
        raise _invalid_seed("A seed element must be an integer")
    return _seed_integer(value)


def _normalize_seed(value: object) -> _Seed:
    """Validate a seed and normalise it to plain Python integers.

    Parameters
    ----------
    value : object
        A non-negative integer of any integral type, or a non-empty list,
        tuple, or one-dimensional integer array of such integers.

    Returns
    -------
    int or tuple of int
        The normalised seed.

    Raises
    ------
    ConfigurationError
        If ``value`` is a boolean, a negative or non-integral value, an empty
        sequence, a multi-dimensional array, or any other object; the error
        carries the ``invalid_seed`` code.
    """
    if isinstance(value, (bool, np.bool_)):
        raise _invalid_seed("A seed must not be a boolean")
    if isinstance(value, numbers.Integral):
        return _seed_integer(value)
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise _invalid_seed("A seed array must be one-dimensional")
        if value.size == 0:
            raise _invalid_seed("A seed sequence must not be empty")
        return tuple(_seed_element(element) for element in value)
    if isinstance(value, (list, tuple)):
        if not value:
            raise _invalid_seed("A seed sequence must not be empty")
        return tuple(_seed_element(element) for element in value)
    raise _invalid_seed(
        "A seed must be a non-negative integer or a sequence of them, not "
        f"{type(value).__name__}"
    )


def _position_of(position: object) -> Position:
    """Return a stream position, which must be exactly a Position."""
    if type(position) is not Position:
        raise ConfigurationError(
            "A stream position must be a Position",
            code=_INVALID_STREAM_POSITION,
        )
    return position


def _derive_stream(
    entropy: _Seed,
    position: Position,
    seed: _Seed | None,
    numbers: Mapping[Position, int],
) -> np.random.Generator:
    """Return the initial generator of one table key."""
    if seed is not None:
        return _explicit_generator(seed)
    return _derive_generator(
        entropy,
        _stream_key(
            (),
            position,
            lambda branch, prefix: numbers.get(prefix, 0),
        ),
    )


def _check_explicit_seed(
    position: Position,
    seed: _Seed | None,
    seeds: Mapping[Position, _Seed],
    generators: Mapping[Position, np.random.Generator],
) -> None:
    """Refuse a request that adds, drops, or changes an explicit seed."""
    recorded = seeds.get(position)
    if seed is None:
        if recorded is not None:
            raise ConfigurationError(
                "An explicit seed changes only through a replacement",
                code=_EXPLICIT_SEED_CHANGED,
            )
        return
    if recorded is not None:
        if recorded != seed:
            raise ConfigurationError(
                "An explicit seed changes only through a replacement",
                code=_EXPLICIT_SEED_CHANGED,
            )
        return
    if position in generators:
        raise ConfigurationError(
            "A derived stream does not become an explicit one",
            code=_EXPLICIT_SEED_CHANGED,
        )


def _state_mismatch(message: str) -> ConfigurationError:
    """Return the configuration error of an unusable exported state."""
    return ConfigurationError(message, code=_STATE_MISMATCH)


def _seed_state(seed: _Seed) -> str | list[str]:
    """Return a seed as canonical decimal text an exported state can hold.

    A state is written as JSON, whose default integer conversion is limited in
    length, so a seed of any size travels as text.
    """
    if isinstance(seed, int):
        return _decimal(seed)
    return [_decimal(value) for value in seed]


def _integer_from_state(value: object) -> int:
    """Return a canonical decimal integer read from an exported state."""
    if not isinstance(value, str) or not value:
        raise _state_mismatch("An exported integer is not decimal text")
    try:
        parsed = _parse_decimal(value)
    except ValueError as error:
        raise _state_mismatch("An exported integer is not decimal text") from error
    if _decimal(parsed) != value:
        raise _state_mismatch("An exported integer is not canonical decimal text")
    return parsed


def _seed_from_state(value: object) -> _Seed:
    """Return a normalised seed read from exported decimal text."""
    try:
        if isinstance(value, str):
            return _normalize_seed(_integer_from_state(value))
        if isinstance(value, (list, tuple)):
            return _normalize_seed(tuple(_integer_from_state(item) for item in value))
    except ConfigurationError as error:
        raise _state_mismatch("An exported seed is not usable") from error
    raise _state_mismatch("An exported seed is not decimal text")


def _entropy_from_state(state: Mapping[str, Any]) -> _Seed:
    """Return the normalised entropy of an exported state."""
    if "entropy" not in state:
        raise _state_mismatch("An exported stream table has no usable entropy")
    return _seed_from_state(state["entropy"])


class _StreamEntry(NamedTuple):
    """One entry of an exported stream table."""

    position: Position
    number: int
    explicit_seed: _Seed | None
    state: Mapping[str, Any] | None


def _read_stream_entry(raw: object) -> _StreamEntry:
    """Return one exported stream entry as typed values."""
    if not isinstance(raw, Mapping):
        raise _state_mismatch("An exported stream entry must be a mapping")
    position_text = raw.get("position")
    if not isinstance(position_text, str):
        raise _state_mismatch("An exported stream position is not a position")
    try:
        position = Position.parse(position_text)
    except ValidationError as error:
        raise _state_mismatch(
            "An exported stream position is not a position"
        ) from error
    number = raw.get("number")
    if type(number) is not int or number < 0:
        raise _state_mismatch("An exported replacement number is not a counter")
    raw_seed = raw.get("explicit_seed")
    explicit_seed = None if raw_seed is None else _seed_from_state(raw_seed)
    state = raw.get("state")
    if state is not None and not isinstance(state, Mapping):
        raise _state_mismatch("An exported generator state must be a mapping")
    return _StreamEntry(
        position=position,
        number=number,
        explicit_seed=explicit_seed,
        state=state,
    )


class _Snapshot(NamedTuple):
    """The in-memory state of a stream table at one moment.

    Attributes
    ----------
    numbers : dict of Position to int
        Replacement numbers of the table.
    explicit_seeds : dict of Position to seed
        Explicit seeds of the table.
    generators : dict of Position to (Generator, state)
        Every held generator with its bit generator state at capture time.
    """

    numbers: dict[Position, int]
    explicit_seeds: dict[Position, _Seed]
    generators: dict[Position, tuple[np.random.Generator, Mapping[str, Any]]]


class _RandomStreams:
    """The random streams of one run.

    One instance belongs to one run.  It owns the run's entropy, the
    replacement numbers of its positions, the explicit seeds, and the
    generators created so far.

    Parameters
    ----------
    seed : int, sequence of int, or None
        Run seed accepted by the shared seed rule.  ``None`` draws fresh
        entropy from the operating system.

    Raises
    ------
    ConfigurationError
        If ``seed`` is not accepted by the shared seed rule; the error carries
        the ``invalid_seed`` code.

    Notes
    -----
    A replacement attempt is prepared by `stage` and finished exactly once with
    either `_StagedStreams.commit` or `_StagedStreams.discard`.  A discarded
    attempt rolls the table back to the moment `stage` was called: every held
    generator keeps its object and gets its recorded state back, and numbers
    and explicit seeds return to their earlier values.  A committed attempt
    keeps the draws made on existing generators and publishes the provisional
    generators of the replaced positions.

    While an attempt is open, a new stream that the attempt does not re-key
    cannot be created, and stream state cannot be exported.  A table belongs to
    one run and is driven from one thread; it is not thread-safe.

    The generators of a table do not support ``Generator.spawn``: the spawn
    lineage is not part of a stream state, so `export_state` refuses a table
    whose generators spawned children.  A spawn during a discarded attempt is
    not undone by the rollback.
    """

    def __init__(self, seed: _SeedInput | None = None) -> None:
        if seed is None:
            self._entropy: _Seed = _fresh_entropy()
        else:
            self._entropy = _normalize_seed(seed)
        self._numbers: dict[Position, int] = {}
        self._generators: dict[Position, np.random.Generator] = {}
        self._explicit_seeds: dict[Position, _Seed] = {}
        self._stage_open = False

    @property
    def entropy(self) -> _Seed:
        """Return the root entropy of the run."""
        return self._entropy

    @property
    def derivation_version(self) -> int:
        """Return the derivation version the table builds keys with."""
        return _DERIVATION_VERSION

    def stream(
        self,
        position: Position,
        *,
        explicit_seed: _SeedInput | None = None,
    ) -> np.random.Generator:
        """Return the stream of one position, creating it on first request.

        Parameters
        ----------
        position : Position
            Position of the stream.
        explicit_seed : int, sequence of int, or None, optional
            Seed accepted by the shared seed rule.  It replaces the derived
            stream with one that depends on the seed only.

        Returns
        -------
        numpy.random.Generator
            The generator of the position.  Later requests return the same
            object.

        Raises
        ------
        ConfigurationError
            If the key already has an explicit seed different from the
            requested one, if the request adds or drops an explicit seed of an
            existing key (``explicit_seed_changed``), or if the position is
            new while a replacement attempt is open
            (``random_streams_stage_open``).
        """
        key = _position_of(position)
        seed = None if explicit_seed is None else _normalize_seed(explicit_seed)
        generator = self._generators.get(key)
        if generator is None:
            self._require_available(
                "A new stream cannot be created while a replacement attempt is open"
            )
        _check_explicit_seed(key, seed, self._explicit_seeds, self._generators)
        if generator is None:
            generator = _derive_stream(self._entropy, key, seed, self._numbers)
            self._generators[key] = generator
            if seed is not None:
                self._explicit_seeds[key] = seed
        return generator

    def stage(self, replaced: Iterable[Position]) -> _StagedStreams:
        """Prepare a replacement attempt for the listed positions.

        Parameters
        ----------
        replaced : iterable of Position
            Positions that received a different instance.  Each listed position
            advances its replacement number by one in the staged view, and a
            position listed twice advances once.

        Returns
        -------
        _StagedStreams
            The staged view.  Finish it with ``commit()`` or ``discard()``.

        Raises
        ------
        ConfigurationError
            If another attempt is open (``random_streams_stage_open``), or if a
            position is not a Position (``invalid_stream_position``).
        """
        self._require_available(
            "A replacement attempt is already open on these streams"
        )
        self._stage_open = True
        snapshot: _Snapshot | None = None
        try:
            snapshot = self._capture()
            keys = tuple(_position_of(entry) for entry in replaced)
            bumped: dict[Position, int] = {}
            for key in keys:
                if key not in bumped:
                    bumped[key] = self._numbers.get(key, 0) + 1
            numbers = dict(self._numbers)
            numbers.update(bumped)
            return _StagedStreams(self, numbers, bumped, snapshot)
        except BaseException:
            self._stage_open = False
            if snapshot is not None:
                self._apply(snapshot)
            raise

    def _prepare_entering(
        self,
        entering: Iterable[Position],
        seeds: Mapping[Position, _Seed | None],
    ) -> tuple[dict[Position, int], dict[Position, np.random.Generator]]:
        """Derive the generators the entering positions are bound with.

        Each listed position advances its replacement number once in a local
        copy of the number table, and its generator is derived from that copy
        with every entering ancestor already advanced and the prepared seed.
        The table itself is unchanged, so a caller can hand the generator to
        user code before the commit point publishes and then register the same
        object with :meth:`_commit_entering`.

        Parameters
        ----------
        entering : iterable of Position
            Positions that receive a different component instance.
        seeds : mapping of Position to int, tuple of int, or None
            Normalized seed of every entering position; ``None`` is the
            derived default.

        Returns
        -------
        numbers : dict
            Replacement number of every entering position, as derived.
        generators : dict
            New generator of every entering position.
        """
        numbers = dict(self._numbers)
        generators: dict[Position, np.random.Generator] = {}
        for position in sorted(entering):
            numbers[position] = numbers.get(position, 0) + 1
            generators[position] = _derive_stream(
                self._entropy, position, seeds[position], numbers
            )
        return (
            {position: numbers[position] for position in generators},
            generators,
        )

    def _commit_entering(
        self,
        seeds: Mapping[Position, _Seed | None],
        numbers: Mapping[Position, int],
        generators: Mapping[Position, np.random.Generator],
    ) -> None:
        """Bind the prepared generators of the entering positions.

        The prepared generators name the positions to commit.  A default seed
        removes an explicit seed of the position; positions without a prepared
        generator keep theirs.  The numbers and generators come from
        :meth:`_prepare_entering`, so a draw a transition made on a prepared
        generator is kept.
        """
        for position in sorted(generators):
            self._numbers[position] = numbers[position]
            self._generators[position] = generators[position]
            seed = seeds[position]
            if seed is None:
                self._explicit_seeds.pop(position, None)
            else:
                self._explicit_seeds[position] = seed

    def export_state(self) -> dict[str, Any]:
        """Return the table as Python primitives.

        Returns
        -------
        dict
            Derivation version, entropy, and one entry per stream with its
            position, replacement number, explicit seed, and generator state.
            Entries are sorted by their canonical key bytes.  Entropy and seeds
            are canonical decimal text so that the state survives JSON
            unchanged at any magnitude.

        Raises
        ------
        ConfigurationError
            If an attempt is open (``random_streams_stage_open``) or a held
            generator spawned child streams (``random_stream_spawned``).
        """
        self._require_available("A replacement attempt is open on these streams")
        for generator in self._generators.values():
            seed_seq = cast(Any, generator.bit_generator.seed_seq)
            if seed_seq.n_children_spawned > 0:
                raise ConfigurationError(
                    "A stream that spawned children cannot be exported",
                    code=_STREAM_SPAWNED,
                )
        streams: list[dict[str, Any]] = []
        for position in self._ordered_positions():
            generator = self._generators.get(position)
            seed = self._explicit_seeds.get(position)
            streams.append(
                {
                    "position": str(position),
                    "number": self._numbers.get(position, 0),
                    "explicit_seed": None if seed is None else _seed_state(seed),
                    "state": (
                        None if generator is None else generator.bit_generator.state
                    ),
                }
            )
        return {
            "derivation_version": _DERIVATION_VERSION,
            "entropy": _seed_state(self._entropy),
            "streams": streams,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> _RandomStreams:
        """Build a new table from an exported state.

        Parameters
        ----------
        state : mapping
            A state returned by `export_state`.

        Returns
        -------
        _RandomStreams
            A table with the exported entropy and streams.

        Raises
        ------
        ConfigurationError
            If the state has no supported derivation version
            (``unsupported_derivation_version``) or an entry is not readable
            (``random_streams_state_mismatch``).
        """
        if state.get("derivation_version") != _DERIVATION_VERSION:
            raise ConfigurationError(
                "An exported stream table has an unsupported derivation version",
                code=_UNSUPPORTED_DERIVATION_VERSION,
            )
        table = cls(seed=_entropy_from_state(state))
        raw_streams = state.get("streams")
        if not isinstance(raw_streams, (list, tuple)):
            raise _state_mismatch("An exported stream table has no stream entries")
        entries = tuple(_read_stream_entry(raw) for raw in raw_streams)
        table._numbers = {
            entry.position: entry.number for entry in entries if entry.number
        }
        table._explicit_seeds = {
            entry.position: entry.explicit_seed
            for entry in entries
            if entry.explicit_seed is not None
        }
        for entry in entries:
            if entry.state is None:
                continue
            seed = table._explicit_seeds.get(entry.position)
            generator = _derive_stream(
                table._entropy, entry.position, seed, table._numbers
            )
            generator.bit_generator.state = entry.state
            table._generators[entry.position] = generator
        return table

    def record(self) -> dict[str, Any]:
        """Return the stream identity of the run for results and reports.

        Returns
        -------
        dict
            Entropy, derivation version, and the explicit seeds with their
            position.  Entropy and seeds are native integers or tuples, so the
            recorded entropy can seed a new table directly.
        """
        return {
            "entropy": self._entropy,
            "derivation_version": _DERIVATION_VERSION,
            "explicit_seeds": [
                {
                    "position": str(position),
                    "seed": self._explicit_seeds[position],
                }
                for position in self._ordered_positions(self._explicit_seeds)
            ],
        }

    def snapshot(self) -> _Snapshot:
        """Return the current stream state for a later `restore`.

        Returns
        -------
        _Snapshot
            Replacement numbers, explicit seeds, and the generator object and
            state of every stream the table holds.

        Raises
        ------
        ConfigurationError
            If a replacement attempt is open (``random_streams_stage_open``).
        """
        self._require_available("A replacement attempt is open on these streams")
        return self._capture()

    def restore(self, snapshot: _Snapshot) -> None:
        """Put the table back into a state `snapshot` returned.

        Every generator the table held keeps its object and gets its recorded
        state back, and a stream created after the snapshot is detached.

        Parameters
        ----------
        snapshot : _Snapshot
            State returned by `snapshot`.

        Raises
        ------
        ConfigurationError
            If a replacement attempt is open (``random_streams_stage_open``).
        """
        self._require_available("A replacement attempt is open on these streams")
        self._apply(snapshot)

    def _require_available(self, message: str) -> None:
        """Refuse an operation that needs the table outside a replacement attempt."""
        if self._stage_open:
            raise ConfigurationError(message, code=_STAGE_OPEN)

    def _ordered_positions(
        self, positions: Iterable[Position] | None = None
    ) -> list[Position]:
        """Return table positions in text order, which `Position.parse` round-trips."""
        selected = (
            set(self._numbers) | set(self._generators) | set(self._explicit_seeds)
            if positions is None
            else set(positions)
        )
        return sorted(selected, key=str)

    def _capture(self) -> _Snapshot:
        """Return the in-memory state of the table for a later rollback."""
        return _Snapshot(
            numbers=dict(self._numbers),
            explicit_seeds=dict(self._explicit_seeds),
            generators={
                position: (generator, generator.bit_generator.state)
                for position, generator in self._generators.items()
            },
        )

    def _apply(self, snapshot: _Snapshot) -> None:
        """Restore a captured state, keeping the same generator objects."""
        self._numbers = dict(snapshot.numbers)
        self._explicit_seeds = dict(snapshot.explicit_seeds)
        self._generators = {}
        for position, (generator, state) in snapshot.generators.items():
            generator.bit_generator.state = state
            self._generators[position] = generator


class _StagedStreams:
    """A replacement attempt prepared on one stream table.

    The attempt fixes the positions it re-keys and their replacement numbers
    when it is built, and it creates the provisional generator of a position
    when that position is first requested.  `commit` publishes the numbers and
    the provisional generators; `discard` drops them and rolls the table back to
    the snapshot taken when the attempt started.  Either finish may be called
    once.
    """

    def __init__(
        self,
        table: _RandomStreams,
        numbers: dict[Position, int],
        bumped: dict[Position, int],
        snapshot: _Snapshot,
    ) -> None:
        self._table = table
        self._numbers = numbers
        self._bumped = bumped
        self._snapshot = snapshot
        self._generators: dict[Position, np.random.Generator] = {}
        self._explicit_seeds: dict[Position, _Seed] = {}
        self._closed = False

    def stream(
        self,
        position: Position,
        *,
        explicit_seed: _SeedInput | None = None,
    ) -> np.random.Generator:
        """Return the provisional or the existing stream of one position.

        Parameters
        ----------
        position : Position
            Position of the stream.
        explicit_seed : int, sequence of int, or None, optional
            Seed of a provisional stream accepted by the shared seed rule.  A
            replacement re-keys the position, so the staged view accepts a seed
            that differs from the table's.

        Returns
        -------
        numpy.random.Generator
            A fresh provisional generator when the position is re-keyed by the
            attempt, and the table's generator otherwise.

        Raises
        ------
        ConfigurationError
            If the attempt is finished (``random_streams_stage_closed``), if
            the position is new and not re-keyed by the attempt, which the
            table refuses with ``random_streams_stage_open``, or if the
            provisional stream already has another explicit seed
            (``explicit_seed_changed``).
        """
        self._require_open()
        key = _position_of(position)
        seed = None if explicit_seed is None else _normalize_seed(explicit_seed)
        if not self.rekeys(key):
            return self._table.stream(position, explicit_seed=explicit_seed)
        _check_explicit_seed(key, seed, self._explicit_seeds, self._generators)
        generator = self._generators.get(key)
        if generator is None:
            generator = _derive_stream(self._table.entropy, key, seed, self._numbers)
            self._generators[key] = generator
            if seed is not None:
                self._explicit_seeds[key] = seed
        return generator

    def rekeys(self, position: Position) -> bool:
        """Return whether the attempt re-keys one position."""
        return any(prefix in self._bumped for prefix in _prefixes(position))

    def commit(self) -> None:
        """Publish the candidate numbers and the provisional generators."""
        self._require_open()
        self._closed = True
        table = self._table
        table._stage_open = False
        table._numbers = dict(self._numbers)
        affected = {
            position
            for position in (
                set(table._generators)
                | set(table._explicit_seeds)
                | set(self._generators)
            )
            if self.rekeys(position)
        }
        for position in affected:
            generator = self._generators.get(position)
            if generator is None:
                table._generators.pop(position, None)
                table._explicit_seeds.pop(position, None)
            else:
                table._generators[position] = generator
                seed = self._explicit_seeds.get(position)
                if seed is None:
                    table._explicit_seeds.pop(position, None)
                else:
                    table._explicit_seeds[position] = seed
        self._generators = {}
        self._explicit_seeds = {}

    def discard(self) -> None:
        """Drop the attempt and roll the table back to the captured state.

        Every generator the table held before the attempt keeps its object and
        gets its captured state back; numbers and explicit seeds return to
        their captured values, and streams created during the attempt are
        detached.
        """
        self._require_open()
        self._closed = True
        self._table._stage_open = False
        self._table._apply(self._snapshot)
        self._generators = {}
        self._explicit_seeds = {}

    def _require_open(self) -> None:
        """Refuse to use a finished attempt."""
        if self._closed:
            raise ConfigurationError(
                "A replacement attempt was already finished",
                code=_STAGE_CLOSED,
            )
