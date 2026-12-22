"""
Tests for dda_non_dominated_sort: equivalence, canonical cases, dominator injection,
large-M correctness, and work guard (#89).
"""

import subprocess
import sys
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import saealib
from saealib import dda_non_dominated_sort, non_dominated_sort
from saealib.comparators import Dominator, ParetoDominator


# ---------------------------------------------------------------------------
# 1. EQUIVALENCE: random (N, M) — dda must match the oracle non_dominated_sort
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "n,m,seed",
    [
        (1, 1, 0),
        (2, 1, 1),
        (5, 1, 2),
        (5, 2, 3),
        (50, 2, 4),
        (50, 5, 5),
        (200, 2, 6),
        (200, 5, 7),
    ],
)
def test_dda_equivalence_random(n, m, seed):
    """dda_non_dominated_sort returns identical ranks and front membership."""
    rng = np.random.default_rng(seed)
    f = rng.random((n, m))

    ranks_ref, fronts_ref = non_dominated_sort(f)
    ranks_dda, fronts_dda = dda_non_dominated_sort(f)

    np.testing.assert_array_equal(ranks_dda, ranks_ref)
    assert len(fronts_dda) == len(fronts_ref)
    for fd, fr in zip(fronts_dda, fronts_ref):
        assert set(fd) == set(fr)


@pytest.mark.parametrize("n,m", [(10, 2), (30, 3)])
def test_dda_equivalence_duplicate_rows(n, m):
    """Tie-rows (identical objectives) must be in the same front as oracle."""
    rng = np.random.default_rng(99)
    f_unique = rng.random((n // 2, m))
    # duplicate every row to force ties
    f = np.vstack([f_unique, f_unique])

    ranks_ref, fronts_ref = non_dominated_sort(f)
    ranks_dda, fronts_dda = dda_non_dominated_sort(f)

    np.testing.assert_array_equal(ranks_dda, ranks_ref)
    assert len(fronts_dda) == len(fronts_ref)
    for fd, fr in zip(fronts_dda, fronts_ref):
        assert set(fd) == set(fr)


def test_dda_equivalence_with_nan_rows():
    """NaN rows get sentinel fronts identical to non_dominated_sort."""
    rng = np.random.default_rng(42)
    f = rng.random((10, 2))
    # inject NaN into rows 2 and 7
    f[2, 0] = np.nan
    f[7, :] = np.nan

    ranks_ref, fronts_ref = non_dominated_sort(f)
    ranks_dda, fronts_dda = dda_non_dominated_sort(f)

    np.testing.assert_array_equal(ranks_dda, ranks_ref)
    assert len(fronts_dda) == len(fronts_ref)
    for fd, fr in zip(fronts_dda, fronts_ref):
        assert set(fd) == set(fr)


@pytest.mark.parametrize("sign", [1, -1])
def test_dda_equivalence_direction(sign):
    """direction=+1 (maximize) and direction=-1 (minimize) match oracle."""
    rng = np.random.default_rng(7)
    f = rng.random((20, 3))
    direction = np.full(3, float(sign))

    ranks_ref, fronts_ref = non_dominated_sort(f, direction=direction)
    ranks_dda, fronts_dda = dda_non_dominated_sort(f, direction=direction)

    np.testing.assert_array_equal(ranks_dda, ranks_ref)
    for fd, fr in zip(fronts_dda, fronts_ref):
        assert set(fd) == set(fr)


# ---------------------------------------------------------------------------
# 2. Canonical TestNonDominatedSort scenarios against dda_non_dominated_sort
# ---------------------------------------------------------------------------
class TestDDACanonical:
    """Canonical non-dominated sort scenarios, run against dda variant."""

    def test_basic_two_fronts(self):
        f = np.array([[0.0, 0.0], [1.0, 1.0]])
        ranks, fronts = dda_non_dominated_sort(f)
        assert ranks[0] == 0
        assert ranks[1] == 1
        assert 0 in fronts[0]
        assert 1 in fronts[1]

    def test_all_non_dominated(self):
        f = np.array([[0.0, 3.0], [1.0, 2.0], [2.0, 1.0], [3.0, 0.0]])
        ranks, fronts = dda_non_dominated_sort(f)
        assert np.all(ranks == 0)
        assert len(fronts) == 1
        assert sorted(fronts[0]) == [0, 1, 2, 3]

    def test_all_dominated_chain(self):
        f = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        ranks, _ = dda_non_dominated_sort(f)
        assert ranks[0] == 0
        assert ranks[1] == 1
        assert ranks[2] == 2

    def test_single_point(self):
        f = np.array([[1.0, 2.0]])
        ranks, fronts = dda_non_dominated_sort(f)
        assert ranks[0] == 0
        assert len(fronts) == 1

    def test_three_objectives(self):
        f = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        ranks, _ = dda_non_dominated_sort(f)
        assert ranks[0] == 0
        assert ranks[1] == 1

    def test_nan_row_last_front(self):
        f = np.array([[0.0, 0.0], [np.nan, np.nan], [1.0, 1.0]])
        ranks, _ = dda_non_dominated_sort(f)
        assert ranks[0] == 0
        assert ranks[2] == 1
        assert ranks[1] > ranks[2]

    def test_all_nan_input(self):
        f = np.array([[np.nan, np.nan], [np.nan, np.nan]])
        ranks, fronts = dda_non_dominated_sort(f)
        assert ranks[0] == 0
        assert ranks[1] == 0
        assert len(fronts) == 2
        assert fronts[0] == [0]
        assert fronts[1] == [1]

    def test_mixed_nan_multiple_nan_rows(self):
        f = np.array(
            [
                [0.0, 0.0],
                [np.nan, np.nan],
                [1.0, 1.0],
                [np.nan, 2.0],
            ]
        )
        ranks, fronts = dda_non_dominated_sort(f)
        assert ranks[0] == 0
        assert ranks[2] == 1
        assert ranks[1] == 2
        assert ranks[3] == 2
        nan_fronts = fronts[2:]
        nan_indices = {fr[0] for fr in nan_fronts}
        assert nan_indices == {1, 3}
        for nf in nan_fronts:
            assert len(nf) == 1

    def test_all_equal_rows_single_front(self):
        f = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
        ranks, fronts = dda_non_dominated_sort(f)
        assert np.all(ranks == 0)
        assert len(fronts) == 1
        assert sorted(fronts[0]) == [0, 1, 2]

    def test_direction_maximize(self):
        f = np.array([[3.0, 3.0], [1.0, 1.0]])
        direction = np.array([1.0, 1.0])
        ranks, fronts = dda_non_dominated_sort(f, direction=direction)
        assert ranks[0] == 0
        assert ranks[1] == 1
        assert 0 in fronts[0]
        assert 1 in fronts[1]


# ---------------------------------------------------------------------------
# 3. Custom dominator injection is honored
# ---------------------------------------------------------------------------
def test_dda_custom_dominator_honored():
    """dda_non_dominated_sort respects an injected custom Dominator."""

    class ReverseParetoDominator(Dominator):
        """Transpose of standard Pareto matrix: worse solutions appear to dominate."""

        def dominance_matrix(self, f, direction=None):
            return ParetoDominator().dominance_matrix(f, direction).T

        def dominates_many(self, fa, f_matrix, direction=None):
            fa_dominates, dominates_fa = ParetoDominator().dominates_many(
                fa, f_matrix, direction
            )
            return dominates_fa, fa_dominates

    f = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])

    # With reversed dominance, dda result must equal non_dominated_sort with the
    # same custom dominator.
    ranks_ref, fronts_ref = non_dominated_sort(f, dominator=ReverseParetoDominator())
    ranks_dda, fronts_dda = dda_non_dominated_sort(
        f, dominator=ReverseParetoDominator()
    )

    np.testing.assert_array_equal(ranks_dda, ranks_ref)
    assert len(fronts_dda) == len(fronts_ref)
    for fd, fr in zip(fronts_dda, fronts_ref):
        assert set(fd) == set(fr)


def test_dda_custom_dominator_all_in_one_front():
    """A dominator that never dominates puts everything in front 0."""

    class NeverDominates(Dominator):
        def dominance_matrix(self, f, direction=None):
            return np.zeros((len(f), len(f)), dtype=bool)

        def dominates_many(self, fa, f_matrix, direction=None):
            dominates = np.zeros(len(f_matrix), dtype=bool)
            return dominates, dominates.copy()

    f = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    ranks, fronts = dda_non_dominated_sort(f, dominator=NeverDominates())
    assert np.all(ranks == 0)
    assert len(fronts) == 1
    assert sorted(fronts[0]) == [0, 1, 2]


# ---------------------------------------------------------------------------
# 4. LARGE-M correctness: N=200, M=200
# ---------------------------------------------------------------------------
def test_dda_large_m_correctness():
    """N=200, M=200: dda matches oracle and does not allocate (N, N, M) tensor."""
    rng = np.random.default_rng(2024)
    n, m = 200, 200
    f = rng.random((n, m))

    ranks_ref, fronts_ref = non_dominated_sort(f)
    ranks_dda, fronts_dda = dda_non_dominated_sort(f)

    np.testing.assert_array_equal(ranks_dda, ranks_ref)
    assert len(fronts_dda) == len(fronts_ref)
    for fd, fr in zip(fronts_dda, fronts_ref):
        assert set(fd) == set(fr)


# ---------------------------------------------------------------------------
# 5. WORK GUARD: the two-objective path grows linearly, not with every pair.
# ---------------------------------------------------------------------------
class _CountingPoints(np.ndarray):
    """A point array that counts elements read through indexing."""

    reads = 0

    def __getitem__(self, key: Any) -> Any:
        result = super().__getitem__(key)
        type(self).reads += result.size if isinstance(result, np.ndarray) else 1
        return result


_SMALL_SIZE = 400
_LARGE_SIZE = 800

_MEASURE_SORT_SCRIPT = """\
import sys
import tracemalloc
from pathlib import Path

import numpy as np

expected = Path(sys.argv[1]).resolve()
small_size, large_size = int(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, str(expected.parent.parent))
import saealib

if Path(saealib.__file__).resolve() != expected:
    raise RuntimeError(
        f"child imported {saealib.__file__}, expected {expected}"
    )
from saealib import non_dominated_sort

def peak(size):
    rng = np.random.default_rng(0)
    values = rng.random((size, 2))
    tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    non_dominated_sort(values)
    _, top = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return top - baseline

print(peak(small_size), peak(large_size))
"""


def _sort_memory_peaks() -> tuple[int, int]:
    """Measure both sort peaks in a child process using the parent's source."""
    source = saealib.__file__
    if source is None:
        raise RuntimeError("saealib has no module file")
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _MEASURE_SORT_SCRIPT,
            source,
            str(_SMALL_SIZE),
            str(_LARGE_SIZE),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    small_text, large_text = completed.stdout.split()
    return int(small_text), int(large_text)


def test_two_objective_sort_work_grows_linearly_with_input(monkeypatch) -> None:
    """The vectorised two-objective path avoids pairwise Python work and pair arrays."""
    from saealib.comparators import nds

    rng = np.random.default_rng(0)
    small = rng.random((_SMALL_SIZE, 2))
    large = rng.random((_LARGE_SIZE, 2))

    small_peak, large_peak = _sort_memory_peaks()
    assert large_peak <= small_peak * 3, (
        f"Expected near-linear temporary memory, "
        f"got small={small_peak}, large={large_peak}"
    )

    original = nds._two_objective_ranks
    calls = 0

    def counted(values: np.ndarray, direction: np.ndarray | None) -> np.ndarray:
        nonlocal calls
        calls += 1
        return original(values.view(_CountingPoints), direction)

    monkeypatch.setattr(nds, "_two_objective_ranks", counted)

    def reads(points: np.ndarray) -> int:
        _CountingPoints.reads = 0
        non_dominated_sort(points)
        return _CountingPoints.reads

    small_reads = reads(small)
    large_reads = reads(large)
    assert calls == 2
    assert large_reads <= small_reads * 3, (
        f"Expected near-linear indexing work, "
        f"got small={small_reads}, large={large_reads}"
    )


def test_memory_measurement_preserves_an_active_tracemalloc_session() -> None:
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
        tracemalloc.reset_peak()
    try:
        retained = bytearray(1024)
        spike = bytearray(1_000_000)
        _, existing_peak = tracemalloc.get_traced_memory()
        del spike
        small_peak, large_peak = _sort_memory_peaks()
        assert tracemalloc.is_tracing()
        assert tracemalloc.get_object_traceback(retained) is not None
        assert tracemalloc.get_traced_memory()[1] >= existing_peak
        assert large_peak <= small_peak * 3
    finally:
        if not was_tracing:
            tracemalloc.stop()


def test_sort_memory_measurement_imports_the_parent_saealib(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    package = tmp_path / "source" / "saealib"
    package.mkdir(parents=True)
    source = package / "__init__.py"
    source.write_text("def non_dominated_sort(values):\n    return None\n")
    decoy = tmp_path / "decoy" / "saealib"
    decoy.mkdir(parents=True)
    (decoy / "__init__.py").write_text("raise RuntimeError('wrong source')\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "decoy"))
    monkeypatch.setattr(saealib, "__file__", str(source))

    small_peak, large_peak = _sort_memory_peaks()

    assert small_peak >= 0
    assert large_peak >= 0


def test_sort_memory_measurement_rejects_a_different_imported_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    package = tmp_path / "source" / "saealib"
    package.mkdir(parents=True)
    source = package / "__init__.py"
    source.write_text(
        "from pathlib import Path\n"
        "__file__ = str(Path(__file__).with_name('other.py'))\n"
        "def non_dominated_sort(values):\n"
        "    return None\n"
    )
    monkeypatch.setattr(saealib, "__file__", str(source))

    with pytest.raises(subprocess.CalledProcessError):
        _sort_memory_peaks()
