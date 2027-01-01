from __future__ import annotations

from typing import Protocol

import numpy as np

from saealib._public_module import _publish_public_module
from saealib.comparator.dominator import (
    Dominator,
    Pareto,
)


def non_dominated_sort(
    f: np.ndarray,
    direction: np.ndarray | None = None,
    *,
    dominator: Dominator | None = None,
) -> tuple[np.ndarray, list[list[int]]]:
    """
    Non-dominated sorting via a vectorized dominance matrix.

    Implements the fast-nondominated-sort front-peeling scheme of Deb et
    al. (2002): each individual's domination count is
    decremented as its dominators are peeled off, front by front. This
    implementation replaces the original Python double loop with a NumPy
    dominance matrix accumulated one objective at a time.

    Time is O(MN^2), but the pairwise dominance relations are computed with a
    NumPy dominance matrix accumulated one objective at a time (peak memory
    O(N^2), no (N, N, M) tensor), replacing the original Python double loop.

    Each NaN row forms its own sentinel front in ``fronts`` after the real
    fronts, while all NaN rows share the sentinel rank in ``ranks``.

    Parameters
    ----------
    f : np.ndarray
        Objective matrix. shape: (n, n_obj)
    direction : np.ndarray or None
        Per-objective optimization direction: +1 = maximize, -1 = minimize.
        None defaults to minimization for all objectives.
    dominator : Dominator or None
        Dominance predicate to use.  ``None`` defaults to
        ``Pareto`` (standard Pareto dominance).

    Returns
    -------
    ranks : np.ndarray shape (n,)
        Pareto front index for each individual (0 = first/best front).
    fronts : list[list[int]]
        fronts[i] contains the local indices of individuals in front i.

    References
    ----------
    :cite:`deb2002nsga2`: Deb, K., Pratap, A., Agarwal, S., & Meyarivan,
    T. (2002). A fast and elitist multiobjective genetic algorithm:
    NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2),
    182-197.
    """
    use_default_pareto = dominator is None
    _dom = dominator if dominator is not None else Pareto()

    n = len(f)
    nan_mask = np.any(np.isnan(f), axis=1)
    valid = np.where(~nan_mask)[0]

    ranks = np.full(n, -1, int)
    fronts: list[list[int]] = []

    if len(valid) > 0:
        # Feed only direction-untransformed valid rows to the dominator; the
        # dominator is responsible for applying the direction transform.
        g = np.asarray(f[valid], dtype=float)

        if use_default_pareto and g.shape[1] == 2:
            local_ranks = _two_objective_ranks(g, direction)
            ranks[valid] = local_ranks
            for rank in range(int(local_ranks.max()) + 1):
                fronts.append(valid[local_ranks == rank].tolist())
            last_rank = len(fronts)
            for i in np.where(nan_mask)[0]:
                ranks[i] = last_rank
                fronts.append([int(i)])
            return ranks, fronts

        # Build the full dominance matrix for valid individuals.
        dom = _dom.dominance_matrix(g, direction)

        # Front-peel: iteratively collect individuals with zero dominators.
        dominated_by_count = dom.sum(axis=0)  # (k,) — how many dominate each row
        remaining = np.ones(len(valid), dtype=bool)
        k = 0
        while remaining.any():
            # Local indices (within valid) of the current front.
            front_local = np.where(remaining & (dominated_by_count == 0))[0]
            # Map back to global indices.
            front_global = valid[front_local].tolist()
            ranks[valid[front_local]] = k
            fronts.append(front_global)
            # Remove this front and decrement counts for individuals they dominated.
            remaining[front_local] = False
            dominated_by_count -= dom[front_local].sum(axis=0)
            k += 1

    # Push NaN individuals to a final sentinel front (one per NaN row).
    last_rank = len(fronts)
    for i in np.where(nan_mask)[0]:
        ranks[i] = last_rank
        fronts.append([int(i)])

    return ranks, fronts


def _two_objective_ranks(f: np.ndarray, direction: np.ndarray | None) -> np.ndarray:
    values = f if direction is None else f * (-np.asarray(direction))
    order = np.lexsort((values[:, 1], values[:, 0]))
    second = values[order, 1]
    coords = np.unique(second)
    coord_index = {value: index for index, value in enumerate(coords, 1)}
    tree = np.zeros(len(coords) + 1, dtype=int)

    def query(index: int) -> int:
        result = 0
        while index:
            result = max(result, int(tree[index]))
            index -= index & -index
        return result

    def update(index: int, value: int) -> None:
        while index < len(tree):
            tree[index] = max(tree[index], value)
            index += index & -index

    local_ranks = np.empty(len(f), dtype=int)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and (
            values[order[start], 0] == values[order[stop], 0]
            and values[order[start], 1] == values[order[stop], 1]
        ):
            stop += 1
        index = coord_index[second[start]]
        rank = 1 + query(index)
        for position in range(start, stop):
            local_ranks[order[position]] = rank - 1
        update(index, rank)
        start = stop
    return local_ranks


def dda_non_dominated_sort(
    f: np.ndarray,
    direction: np.ndarray | None = None,
    *,
    dominator: Dominator | None = None,
) -> tuple[np.ndarray, list[list[int]]]:
    """
    Non-dominated sorting via the Dominance-Degree Approach (DDA-ENS).

    Zhou et al. (2017) introduced the dominance degree matrix; Mishra &
    Senwar (2020) proposed the DDA-ENS front-assignment scheme used here.

    Produces **identical** ``(ranks, fronts)`` to :func:`non_dominated_sort`
    and satisfies the :class:`NonDominatedSorter` Protocol.  It is intended
    as a scalable drop-in for large *N* and/or large *M* (M > 100).

    The dominance relation is computed once as an *NxN* boolean matrix
    (peak memory O(N^2), **independent of M**; no (N, N, M) tensor is ever
    allocated).  Front assignment then follows the DDA-ENS scheme: solutions
    are ordered by ascending dominance-in-degree (number of solutions that
    dominate them), so that a solution's dominators are always processed
    before the solution itself.  Each solution is assigned to the first
    existing front whose members do **not** dominate it, creating a new
    front when necessary.

    NaN handling is identical to :func:`non_dominated_sort`: rows that
    contain any NaN value are excluded from the dominance computation and
    appended afterwards as individual sentinel fronts at rank
    ``len(real_fronts)``.

    Parameters
    ----------
    f : np.ndarray
        Objective matrix.  shape: (n, n_obj)
    direction : np.ndarray or None
        Per-objective optimization direction: +1 = maximize, -1 = minimize.
        ``None`` defaults to minimization for all objectives.
    dominator : Dominator or None
        Dominance predicate to use.  ``None`` defaults to
        ``Pareto`` (standard Pareto dominance).

    Returns
    -------
    ranks : np.ndarray
        Pareto front index for each individual (0 = first/best front).
        shape: (n,), dtype int.
    fronts : list[list[int]]
        ``fronts[i]`` contains the global indices of individuals in front i.
    """
    _dom = dominator if dominator is not None else Pareto()

    n = len(f)
    nan_mask = np.any(np.isnan(f), axis=1)
    valid = np.where(~nan_mask)[0]

    ranks = np.full(n, -1, int)
    fronts: list[list[int]] = []

    if len(valid) > 0:
        g = f[valid].astype(float)
        k = len(valid)

        # Build dominance matrix once: D[i, j] = True means valid[i] dominates valid[j].
        # Memory O(N²), no (N, N, M) tensor.
        dom_mat = _dom.dominance_matrix(g, direction)

        # in_degree[i] = number of solutions that dominate solution i (locally).
        in_degree = dom_mat.sum(axis=0)  # (k,)

        # Process solutions in ascending in-degree order so that dominators of
        # a solution are always assigned to a front before the solution itself.
        # This guarantees each solution can be placed in the correct front in a
        # single pass.
        order = np.argsort(in_degree, kind="stable")

        # front_members[r] = list of local indices assigned to front r.
        front_members: list[list[int]] = []

        local_ranks = np.full(k, -1, int)

        for i in order:
            assigned = False
            # Scan fronts in increasing rank order; assign to the first front
            # where no current member dominates solution i.
            for r, members in enumerate(front_members):
                # dom_mat[m, i] is True if member m dominates solution i.
                dominated = any(dom_mat[m, i] for m in members)
                if not dominated:
                    front_members[r].append(i)
                    local_ranks[i] = r
                    assigned = True
                    break
            if not assigned:
                # No existing front is safe; open a new one.
                local_ranks[i] = len(front_members)
                front_members.append([i])

        # Map local indices back to global indices and build output.
        for members in front_members:
            global_members = valid[members].tolist()
            fronts.append(global_members)
            ranks[valid[members]] = local_ranks[members]

    # Append NaN individuals as individual sentinel fronts (same contract as
    # non_dominated_sort: each NaN row gets rank = len(real_fronts)).
    last_rank = len(fronts)
    for i in np.where(nan_mask)[0]:
        ranks[i] = last_rank
        fronts.append([int(i)])

    return ranks, fronts


class NonDominatedSorter(Protocol):
    """
    Protocol for non-dominated sorting callables.

    Any callable that accepts an objective matrix ``f``, an optional
    per-objective direction array, and an optional ``dominator`` keyword
    argument and returns ``(ranks, fronts)`` satisfies this protocol.
    The free function ``non_dominated_sort`` is the default implementation.

    Parameters
    ----------
    f : np.ndarray
        Objective matrix.  shape: (n, n_obj)
    direction : np.ndarray or None
        Per-objective optimization direction: +1 = maximize, -1 = minimize.
        ``None`` defaults to minimization for all objectives.
    dominator : Dominator or None
        Dominance predicate to use.  ``None`` defaults to
        ``Pareto``.

    Returns
    -------
    ranks : np.ndarray
        Pareto front index for each individual (0 = first/best front).
        shape: (n,)
    fronts : list[list[int]]
        ``fronts[i]`` contains the local indices of individuals in front i.
    """

    def __call__(
        self,
        f: np.ndarray,
        direction: np.ndarray | None = None,
        *,
        dominator: Dominator | None = None,
    ) -> tuple[np.ndarray, list[list[int]]]:
        """Sort individuals into non-dominated fronts."""
        ...


def crowding_distance(f_front: np.ndarray) -> np.ndarray:
    """
    Compute crowding distance for a single Pareto front (NSGA-II).

    Boundary solutions (minimum and maximum per objective) are assigned
    infinite crowding distance; other solutions are assigned the sum,
    over each objective, of the normalized distance between their two
    neighbors once sorted by that objective.

    Parameters
    ----------
    f_front : np.ndarray
        Objective values of individuals in the front. shape: (n, n_obj)

    Returns
    -------
    np.ndarray
        Crowding distances. shape: (n,)

    References
    ----------
    :cite:`deb2002nsga2`: Deb, K., Pratap, A., Agarwal, S., & Meyarivan,
    T. (2002). A fast and elitist multiobjective genetic algorithm:
    NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2),
    182-197.
    """
    n, m = f_front.shape
    cd = np.zeros(n)
    if n <= 2:
        cd[:] = np.inf
        return cd
    for obj in range(m):
        order = np.argsort(f_front[:, obj])
        cd[order[0]] = np.inf
        cd[order[-1]] = np.inf
        f_range = f_front[order[-1], obj] - f_front[order[0], obj]
        if not np.isfinite(f_range) or f_range < 1e-12:
            continue
        for k in range(1, n - 1):
            cd[order[k]] += (
                f_front[order[k + 1], obj] - f_front[order[k - 1], obj]
            ) / f_range
    return cd


def crowding_distance_all_fronts(
    f: np.ndarray,
    fronts: list[list[int]],
) -> np.ndarray:
    """
    Compute crowding distance for all fronts.

    Parameters
    ----------
    f : np.ndarray
        Objective matrix. shape: (n, n_obj)
    fronts : list[list[int]]
        Output of non_dominated_sort: fronts[i] = local indices in front i.

    Returns
    -------
    np.ndarray
        Crowding distances for all individuals. shape: (n,)
    """
    cd = np.zeros(len(f))
    for front in fronts:
        if not front:
            continue
        idx = np.array(front)
        cd[idx] = crowding_distance(f[idx])
    return cd


def _distances(f: np.ndarray) -> np.ndarray:
    """Return pairwise distances, infinite from a row with a non-finite value."""
    with np.errstate(invalid="ignore", over="ignore"):
        diff = f[:, None, :] - f[None, :, :]
        dist = np.sqrt((diff**2).sum(axis=2))
    dist[np.isnan(dist)] = np.inf
    return dist


def spea2_fitness(
    f: np.ndarray,
    direction: np.ndarray | None = None,
    dominator: Dominator | None = None,
) -> np.ndarray:
    """
    Compute SPEA2 fitness values for a set of objective vectors.

    Implements the fitness assignment procedure from Zitzler et al. (2001).
    Lower fitness is better (this deviates from the library's general
    higher-is-better score convention — do NOT pass the result directly
    to comparators that assume higher = better).

    Fitness components:

    - **Strength** ``S(i)``: number of solutions that ``i`` dominates.
    - **Raw fitness** ``R(i)``: sum of the strengths of all solutions that
      dominate ``i``.  ``R(i) = 0`` iff ``i`` is non-dominated.
    - **Density** ``D(i) = 1 / (sigma_i^k + 2)``, where ``sigma_i^k`` is the
      Euclidean distance (in objective space) from ``i`` to its k-th nearest
      neighbour. The ``+2`` keeps ``D in (0, 0.5]``.
    - **Fitness** ``F(i) = R(i) + D(i)``.

    .. note::
        **Deviation from the paper**: Zitzler et al. (2001) define
        ``k = floor(√(N + N̄))`` using the combined size of the population
        and an external archive.  This utility operates on a single set of
        ``N`` points, so it uses ``k = floor(√N)`` instead, clamped to
        ``[0, N-1]``.

    Parameters
    ----------
    f : np.ndarray
        Objective matrix.  shape: (N, n_obj).
    direction : np.ndarray or None
        Per-objective optimization direction: ``+1`` = maximize,
        ``-1`` = minimize.  ``None`` defaults to minimization for all
        objectives.  Passed directly to the dominator (same convention as
        :class:`~saealib.comparator.Pareto`).
    dominator : Dominator or None
        Dominance predicate used to build the dominance matrix.  ``None``
        defaults to :class:`~saealib.comparator.dominator.Pareto`
        (standard Pareto dominance).

    Returns
    -------
    np.ndarray
        SPEA2 fitness values ``F``, shape ``(N,)``.  **Lower = better.**

    References
    ----------
    :cite:`zitzler2001spea2`: Zitzler, E., Laumanns, M., & Thiele, L. (2001).
    SPEA2: Improving the Strength Pareto Evolutionary Algorithm. TIK-Report
    103, ETH Zurich, Switzerland.
    """
    f = np.asarray(f, dtype=float)
    n_pts = len(f)

    if n_pts == 0:
        return np.empty(0, dtype=float)

    _dom = dominator if dominator is not None else Pareto()

    # --- Strength and raw fitness ---
    # dom_mat[i, j] = True iff i dominates j
    dom_mat = _dom.dominance_matrix(f, direction)

    # strength[i] = number of solutions that i dominates (row sum)
    strength = dom_mat.sum(axis=1).astype(float)

    # raw_fitness[i] = sum of strength[j] for all j that dominate i
    # dom_mat[j, i] = True iff j dominates i; weight each by strength[j]
    raw_fitness = dom_mat.T.astype(float) @ strength  # shape (n_pts,)

    # --- Density ---
    # Pairwise Euclidean distances in objective space; shape (n_pts, n_pts)
    dist_mat = _distances(f)

    # k-th nearest neighbour distance (self-distance 0 sits at index 0)
    k = int(np.floor(np.sqrt(n_pts)))
    k = min(k, n_pts - 1)  # clamp to valid index

    # Sort each row ascending and take the k-th column
    dist_sorted = np.sort(dist_mat, axis=1)  # (n_pts, n_pts)
    sigma_k = dist_sorted[:, k]  # (n_pts,)

    density = 1.0 / (sigma_k + 2.0)

    return raw_fitness + density


def spea2_truncation_order(f: np.ndarray) -> np.ndarray:
    """
    Order a non-dominated set via the SPEA2 archive truncation operator.

    Implements the environmental-selection procedure of Zitzler et al.
    (2001): while the set is larger than 1, remove the individual ``i`` for
    which ``i <=_d j`` holds for every remaining ``j``, where ``i <=_d j``
    compares the two individuals' sorted distance-to-neighbour vectors
    (``sigma^1, sigma^2, ...``) lexicographically (smallest first-neighbour
    distance wins; ties broken by the next-nearest neighbour, and so on).
    Distances are recomputed among the currently remaining set after every
    removal, which is what makes the procedure iterative rather than a
    one-shot sort.

    Because the removal criterion only ever depends on the currently
    remaining set, running it down to a single survivor and reversing the
    removal order yields a full ranking whose every length-``k`` prefix
    equals the result of stopping the paper's procedure at ``N = k``. This
    lets a single call serve any downstream truncation size.

    Parameters
    ----------
    f : np.ndarray
        Objective matrix of the (already non-dominated) set to order.
        shape: (n, n_obj).

    Returns
    -------
    np.ndarray
        Local indices into ``f``, ordered best (last survivor) first.
        shape: (n,).

    References
    ----------
    :cite:`zitzler2001spea2`: Zitzler, E., Laumanns, M., & Thiele, L. (2001).
    SPEA2: Improving the Strength Pareto Evolutionary Algorithm. TIK-Report
    103, ETH Zurich, Switzerland.
    """
    f = np.asarray(f, dtype=float)
    n = len(f)
    if n <= 1:
        return np.arange(n, dtype=int)

    remaining = list(range(n))
    removed: list[int] = []
    while len(remaining) > 1:
        sub = f[remaining]
        dist = _distances(sub)
        np.fill_diagonal(dist, np.inf)
        sorted_dist = np.sort(dist, axis=1)[:, :-1]  # drop the trailing self +inf

        # Lexicographic minimum row = most crowded individual (smallest
        # nearest-neighbour distance, ties broken by the next neighbour).
        order = np.lexsort(
            [sorted_dist[:, k] for k in range(sorted_dist.shape[1] - 1, -1, -1)]
        )
        worst_local = int(order[0])
        removed.append(remaining.pop(worst_local))

    removed.append(remaining[0])
    return np.array(removed[::-1], dtype=int)


_publish_public_module("saealib", [NonDominatedSorter])
