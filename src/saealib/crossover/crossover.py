"""Crossover operators for evolutionary algorithms."""

from __future__ import annotations

import copy
from abc import abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from typing_extensions import Self

from saealib._argument_checks import _probability, _variable_probability
from saealib._rng import _operator_rng
from saealib._wrappers import (
    _checked_hook_result,
    _copy_declarations,
    _CrossoverHook,
    _hook_rng,
    _wrapper_copy,
    _wrapper_deepcopy,
    _wrapper_state,
)
from saealib.component.base import Component
from saealib.component.parameters import runtime_parameters, updates
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.registry import register
from saealib.space.representation import (
    RepresentationSpec,
)

if TYPE_CHECKING:
    from typing import Any


@runtime_parameters("prob")
class Crossover(Component):
    """Base class for crossover operators.

    Attributes
    ----------
    n_parents : int
        Number of parents required per crossover call. Default is 2.
        Subclasses may override this class attribute if they require a
        different number of parents.
    n_children : int
        Number of offspring produced per crossover call. Default is 2.
        Subclasses may override this class attribute if they produce a
        different number of offspring.
    prob : float
        Individual-level crossover probability; settable during a run.
    """

    n_parents: int = 2
    n_children: int = 2
    prob: float = 1.0

    def crossover(
        self,
        parent: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Execute crossover for one parent group.

        This method is derived from :meth:`crossover_batch` by passing a
        single-pair batch.

        Notes
        -----
        Overriding only this method (not :meth:`crossover_batch`) has no
        effect under GA's default ``variation_execution="batch"``: the batch
        path calls :meth:`crossover_batch` directly and never calls
        ``crossover()``. Such an override only takes effect under
        ``variation_execution="sequential"``. To customize behavior under
        both modes, override :meth:`crossover_batch`.

        Parameters
        ----------
        parent : np.ndarray
            Parent individuals. shape = (n_parents, dim)
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Lower and upper bounds for each variable. ``None`` means unbounded.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.

        Returns
        -------
        np.ndarray
            Offspring individuals. shape = (n_offspring, dim)
        """
        return self.crossover_batch(parent[np.newaxis, :, :], bounds, rng)[0]

    @abstractmethod
    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Execute crossover on a batch of parent pairs at once.

        This is the required primitive that every concrete crossover class
        must implement directly.

        Parameters
        ----------
        parents_batch : np.ndarray
            Batch of parent groups. shape = (n_pair, n_parents, dim), i.e. a
            batch of what :meth:`crossover` normally receives one instance of
            at a time (``parents_batch[k]`` is what a single
            ``crossover(parent=parents_batch[k], ...)`` call would take as
            ``parent``).
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Lower and upper bounds for each variable. ``None`` means unbounded.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.

        Returns
        -------
        np.ndarray
            Offspring individuals. shape = (n_pair, n_children, dim)

        Notes
        -----
        No ``prob`` gating is performed inside ``crossover_batch``: the caller
        is responsible for having already filtered ``parents_batch`` down to
        only the pairs that should undergo crossover.
        """
        pass

    def post_crossover(
        self,
        offspring: np.ndarray,
        parents: np.ndarray,
        rng: np.random.Generator,
        ctx: Any = None,
    ) -> np.ndarray:
        """Post-crossover lifecycle hook; override to inject custom processing.

        Parameters
        ----------
        offspring : np.ndarray
            Offspring produced by crossover. shape = (n_children, dim)
        parents : np.ndarray
            Parent individuals. shape = (n_parents, dim)
        rng : np.random.Generator
            Random number generator.
        ctx : ExecutionContext or None, optional
            Current optimization context.

        Returns
        -------
        np.ndarray
            Processed offspring. shape = (n_children, dim)
        """
        return offspring

    def post_crossover_batch(
        self,
        offspring_batch: np.ndarray,
        parents_batch: np.ndarray,
        rng: np.random.Generator,
        ctx: Any = None,
    ) -> np.ndarray:
        """Run the post-crossover lifecycle hook for a batch.

        The default implementation calls :meth:`post_crossover` once per
        parent group, in order. Override this method to provide genuinely
        vectorized post-processing.

        Parameters
        ----------
        offspring_batch : np.ndarray
            Offspring produced by crossover.
            shape = (n_pair, n_children, dim)
        parents_batch : np.ndarray
            Batch of parent groups. shape = (n_pair, n_parents, dim)
        rng : np.random.Generator
            Random number generator.
        ctx : ExecutionContext or None, optional
            Current optimization context.

        Returns
        -------
        np.ndarray
            Processed offspring. shape = (n_pair, n_children, dim)

        Notes
        -----
        GA rejects configured hooks on operators without matching variables.
        For mixed variables each hook receives only its operator's columns.
        GA cannot check how a custom batch override delegates to scalar hooks.
        :meth:`with_post` reassigns only the instance's
        :meth:`post_crossover` hook. A subclass override of this method is
        responsible for composing that hook itself. If the override does not
        call ``self.post_crossover``, a hook installed with :meth:`with_post`
        will not run in GA batch mode. It still runs in GA sequential mode,
        which calls :meth:`post_crossover` directly.
        """
        result = np.empty_like(offspring_batch)
        for i in range(len(offspring_batch)):
            result[i] = self.post_crossover(
                offspring_batch[i], parents_batch[i], rng, ctx
            )
        return result

    def with_post(
        self,
        fn: Callable[
            [np.ndarray, np.ndarray, np.random.Generator, Any],
            np.ndarray,
        ],
    ) -> Self:
        """Return a copy of this operator with ``fn`` appended to the hook.

        Parameters
        ----------
        fn : callable
            ``fn(offspring, parents, rng, ctx) -> np.ndarray``

        Returns
        -------
        Crossover
            Shallow copy with the hook registered.
        """
        new = copy.copy(self)
        prev = self.post_crossover
        new.post_crossover = lambda offspring, parents, rng, ctx=None: fn(
            prev(offspring, parents, rng, ctx), parents, rng, ctx
        )
        return new


register_role(
    Crossover,
    Role(
        name="crossover",
        methods=(
            RoleMethod(
                name="crossover_batch",
                parameters=(
                    ParameterSpec("parents_batch"),
                    ParameterSpec("bounds", default=None),
                    ParameterSpec("rng", default=None),
                ),
                returns=(
                    "the offspring of every parent group, one row per child per group"
                ),
            ),
            RoleMethod(
                name="crossover",
                parameters=(
                    ParameterSpec("parent"),
                    ParameterSpec("bounds", default=None),
                    ParameterSpec("rng", default=None),
                ),
                returns="the offspring of one parent group",
            ),
        ),
    ),
)


class _CheckedProbabilityCrossover(Crossover):
    """Crossover whose bundled operator classes validate ``prob`` when set."""

    @updates("prob")
    def _change_prob(self, prob: float) -> None:
        self.prob = _probability("prob", prob)


@register()
class CrossoverBLXAlpha(_CheckedProbabilityCrossover):
    """
    BLX-alpha crossover operator.

    Attributes
    ----------
    prob : float
        Individual-level crossover probability.
    alpha : float
        Alpha parameter for BLX-alpha crossover. Controls how far outside
        the parents' range offspring can be generated.

    Notes
    -----
    Off-bounds parents give finite children; children can still fall outside
    ``bounds`` and are left for the optimizer repair and final clipping.

    Originates from Eshelman & Schaffer (1993); the primary paper has not
    been obtained and is credited here by name only. The interval
    ``[c_min - alpha*I, c_max + alpha*I]`` formula implemented in
    :meth:`crossover_batch` has been verified against Herrera, Lozano &
    Verdegay (1998), which restates the BLX-alpha definition
    while surveying real-coded GA operators.

    References
    ----------
    :cite:`herrera1998realcoded`: Herrera, F., Lozano, M., & Verdegay,
    J. L. (1998). Tackling real-coded genetic algorithms: Operators and
    tools for behavioural analysis. *Artificial Intelligence Review*, 12,
    265-319.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(self, prob: float, alpha: float):
        """
        Initialize BLX-alpha crossover operator.

        Parameters
        ----------
        prob : float
            Individual-level crossover probability.
        alpha : float
            Alpha parameter for BLX-alpha crossover.
        """
        super().__init__()
        self.prob = _probability("prob", prob)
        self.alpha = alpha

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Execute BLX-alpha crossover on a batch of parent pairs at once.

        This is the primary BLX-alpha implementation.

        Parameters
        ----------
        parents_batch : np.ndarray
            Batch of parent pairs. shape = (n_pair, 2, dim)
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Ignored; BLX-alpha is inherently unbounded.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.

        Returns
        -------
        np.ndarray
            Offspring individuals. shape = (n_pair, 2, dim)

        Notes
        -----
        For ``n_pair > 1``, a loop of separate single-pair
        ``crossover_batch`` calls (equivalently, separate :meth:`crossover`
        calls) does not reproduce the same per-row results as one batched
        call with the same seeded ``rng``. Drawing
        ``rng.uniform(size=(n_pair, dim))`` for the whole batch has a
        different draw order from looping ``rng.uniform(size=dim)``.
        """
        rng = _operator_rng(self, rng)
        p1 = parents_batch[:, 0, :]
        p2 = parents_batch[:, 1, :]
        n_pair, dim = p1.shape
        blend = rng.uniform(-self.alpha, 1 + self.alpha, size=(n_pair, dim))
        c1 = blend * p1 + (1 - blend) * p2
        c2 = (1 - blend) * p1 + blend * p2
        return np.stack([c1, c2], axis=1)


class CrossoverSBX(_CheckedProbabilityCrossover):
    """
    Simulated Binary Crossover (SBX) operator.

    When *bounds* are provided and finite, the bounded variant is used,
    which constrains offspring to ``[lb, ub]``.  When *bounds* is ``None``
    or contains infinite values, the unbounded variant is used.

    Attributes
    ----------
    prob : float
        Individual-level crossover probability.
    eta : float
        Distribution index. Larger values produce offspring closer to parents.
    prob_var : float
        Per-variable crossover probability. Default is 0.5.

    References
    ----------
    :cite:`deb1995sbx`: Deb, K., & Agrawal, R. B. (1995). Simulated binary
    crossover for continuous search space. *Complex Systems*, 9(2), 115-148.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(self, prob: float, eta: float, *, prob_var: float | np.ndarray = 0.5):
        """
        Initialize SBX crossover operator.

        Parameters
        ----------
        prob : float
            Individual-level crossover probability.
        eta : float
            Distribution index.
        prob_var : float, optional
            Per-variable crossover probability, by default 0.5.
        """
        super().__init__()
        self.prob = _probability("prob", prob)
        self.eta = eta
        self.prob_var = _variable_probability("prob_var", prob_var)

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Execute SBX crossover on a batch of parent pairs at once.

        This is the primary SBX implementation, vectorized over the leading
        ``n_pair`` axis.

        Parameters
        ----------
        parents_batch : np.ndarray
            Batch of parent pairs. shape = (n_pair, 2, dim)
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Lower and upper bounds. When provided and finite, the bounded
            SBX variant is applied.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.

        Returns
        -------
        np.ndarray
            Offspring individuals. shape = (n_pair, 2, dim)

        Notes
        -----
        With finite ``bounds`` the parents are clipped to the bounds before the
        bounded formula and the children are kept inside them, which also
        keeps fractional ``eta`` finite for out-of-bounds inputs. When only
        some axes have finite bounds, each finite axis uses that bounded
        handling and each unbounded axis uses the unbounded formula. Without
        any finite bounds the inputs are used as given.

        For ``n_pair > 1``, a loop of separate single-pair
        ``crossover_batch`` calls (equivalently, separate :meth:`crossover`
        calls) does not reproduce the same per-row results as one batched
        call with the same seeded ``rng``. Drawing each random phase for the
        whole batch has a different draw order from interleaving those phases
        one pair at a time.
        """
        rng = _operator_rng(self, rng)
        p1 = parents_batch[:, 0, :]
        p2 = parents_batch[:, 1, :]
        dim = p1.shape[1]
        n_pair = p1.shape[0]

        finite_mask = None
        lb = ub = None
        if bounds is not None:
            lb = np.broadcast_to(np.asarray(bounds[0], dtype=float), (dim,))
            ub = np.broadcast_to(np.asarray(bounds[1], dtype=float), (dim,))
            finite_mask = np.isfinite(lb) & np.isfinite(ub)

        if finite_mask is not None and finite_mask.any():
            assert lb is not None and ub is not None
            if finite_mask.all():
                q1 = np.clip(p1, lb, ub)
                q2 = np.clip(p2, lb, ub)
                y1 = np.minimum(q1, q2)
                y2 = np.maximum(q1, q2)
                diff = y2 - y1
                separated = diff > 1e-14
                safe_diff = np.where(separated, diff, 1.0)
                u = rng.uniform(0.0, 1.0, size=(n_pair, dim))

                def _beta_q(beta_limit: np.ndarray) -> np.ndarray:
                    alpha = 2.0 - beta_limit ** (-(self.eta + 1))
                    return np.where(
                        u <= 1.0 / alpha,
                        (alpha * u) ** (1.0 / (self.eta + 1)),
                        (1.0 / (2.0 - alpha * u)) ** (1.0 / (self.eta + 1)),
                    )

                beta_q1 = _beta_q(1.0 + 2.0 * (y1 - lb) / safe_diff)
                beta_q2 = _beta_q(1.0 + 2.0 * (ub - y2) / safe_diff)
                o1 = np.clip(0.5 * ((y1 + y2) - beta_q1 * diff), lb, ub)
                o2 = np.clip(0.5 * ((y1 + y2) + beta_q2 * diff), lb, ub)
                swap = rng.random(size=(n_pair, dim)) < 0.5
                c1_sbx = np.where(swap, o2, o1)
                c2_sbx = np.where(swap, o1, o2)
                c1_sbx = np.where(separated, c1_sbx, q1)
                c2_sbx = np.where(separated, c2_sbx, q2)
                do_cross = rng.random(size=(n_pair, dim)) < self.prob_var
                c1 = np.clip(np.where(do_cross, c1_sbx, q1), lb, ub)
                c2 = np.clip(np.where(do_cross, c2_sbx, q2), lb, ub)
                return np.stack([c1, c2], axis=1)
            u = rng.uniform(0.0, 1.0, size=(n_pair, dim))
            lb_safe = np.where(finite_mask, lb, 0.0)
            ub_safe = np.where(finite_mask, ub, 1.0)
            q1 = np.where(finite_mask, np.clip(p1, lb, ub), p1)
            q2 = np.where(finite_mask, np.clip(p2, lb, ub), p2)
            y1 = np.minimum(q1, q2)
            y2 = np.maximum(q1, q2)
            diff = y2 - y1
            separated = diff > 1e-14
            safe_diff = np.where(separated, diff, 1.0)
            beta_limit1 = np.where(
                finite_mask, 1.0 + 2.0 * (y1 - lb_safe) / safe_diff, 1.0
            )
            beta_limit2 = np.where(
                finite_mask, 1.0 + 2.0 * (ub_safe - y2) / safe_diff, 1.0
            )

            def _beta_q_mixed(beta_limit: np.ndarray) -> np.ndarray:
                alpha = 2.0 - beta_limit ** (-(self.eta + 1))
                return np.where(
                    u <= 1.0 / alpha,
                    (alpha * u) ** (1.0 / (self.eta + 1)),
                    (1.0 / (2.0 - alpha * u)) ** (1.0 / (self.eta + 1)),
                )

            beta_q1 = _beta_q_mixed(beta_limit1)
            beta_q2 = _beta_q_mixed(beta_limit2)
            o1 = np.clip(0.5 * ((y1 + y2) - beta_q1 * diff), lb_safe, ub_safe)
            o2 = np.clip(0.5 * ((y1 + y2) + beta_q2 * diff), lb_safe, ub_safe)
            swap = rng.random(size=(n_pair, dim)) < 0.5
            c1_bounded = np.where(swap, o2, o1)
            c2_bounded = np.where(swap, o1, o2)
            c1_bounded = np.where(separated, c1_bounded, q1)
            c2_bounded = np.where(separated, c2_bounded, q2)
            beta_u = np.where(
                u <= 0.5,
                (2.0 * u) ** (1.0 / (self.eta + 1)),
                (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (self.eta + 1)),
            )
            mid = 0.5 * (p1 + p2)
            half_diff = 0.5 * beta_u * (p2 - p1)
            c1_sbx = np.where(finite_mask, c1_bounded, mid - half_diff)
            c2_sbx = np.where(finite_mask, c2_bounded, mid + half_diff)
            do_cross = rng.random(size=(n_pair, dim)) < self.prob_var
            c1 = np.where(
                do_cross,
                c1_sbx,
                np.where(finite_mask, q1, p1),
            )
            c2 = np.where(
                do_cross,
                c2_sbx,
                np.where(finite_mask, q2, p2),
            )
            c1 = np.where(finite_mask, np.clip(c1, lb_safe, ub_safe), c1)
            c2 = np.where(finite_mask, np.clip(c2, lb_safe, ub_safe), c2)
            return np.stack([c1, c2], axis=1)
        u = rng.uniform(0.0, 1.0, size=(n_pair, dim))
        beta_q = np.where(
            u <= 0.5,
            (2.0 * u) ** (1.0 / (self.eta + 1)),
            (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (self.eta + 1)),
        )
        mid = 0.5 * (p1 + p2)
        half_diff = 0.5 * beta_q * (p2 - p1)
        c1_sbx = mid - half_diff
        c2_sbx = mid + half_diff

        do_cross = rng.random(size=(n_pair, dim)) < self.prob_var
        c1 = np.where(do_cross, c1_sbx, p1)
        c2 = np.where(do_cross, c2_sbx, p2)
        return np.stack([c1, c2], axis=1)


class CrossoverUniform(_CheckedProbabilityCrossover):
    """
    Uniform crossover operator.

    Each dimension is independently swapped between parents with probability
    ``swap_rate``.

    Attributes
    ----------
    prob : float
        Individual-level crossover probability.
    swap_rate : float
        Per-dimension swap probability. Default is 0.5.

    Notes
    -----
    Originates from Syswerda (1989); the paper is a scanned document whose
    content could not be machine-verified, so it is credited here by name
    only.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(self, prob: float, swap_rate: float | np.ndarray = 0.5):
        """
        Initialize uniform crossover operator.

        Parameters
        ----------
        prob : float
            Individual-level crossover probability.
        swap_rate : float, optional
            Per-dimension swap probability, by default 0.5.
        """
        super().__init__()
        self.prob = _probability("prob", prob)
        self.swap_rate = _variable_probability("swap_rate", swap_rate)

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Execute uniform crossover on a batch of parent pairs at once.

        This is the primary uniform crossover implementation.

        Parameters
        ----------
        parents_batch : np.ndarray
            Batch of parent pairs. shape = (n_pair, 2, dim)
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Ignored.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.

        Returns
        -------
        np.ndarray
            Offspring individuals. shape = (n_pair, 2, dim)

        Notes
        -----
        For ``n_pair > 1``, a loop of separate single-pair
        ``crossover_batch`` calls (equivalently, separate :meth:`crossover`
        calls) does not reproduce the same per-row results as one batched
        call with the same seeded ``rng``. Drawing
        ``rng.random(size=(n_pair, dim))`` for the whole batch has a
        different draw order from looping ``rng.random(dim)``.
        """
        rng = _operator_rng(self, rng)
        p1 = parents_batch[:, 0, :]
        p2 = parents_batch[:, 1, :]
        n_pair, dim = p1.shape
        mask = rng.random(size=(n_pair, dim)) < self.swap_rate
        c1 = np.where(mask, p2, p1)
        c2 = np.where(mask, p1, p2)
        return np.stack([c1, c2], axis=1)


class CrossoverOnePoint(_CheckedProbabilityCrossover):
    """
    One-point crossover operator.

    Attributes
    ----------
    prob : float
        Individual-level crossover probability.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(self, prob: float):
        """
        Initialize one-point crossover operator.

        Parameters
        ----------
        prob : float
            Individual-level crossover probability.
        """
        super().__init__()
        self.prob = _probability("prob", prob)

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Execute one-point crossover on a batch of parent pairs at once.

        This is the primary one-point crossover implementation. Each pair
        gets its own independently drawn cut point, and offspring are
        reconstructed via a broadcast mask.

        Parameters
        ----------
        parents_batch : np.ndarray
            Batch of parent pairs. shape = (n_pair, 2, dim)
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Ignored.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.

        Returns
        -------
        np.ndarray
            Offspring individuals. shape = (n_pair, 2, dim)

        Notes
        -----
        ``rng.integers(1, dim, size=n_pair)`` consumes the same random stream
        as ``n_pair`` separate single-pair ``crossover_batch`` calls
        (equivalently, separate :meth:`crossover` calls). Consequently, every
        row reproduces the corresponding result from that loop with an
        identically seeded ``rng``.
        """
        rng = _operator_rng(self, rng)
        p1 = parents_batch[:, 0, :]
        p2 = parents_batch[:, 1, :]
        n_pair, dim = p1.shape
        points = rng.integers(1, dim, size=n_pair)
        col_idx = np.arange(dim)
        # True where the column index is before this row's cut point
        mask = col_idx[np.newaxis, :] < points[:, np.newaxis]
        c1 = np.where(mask, p1, p2)
        c2 = np.where(mask, p2, p1)
        return np.stack([c1, c2], axis=1)


class CrossoverTwoPoint(_CheckedProbabilityCrossover):
    """
    Two-point crossover operator.

    Attributes
    ----------
    prob : float
        Individual-level crossover probability.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(self, prob: float):
        """
        Initialize two-point crossover operator.

        Parameters
        ----------
        prob : float
            Individual-level crossover probability.
        """
        super().__init__()
        self.prob = _probability("prob", prob)

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Execute two-point crossover on a batch of parent pairs at once.

        Unlike every other ``crossover_batch`` in this module, the cut-point
        sampling itself is **not** vectorized here: ``rng.choice(dim + 1,
        size=2, replace=False)`` draws two values without replacement from
        the *same* row's ``range(dim + 1)`` population. Calling
        ``rng.choice`` with a multi-row ``size`` and ``replace=False``
        would instead draw that many DISTINCT values across the WHOLE
        output (not independently per row), which is a different -- and
        wrong -- sampling semantics, and there is no algebraic substitute
        that reproduces ``replace=False`` choice exactly. So the two cut
        points are still drawn with a small per-row Python loop, preserving
        the single-pair ``rng.choice`` semantics and RNG consumption order
        row by row. The vectorization benefit instead comes from
        reconstructing the offspring (the ``dim``-sized part) for the whole
        batch at once via a broadcast mask.

        Parameters
        ----------
        parents_batch : np.ndarray
            Batch of parent pairs. shape = (n_pair, 2, dim)
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Ignored.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.

        Returns
        -------
        np.ndarray
            Offspring individuals. shape = (n_pair, 2, dim)

        Notes
        -----
        Because the cut-point loop consumes ``rng`` in the same per-row order
        as separate single-pair ``crossover_batch`` calls (equivalently,
        separate :meth:`crossover` calls), every row reproduces the
        corresponding result from that loop with an identically seeded
        ``rng``.
        """
        rng = _operator_rng(self, rng)
        p1 = parents_batch[:, 0, :]
        p2 = parents_batch[:, 1, :]
        n_pair, dim = p1.shape
        pt1 = np.empty(n_pair, dtype=int)
        pt2 = np.empty(n_pair, dtype=int)
        for i in range(n_pair):
            pts = np.sort(rng.choice(dim + 1, size=2, replace=False))
            pt1[i], pt2[i] = pts[0], pts[1]
        col_idx = np.arange(dim)
        # True where the column index falls in [pt1, pt2) for that row
        in_middle = (col_idx[np.newaxis, :] >= pt1[:, np.newaxis]) & (
            col_idx[np.newaxis, :] < pt2[:, np.newaxis]
        )
        c1 = np.where(in_middle, p2, p1)
        c2 = np.where(in_middle, p1, p2)
        return np.stack([c1, c2], axis=1)


class CrossoverIntegerSBX(_CheckedProbabilityCrossover):
    """
    Simulated Binary Crossover (SBX) for integer-valued dimensions.

    Applies SBX then rounds offspring to the nearest integer.

    Attributes
    ----------
    prob : float
        Individual-level crossover probability.
    eta : float
        Distribution index. Larger values produce offspring closer to parents.
    prob_var : float
        Per-variable crossover probability. Default is 0.5.

    References
    ----------
    :cite:`deb1995sbx`: Deb, K., & Agrawal, R. B. (1995). Simulated binary
    crossover for continuous search space. *Complex Systems*, 9(2), 115-148.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(self, prob: float, eta: float, *, prob_var: float | np.ndarray = 0.5):
        """
        Initialize integer SBX crossover operator.

        Parameters
        ----------
        prob : float
            Individual-level crossover probability.
        eta : float
            Distribution index.
        prob_var : float, optional
            Per-variable crossover probability, by default 0.5.
        """
        super().__init__()
        self.prob = _probability("prob", prob)
        self.eta = eta
        self.prob_var = _variable_probability("prob_var", prob_var)

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Execute integer SBX crossover on a batch of parent pairs at once.

        This is the primary integer SBX implementation, vectorized over the
        leading ``n_pair`` axis. With finite bounds, parents are clipped to
        the bounds before computing and children stay inside them, so
        fractional ``eta`` stays finite for out-of-bounds inputs; mixed finite
        and unbounded axes are handled per axis.

        Parameters
        ----------
        parents_batch : np.ndarray
            Batch of parent pairs. shape = (n_pair, 2, dim)
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Lower and upper bounds. When provided and finite, the bounded
            SBX variant is applied before rounding.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.

        Returns
        -------
        np.ndarray
            Offspring individuals with integer values. shape = (n_pair, 2, dim)

        Notes
        -----
        For ``n_pair > 1``, a loop of separate single-pair
        ``crossover_batch`` calls (equivalently, separate :meth:`crossover`
        calls) does not reproduce the same per-row results as one batched
        call with the same seeded ``rng``. Drawing each random phase for the
        whole batch has a different draw order from interleaving those phases
        one pair at a time.
        """
        rng = _operator_rng(self, rng)
        p1 = parents_batch[:, 0, :]
        p2 = parents_batch[:, 1, :]
        n_pair, dim = p1.shape

        finite_mask = None
        lb = ub = None
        if bounds is not None:
            lb = np.broadcast_to(np.asarray(bounds[0], dtype=float), (dim,))
            ub = np.broadcast_to(np.asarray(bounds[1], dtype=float), (dim,))
            finite_mask = np.isfinite(lb) & np.isfinite(ub)

        if finite_mask is not None and finite_mask.any():
            assert lb is not None and ub is not None
            if finite_mask.all():
                q1 = np.clip(p1, lb, ub)
                q2 = np.clip(p2, lb, ub)
                y1 = np.minimum(q1, q2)
                y2 = np.maximum(q1, q2)
                diff = y2 - y1
                separated = diff > 1e-14
                safe_diff = np.where(separated, diff, 1.0)
                u = rng.uniform(0.0, 1.0, size=(n_pair, dim))

                def _beta_q(beta_limit: np.ndarray) -> np.ndarray:
                    alpha = 2.0 - beta_limit ** (-(self.eta + 1))
                    return np.where(
                        u <= 1.0 / alpha,
                        (alpha * u) ** (1.0 / (self.eta + 1)),
                        (1.0 / (2.0 - alpha * u)) ** (1.0 / (self.eta + 1)),
                    )

                beta_q1 = _beta_q(1.0 + 2.0 * (y1 - lb) / safe_diff)
                beta_q2 = _beta_q(1.0 + 2.0 * (ub - y2) / safe_diff)
                o1 = np.clip(np.round(0.5 * ((y1 + y2) - beta_q1 * diff)), lb, ub)
                o2 = np.clip(np.round(0.5 * ((y1 + y2) + beta_q2 * diff)), lb, ub)
                swap = rng.random(size=(n_pair, dim)) < 0.5
                c1_sbx = np.where(swap, o2, o1)
                c2_sbx = np.where(swap, o1, o2)
                c1_sbx = np.where(separated, c1_sbx, q1)
                c2_sbx = np.where(separated, c2_sbx, q2)
                do_cross = rng.random(size=(n_pair, dim)) < self.prob_var
                c1 = np.clip(np.where(do_cross, c1_sbx, q1), lb, ub)
                c2 = np.clip(np.where(do_cross, c2_sbx, q2), lb, ub)
                return np.stack([c1, c2], axis=1)
            u = rng.uniform(0.0, 1.0, size=(n_pair, dim))
            lb_safe = np.where(finite_mask, lb, 0.0)
            ub_safe = np.where(finite_mask, ub, 1.0)
            q1 = np.where(finite_mask, np.clip(p1, lb, ub), p1)
            q2 = np.where(finite_mask, np.clip(p2, lb, ub), p2)
            y1 = np.minimum(q1, q2)
            y2 = np.maximum(q1, q2)
            diff = y2 - y1
            separated = diff > 1e-14
            safe_diff = np.where(separated, diff, 1.0)
            beta_limit1 = np.where(
                finite_mask, 1.0 + 2.0 * (y1 - lb_safe) / safe_diff, 1.0
            )
            beta_limit2 = np.where(
                finite_mask, 1.0 + 2.0 * (ub_safe - y2) / safe_diff, 1.0
            )

            def _beta_q_mixed(beta_limit: np.ndarray) -> np.ndarray:
                alpha = 2.0 - beta_limit ** (-(self.eta + 1))
                return np.where(
                    u <= 1.0 / alpha,
                    (alpha * u) ** (1.0 / (self.eta + 1)),
                    (1.0 / (2.0 - alpha * u)) ** (1.0 / (self.eta + 1)),
                )

            beta_q1 = _beta_q_mixed(beta_limit1)
            beta_q2 = _beta_q_mixed(beta_limit2)
            o1 = np.clip(np.round(0.5 * ((y1 + y2) - beta_q1 * diff)), lb_safe, ub_safe)
            o2 = np.clip(np.round(0.5 * ((y1 + y2) + beta_q2 * diff)), lb_safe, ub_safe)
            swap = rng.random(size=(n_pair, dim)) < 0.5
            c1_bounded = np.where(swap, o2, o1)
            c2_bounded = np.where(swap, o1, o2)
            c1_bounded = np.where(separated, c1_bounded, q1)
            c2_bounded = np.where(separated, c2_bounded, q2)
            beta_u = np.where(
                u <= 0.5,
                (2.0 * u) ** (1.0 / (self.eta + 1)),
                (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (self.eta + 1)),
            )
            mid = 0.5 * (p1 + p2)
            half_diff = 0.5 * beta_u * (p2 - p1)
            c1_sbx = np.where(finite_mask, c1_bounded, np.round(mid - half_diff))
            c2_sbx = np.where(finite_mask, c2_bounded, np.round(mid + half_diff))
            do_cross = rng.random(size=(n_pair, dim)) < self.prob_var
            c1 = np.where(
                do_cross,
                c1_sbx,
                np.where(finite_mask, q1, p1),
            )
            c2 = np.where(
                do_cross,
                c2_sbx,
                np.where(finite_mask, q2, p2),
            )
            c1 = np.where(finite_mask, np.clip(c1, lb_safe, ub_safe), c1)
            c2 = np.where(finite_mask, np.clip(c2, lb_safe, ub_safe), c2)
            return np.stack([c1, c2], axis=1)
        u = rng.uniform(0.0, 1.0, size=(n_pair, dim))
        beta_q = np.where(
            u <= 0.5,
            (2.0 * u) ** (1.0 / (self.eta + 1)),
            (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (self.eta + 1)),
        )
        mid = 0.5 * (p1 + p2)
        half_diff = 0.5 * beta_q * (p2 - p1)
        c1_sbx = np.round(mid - half_diff)
        c2_sbx = np.round(mid + half_diff)

        do_cross = rng.random(size=(n_pair, dim)) < self.prob_var
        c1 = np.where(do_cross, c1_sbx, p1)
        c2 = np.where(do_cross, c2_sbx, p2)
        return np.stack([c1, c2], axis=1)


class CrossoverCategorical(_CheckedProbabilityCrossover):
    """
    Uniform crossover for categorical dimensions.

    Each dimension independently inherits one parent's value with equal
    probability (50/50).  Offspring are always exact copies of a parent
    value, preserving the validity of categorical indices.

    Attributes
    ----------
    prob : float
        Individual-level crossover probability.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(self, prob: float):
        """
        Initialize categorical crossover operator.

        Parameters
        ----------
        prob : float
            Individual-level crossover probability.
        """
        super().__init__()
        self.prob = _probability("prob", prob)

    def crossover_batch(
        self,
        parents_batch: np.ndarray,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Execute categorical crossover on a batch of parent pairs at once.

        This is the primary categorical crossover implementation.

        Parameters
        ----------
        parents_batch : np.ndarray
            Batch of parent pairs. shape = (n_pair, 2, dim)
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Ignored.
        rng : np.random.Generator or None, optional
            Random number generator. ``None`` draws from the generator the
            run bound to the operator.

        Returns
        -------
        np.ndarray
            Offspring individuals. shape = (n_pair, 2, dim)

        Notes
        -----
        For ``n_pair > 1``, a loop of separate single-pair
        ``crossover_batch`` calls (equivalently, separate :meth:`crossover`
        calls) does not reproduce the same per-row results as one batched
        call with the same seeded ``rng``. Drawing
        ``rng.random(size=(n_pair, dim))`` for the whole batch has a
        different draw order from looping ``rng.random(dim)``.
        """
        rng = _operator_rng(self, rng)
        p1 = parents_batch[:, 0, :]
        p2 = parents_batch[:, 1, :]
        n_pair, dim = p1.shape
        mask = rng.random(size=(n_pair, dim)) < 0.5
        c1 = np.where(mask, p2, p1)
        c2 = np.where(mask, p1, p2)
        return np.stack([c1, c2], axis=1)


class PostCrossover(Crossover):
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
        from saealib.algorithms.base import _require_role

        if "post_crossover" in vars(inner):
            from saealib.exceptions import ConfigurationError

            raise ConfigurationError(
                "Apply with_post to the wrapper, since the inner crossover "
                "does not receive lifecycle hooks"
            )
        self.inner = cast(
            Crossover,
            _require_role(inner, "crossover", owner=f"a {type(self).__name__}"),
        )
        self.hooks = tuple(hooks)
        _copy_declarations(self, inner)

    @property
    def n_parents(self) -> int:  # ty: ignore[incompatible-property-override]
        """Return the parent count of the wrapped crossover."""
        return self.inner.n_parents

    @property
    def n_children(self) -> int:  # ty: ignore[incompatible-property-override]
        """Return the child count of the wrapped crossover."""
        return self.inner.n_children

    @property
    def prob(self) -> float:  # ty: ignore[incompatible-property-override]
        """Return the crossover probability of the wrapped crossover."""
        return self.inner.prob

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
        hook_rng = _hook_rng(self, rng)
        output = np.empty_like(result)
        for index in range(len(result)):
            offspring = result[index]
            expected_shape = offspring.shape
            for hook in self.hooks:
                offspring = _checked_hook_result(
                    hook,
                    hook(offspring, parents_batch[index], hook_rng),
                    expected_shape,
                )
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
        hook_rng = _hook_rng(self, rng)
        expected_shape = result.shape
        for hook in self.hooks:
            result = _checked_hook_result(
                hook, hook(result, parent, hook_rng), expected_shape
            )
        return result

    def __getstate__(self) -> dict[str, Any]:
        """Return the state pickle carries."""
        return _wrapper_state(self)

    def __copy__(self) -> PostCrossover:
        """Return a shallow copy that keeps the hooks."""
        return _wrapper_copy(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> PostCrossover:
        """Return a deep copy that keeps the hooks."""
        return _wrapper_deepcopy(self, memo)
