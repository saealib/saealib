"""MOEA/D variation components: genetic and differential operators.

The components here make one trial child per subproblem from the parent
solutions that the subproblem's mating pool allows.  They are held by
:class:`~saealib.algorithm.MOEAD` under its ``variation`` attribute.
"""

from __future__ import annotations

import math
import numbers
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, cast

import numpy as np

from saealib._argument_checks import _probability
from saealib._bounds import _clip_finite
from saealib._component_names import _component_name
from saealib._rng import _operator_rng
from saealib.component.base import Component
from saealib.component.parameters import updates
from saealib.component.roles import (
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.crossover import Crossover
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.mutation import Mutation
from saealib.registry import register
from saealib.space._representation import RepresentationSpec

__all__ = ["DifferentialVariation", "GeneticVariation", "Variation"]


def _error_diagnostic(message: str, code: str = "component_protocol_mismatch"):
    return Diagnostic(
        severity=Severity.ERROR,
        code=code,
        message=message,
        path=ContractPath(components=("algorithm",)),
    )


def _checked_pool(value: Any, size: int, *, subproblem: int) -> np.ndarray:
    try:
        pool = np.asarray(value, dtype=np.intp).reshape(-1)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            f"the parent pool of subproblem {subproblem} must contain indices, "
            f"got {value!r}"
        ) from error
    if len(pool) and (np.any(pool < 0) or np.any(pool >= size)):
        raise ValidationError(
            f"the parent pool of subproblem {subproblem} names an index outside "
            f"0..{size - 1}"
        )
    unique = np.unique(pool)
    if len(unique) < 2:
        raise ValidationError(
            f"the parent pool of subproblem {subproblem} has {len(unique)} distinct "
            "parent(s); variation needs 2 distinct parents"
        )
    return unique


def _pools_for(
    parent_pools: Any,
    subproblems: np.ndarray,
    *,
    size: int,
) -> list[np.ndarray]:
    if isinstance(parent_pools, Mapping):
        selected_values = [parent_pools[int(index)] for index in subproblems]
    else:
        try:
            raw = list(parent_pools)
        except TypeError as error:
            raise ValidationError(
                "parent_pools must be a sequence or mapping of parent index pools"
            ) from error
        if len(raw) == len(subproblems):
            selected_values = raw
        elif len(raw) == size:
            selected_values = [raw[int(index)] for index in subproblems]
        else:
            raise ValidationError(
                f"parent_pools has {len(raw)} entries for "
                f"{len(subproblems)} subproblems and {size} parent rows"
            )
    return [
        _checked_pool(value, size, subproblem=int(subproblem))
        for value, subproblem in zip(selected_values, subproblems, strict=True)
    ]


def _variation_inputs(
    x: Any,
    subproblems: Any,
    parent_pools: Any,
    *,
    owner: str,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    try:
        parents = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            f"{owner}.make() needs a numeric parent matrix"
        ) from error
    if parents.ndim != 2 or parents.shape[0] == 0 or parents.shape[1] == 0:
        raise ValidationError(
            f"{owner}.make() needs a non-empty two-dimensional parent matrix, "
            f"got shape {parents.shape}"
        )
    raw_subproblems = np.asarray(subproblems)
    if raw_subproblems.ndim != 1 or raw_subproblems.dtype.kind not in "iu":
        raise ValidationError(
            f"{owner}.make() needs one-dimensional integer subproblem indices"
        )
    indices = raw_subproblems.astype(np.intp, copy=False)
    if len(indices) and (np.any(indices < 0) or np.any(indices >= parents.shape[0])):
        raise ValidationError(
            f"{owner}.make() names a subproblem outside 0..{parents.shape[0] - 1}"
        )
    selected_pools = _pools_for(parent_pools, indices, size=parents.shape[0])
    return parents, indices, selected_pools


def _parent_pairs(
    parents: np.ndarray,
    selected_pools: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    picks = np.empty((len(selected_pools), 2), dtype=np.intp)
    for row, pool in enumerate(selected_pools):
        picks[row] = rng.choice(pool, size=2, replace=False)
    return picks


def _checked_F(value: Any) -> float:  # noqa: N802
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValidationError(f"F must be a finite number >= 0, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValidationError(f"F must be a finite number >= 0, got {value!r}")
    return number


def _checked_CR(value: Any) -> float:  # noqa: N802
    return _probability("CR", value)


class Variation(Component):
    """Base class for MOEA/D variation operators.

    A variation component receives the parent row of every subproblem, the
    subproblem indices to vary and one parent pool per subproblem.  It returns
    one child row per subproblem in the same order.

    Notes
    -----
    A custom subclass implements :meth:`make`.  The pools hold subproblem
    indices into ``x``.  Built-in variations draw two distinct parents per pool
    and pass ``bounds`` unchanged so the run can apply the optimizer repair and
    the final clip and integer rounding at the ask exit.
    """

    _representation_requirement = RepresentationSpec(kind="vector")

    @abstractmethod
    def make(
        self,
        x: np.ndarray,
        subproblems: np.ndarray,
        parent_pools: Any,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return one child row per subproblem.

        Parameters
        ----------
        x : np.ndarray
            Parent rows indexed by subproblem, shape ``(n_subproblems, dim)``.
        subproblems : np.ndarray
            Subproblem indices to vary, shape ``(n_children,)``.
        parent_pools : sequence or mapping
            For each subproblem, the subproblem indices whose parent rows may be
            selected.  A mapping is indexed by subproblem index.
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Lower and upper bounds of the decision variables.
        rng : numpy.random.Generator or None, optional
            Random generator.  ``None`` draws from the generator bound to this
            component.

        Returns
        -------
        np.ndarray
            Child rows, shape ``(len(subproblems), dim)``.
        """
        raise NotImplementedError


register_role(
    Variation,
    Role(
        name="moead_variation",
        methods=(
            RoleMethod(
                name="make",
                parameters=(
                    ParameterSpec("x"),
                    ParameterSpec("subproblems"),
                    ParameterSpec("parent_pools"),
                    ParameterSpec("bounds"),
                    ParameterSpec("rng", default=None),
                ),
                returns="one child row per subproblem",
            ),
        ),
    ),
)


def _checked_binary_crossover(value: Any) -> Crossover:
    from saealib.algorithm.base import _require_role

    owner = "algorithm.moead.GeneticVariation"
    crossover = cast(Crossover, _require_role(value, "crossover", owner=owner))
    if getattr(crossover, "n_parents", None) != 2:
        raise ConfigurationError(
            f"{owner} requires a binary crossover with n_parents=2, got "
            f"{_component_name(crossover)} with "
            f"n_parents={getattr(crossover, 'n_parents', None)!r}"
        )
    return crossover


@register("algorithm.moead.GeneticVariation")
class GeneticVariation(Variation):
    """MOEA/D variation using a GA crossover followed by a GA mutation.

    Parameters
    ----------
    crossover : saealib.crossover.Crossover
        Binary crossover operator with ``n_parents == 2``.  For every
        subproblem two distinct parents are drawn from its pool.  One uniform
        gate per subproblem is compared with ``crossover.prob``: gated rows are
        crossed in one batch and keep child 0 of their group, while ungated
        rows copy parent 0 without calling the crossover operator.
    mutation : saealib.mutation.Mutation
        Mutation operator applied to all children after crossover.
    """

    _child_roles: ClassVar[dict[str, str]] = {
        "crossover": "crossover",
        "mutation": "mutation",
    }

    def __init__(self, crossover: Any, mutation: Any) -> None:
        from saealib.algorithm.base import _require_role

        self.crossover: Crossover = _checked_binary_crossover(crossover)
        self.mutation: Mutation = cast(
            Mutation,
            _require_role(
                mutation, "mutation", owner="algorithm.moead.GeneticVariation"
            ),
        )

    def check_problem(
        self, problem: Any, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Check that both children still carry their declared roles.

        Parameters
        ----------
        problem : ProblemView
            Bound problem; unused.
        population_size : int or None
            Current population row count; unused.

        Returns
        -------
        tuple of Diagnostic
            One error diagnostic per invalid child, including a crossover that
            is not binary (``n_parents != 2``).
        """
        del problem, population_size
        from saealib.algorithm.base import _require_role

        diagnostics: list[Diagnostic] = []
        for name, role in (
            ("crossover", "crossover"),
            ("mutation", "mutation"),
        ):
            try:
                child = _require_role(
                    getattr(self, name, None),
                    role,
                    owner="algorithm.moead.GeneticVariation",
                )
                if name == "crossover" and getattr(child, "n_parents", None) != 2:
                    raise ConfigurationError(
                        "algorithm.moead.GeneticVariation requires a binary "
                        "crossover with n_parents=2, got "
                        f"{_component_name(child)} with "
                        f"n_parents={getattr(child, 'n_parents', None)!r}"
                    )
            except ConfigurationError as error:
                diagnostics.append(_error_diagnostic(str(error)))
        return tuple(diagnostics)

    def make(
        self,
        x: np.ndarray,
        subproblems: np.ndarray,
        parent_pools: Any,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Cross and mutate one child per subproblem.

        Parameters
        ----------
        x : np.ndarray
            Parent rows indexed by subproblem, shape ``(n_subproblems, dim)``.
        subproblems : np.ndarray
            Subproblem indices to vary, shape ``(n_children,)``.
        parent_pools : sequence or mapping
            Parent subproblem indices allowed for each child.
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Lower and upper bounds forwarded to the operators.
        rng : numpy.random.Generator or None, optional
            Random generator used for parent selection, the per-subproblem
            crossover gate draw, and, when given, forwarded to the operators.

        Returns
        -------
        np.ndarray
            Child rows, shape ``(len(subproblems), dim)``.
        """
        explicit = rng is not None
        parents, indices, selected_pools = _variation_inputs(
            x, subproblems, parent_pools, owner="algorithm.moead.GeneticVariation"
        )
        dimension = parents.shape[1]
        if not len(indices):
            return np.empty((0, dimension), dtype=float)
        selection_rng = _operator_rng(self, rng)
        picks = _parent_pairs(parents, selected_pools, selection_rng)
        operator_rng = rng if explicit else None
        from saealib.algorithm.base import _require_role

        crossover = _checked_binary_crossover(self.crossover)
        _require_role(
            self.mutation, "mutation", owner="algorithm.moead.GeneticVariation"
        )
        mutation_operator = self.mutation
        mutation_bounds = cast(tuple[np.ndarray, np.ndarray], bounds)
        child_slots = np.arange(crossover.n_children) % 2
        crossed_full = np.asarray(parents[picks[:, child_slots]], dtype=float)
        gate = selection_rng.random(len(indices)) < crossover.prob
        if gate.any():
            parent_groups = parents[picks[gate]]
            crossed = np.asarray(
                crossover.crossover_batch(parent_groups, bounds, rng=operator_rng)
            )
            gated = int(gate.sum())
            if (
                crossed.ndim != 3
                or crossed.shape[0] != gated
                or crossed.shape[1] not in (1, crossover.n_children)
                or crossed.shape[2] != dimension
            ):
                raise ValidationError(
                    "algorithm.moead.GeneticVariation crossover returned shape "
                    f"{crossed.shape}; expected ({gated}, {crossover.n_children}, "
                    f"{dimension}) or ({gated}, 1, {dimension})"
                )
            crossed_full[gate] = crossed
        post_crossover = np.asarray(
            crossover.post_crossover_batch(
                crossed_full,
                parents[picks],
                _operator_rng(crossover, operator_rng),
                None,
            ),
            dtype=float,
        )
        expected_shape = (len(indices), crossover.n_children, dimension)
        if post_crossover.shape != expected_shape:
            raise ValidationError(
                "algorithm.moead.GeneticVariation crossover post-hook returned shape "
                f"{post_crossover.shape}; expected {expected_shape}"
            )
        children = post_crossover[:, 0, :]
        mutated = np.asarray(
            mutation_operator.mutate_batch(children, mutation_bounds, rng=operator_rng)
        )
        if mutated.shape != (len(indices), dimension):
            raise ValidationError(
                "algorithm.moead.GeneticVariation mutation returned shape "
                f"{mutated.shape}; expected {(len(indices), dimension)}"
            )
        return np.asarray(
            mutation_operator.post_mutation_batch(
                mutated,
                mutation_bounds,
                _operator_rng(mutation_operator, operator_rng),
                None,
            ),
            dtype=float,
        )


@register("algorithm.moead.DifferentialVariation")
class DifferentialVariation(Variation):
    """MOEA/D-DE variation with its own difference vector formula.

    For every subproblem, two distinct parents ``a`` and ``b`` are drawn from
    its pool, the mutant is ``x_subproblem + F * (x_a - x_b)``, binomial
    crossover with rate ``CR`` keeps a forced coordinate ``j_rand`` from the
    mutant, and the trial is clipped to the bounds before the optional mutation.

    Parameters
    ----------
    mutation : saealib.mutation.Mutation or None, optional
        Mutation applied after clipping, or ``None`` for no mutation.
    F : float, optional
        Finite differential weight ``>= 0``, default 0.5.
    CR : float, optional
        Binomial crossover rate in ``[0, 1]``, default 1.0.

    Notes
    -----
    ``F`` and ``CR`` are declared runtime parameters and validated when set.
    """

    _child_roles: ClassVar[dict[str, str]] = {"mutation": "mutation"}
    _optional_children: ClassVar[tuple[str, ...]] = ("mutation",)

    def __init__(
        self,
        mutation: Any = None,
        *,
        F: float = 0.5,  # noqa: N803
        CR: float = 1.0,  # noqa: N803
    ) -> None:
        from saealib.algorithm.base import _require_role

        checked_mutation: Mutation | None = None
        if mutation is not None:
            checked_mutation = cast(
                Mutation,
                _require_role(
                    mutation,
                    "mutation",
                    owner="algorithm.moead.DifferentialVariation",
                ),
            )
        f_value, cr_value = self._checked_constants(F, CR)
        self.mutation: Mutation | None = checked_mutation
        self.F = f_value
        self.CR = cr_value

    @staticmethod
    def _checked_constants(F: Any, CR: Any) -> tuple[float, float]:  # noqa: N803
        return _checked_F(F), _checked_CR(CR)

    @updates("F", "CR")
    def _change_constants(self, F: float, CR: float) -> None:  # noqa: N803
        f_value, cr_value = self._checked_constants(F, CR)
        self.F = f_value
        self.CR = cr_value

    def check_problem(
        self, problem: Any, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Check the mutation role and the current ``F`` and ``CR`` values.

        Parameters
        ----------
        problem : ProblemView
            Bound problem; unused.
        population_size : int or None
            Current population row count; unused.

        Returns
        -------
        tuple of Diagnostic
            One error diagnostic per invalid child or parameter.
        """
        del problem, population_size
        from saealib.algorithm.base import _require_role

        diagnostics: list[Diagnostic] = []
        if self.mutation is not None:
            try:
                _require_role(
                    self.mutation,
                    "mutation",
                    owner="algorithm.moead.DifferentialVariation",
                )
            except ConfigurationError as error:
                diagnostics.append(_error_diagnostic(str(error)))
        try:
            self._checked_constants(self.F, self.CR)
        except ValidationError as error:
            diagnostics.append(_error_diagnostic(str(error)))
        return tuple(diagnostics)

    def make(
        self,
        x: np.ndarray,
        subproblems: np.ndarray,
        parent_pools: Any,
        bounds: tuple[np.ndarray, np.ndarray] | None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Make one differential child per subproblem.

        Parameters
        ----------
        x : np.ndarray
            Parent rows indexed by subproblem, shape ``(n_subproblems, dim)``.
        subproblems : np.ndarray
            Subproblem indices to vary, shape ``(n_children,)``.
        parent_pools : sequence or mapping
            Parent subproblem indices allowed for each child.
        bounds : tuple of (np.ndarray, np.ndarray) or None
            Lower and upper bounds used for clipping and mutation.
        rng : numpy.random.Generator or None, optional
            Random generator used for parent selection and the binomial trial,
            and forwarded to the mutation when given.

        Returns
        -------
        np.ndarray
            Child rows, shape ``(len(subproblems), dim)``.
        """
        explicit = rng is not None
        f_value, cr_value = self._checked_constants(self.F, self.CR)
        parents, indices, selected_pools = _variation_inputs(
            x, subproblems, parent_pools, owner="algorithm.moead.DifferentialVariation"
        )
        dimension = parents.shape[1]
        if not len(indices):
            return np.empty((0, dimension), dtype=float)
        selection_rng = _operator_rng(self, rng)
        picks = _parent_pairs(parents, selected_pools, selection_rng)
        base = parents[indices]
        mutant = base + f_value * (parents[picks[:, 0]] - parents[picks[:, 1]])
        mask = selection_rng.random(mutant.shape) < cr_value
        forced = selection_rng.integers(0, dimension, size=len(indices))
        mask[np.arange(len(indices)), forced] = True
        trial = np.where(mask, mutant, base)
        if bounds is not None:
            trial = _clip_finite(trial, bounds)
        mutation_operator = self.mutation
        if mutation_operator is not None:
            from saealib.algorithm.base import _require_role

            _require_role(
                mutation_operator,
                "mutation",
                owner="algorithm.moead.DifferentialVariation",
            )
            operator_rng = rng if explicit else None
            mutation_bounds = cast(tuple[np.ndarray, np.ndarray], bounds)
            mutated = np.asarray(
                mutation_operator.mutate_batch(trial, mutation_bounds, rng=operator_rng)
            )
            if mutated.shape != (len(indices), dimension):
                raise ValidationError(
                    "algorithm.moead.DifferentialVariation mutation returned shape "
                    f"{mutated.shape}; expected {(len(indices), dimension)}"
                )
            trial = mutation_operator.post_mutation_batch(
                mutated,
                mutation_bounds,
                _operator_rng(mutation_operator, operator_rng),
                None,
            )
        return np.asarray(trial, dtype=float)
