"""Evolution-strategy algorithm assembled from recombination and adaptation parts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from saealib._argument_checks import _positive_int
from saealib._component_names import _component_name
from saealib.algorithm.base import Algorithm, _driver_bounds, _require_role
from saealib.algorithm.es import (
    Covariance,
    CSAStepSize,
    DominantRecombination,
    IntermediateRecombination,
    OneFifthStepSize,
    Recombination,
    SelfAdaptationStepSize,
    StepSize,
    WeightedRecombination,
    _normalized_weights,
    _positive_finite,
)
from saealib.component.parameters import updates
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, Population, PopulationAttribute
from saealib.problem import Problem
from saealib.problem._view import ProblemView
from saealib.registry import register
from saealib.space._representation import RepresentationSpec
from saealib.survivor_selection import (
    OffspringTruncation,
    SurvivorSelection,
)

if TYPE_CHECKING:
    from saealib.comparator import Comparator
    from saealib.feedback import FeedbackResult


_STEP_SIZE_COLUMN = "step_size"


def _initial_step_value(initial_step: Any) -> float | None:
    """Return a validated positive initial step or ``None``."""
    if initial_step is None:
        return None
    return _positive_finite("initial_step", initial_step)


def _step_size_attribute(dim: int) -> PopulationAttribute:
    """Return the population column that stores one row's step sizes."""
    return PopulationAttribute(_STEP_SIZE_COLUMN, np.float64, (int(dim),), np.nan)


def _ensure_step_size_column(collection: Population, dim: int) -> None:
    """Add the step-size column to a newly created collection when missing."""
    if _STEP_SIZE_COLUMN not in collection.schema:
        collection.add_columns([_step_size_attribute(dim)])


def _families(
    parent_count: int,
    n_offspring: int,
    rho: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return ``n_offspring`` parent-family index rows of length ``rho``."""
    if rho == parent_count:
        return np.tile(np.arange(parent_count, dtype=np.intp), (n_offspring, 1))
    if rho == 1:
        return rng.integers(0, parent_count, size=(n_offspring, 1), dtype=np.intp)
    draws = rng.random((n_offspring, parent_count))
    family = np.argsort(draws, axis=1, kind="stable")[:, :rho]
    family.sort(axis=1)
    return family.astype(np.intp, copy=False)


def _validated_weights(weights: Any, count: int, *, owner: str) -> np.ndarray:
    """Return normalized non-negative weights of length ``count``."""
    try:
        normalized = _normalized_weights(weights)
    except ValidationError as error:
        raise ValidationError(f"{owner} {error}") from error
    if normalized.shape != (count,):
        raise ValidationError(
            f"{owner} must return {count} finite non-negative weight(s), got shape "
            f"{normalized.shape}"
        )
    return normalized


def _weights_for(component: Recombination, count: int) -> np.ndarray:
    """Return recombination weights for ``count`` parents."""
    method = getattr(component, "weights_for", None)
    if not callable(method):
        return np.full(count, 1.0 / count, dtype=float)
    return _validated_weights(
        method(count), count, owner=f"{_component_name(component)}.weights_for()"
    )


@register("algorithm.ES")
class ES(Algorithm):
    """Evolution strategy with selectable recombination, step-size and selection.

    The algorithm reproduces ``(mu, lambda)``, ``(mu + lambda)``,
    ``(mu/rho, lambda)`` and ``(1 + 1)`` evolution strategies. It samples
    offspring from recombined parent vectors with Gaussian mutations scaled by
    a step size, then keeps ``mu`` survivors using a shared
    :class:`~saealib.survivor_selection.SurvivorSelection`. The default
    ``OffspringTruncation`` keeps comma selection; pass
    :class:`~saealib.survivor_selection.Truncation` for plus selection.

    Parameters
    ----------
    mu : int
        Positive number of parent positions and survivors.
    lam : int
        Positive number of offspring generated per generation.
    rho : int, optional
        Number of parents recombined into each offspring. Defaults to 1.
    survivor_selection : SurvivorSelection or None, optional
        Survivor selection component. ``None`` uses
        :class:`~saealib.survivor_selection.OffspringTruncation` (comma
        selection); :class:`~saealib.survivor_selection.Truncation` gives plus
        selection.
    recombination : Recombination or None, optional
        Recombination component. ``None`` uses
        :class:`~saealib.algorithm.es.IntermediateRecombination`.
    step_size : StepSize or None, optional
        Step-size proposal and adaptation component. ``None`` uses
        :class:`~saealib.algorithm.es.SelfAdaptationStepSize`.
    covariance : Covariance or None, optional
        Sampling covariance component. ``None`` uses the isotropic identity
        transform. A covariance component supplies the root and inverse
        transforms and receives the selected normalized steps.
    initial_step : float or None, optional
        Positive initial step size. ``None`` uses ``0.3`` times the mean bound
        width.

    Notes
    -----
    ``mu`` and ``lam`` are positive integer runtime parameters. Changing either
    one validates the same combinations as construction. When ``rho == mu``
    every offspring recombines all parents, so ``mu`` cannot change during a
    run. Comma selection requires ``mu < lam``, ``rho <= mu``, and
    ``CSAStepSize`` requires ``rho == mu``. ``OneFifthStepSize`` requires
    ``mu == 1`` and ``lam == 1``.

    Every evaluated or predicted row must carry its own step-size column so
    that selected rows keep their mutation strengths and identities. ``tell()``
    needs at least ``min(mu, lam)`` offspring rows, counting truly evaluated,
    predicted, and fallback-filled rows alike; a smaller partial generation
    raises an explanatory error instead of silently updating from too few rows.
    For plus selection with ``lam < mu`` the minimum is ``lam`` because parent
    rows compete in the selection pool; comma selection requires ``mu < lam``
    and at least ``mu`` offspring rows. Selected predicted or fallback rows
    participate in ranking and adaptation in the same way as evaluated rows;
    the archive keeps their objective provenance. Strategies that request a
    refilling or concurrent ask, such as ``sl.strategy.SteadyState``, are not
    compatible with an evolution strategy.

    References
    ----------
    :cite:`beyer2002essurvey`: Beyer, H.-G., & Schwefel, H.-P. (2002).
    Evolution strategies -- A comprehensive introduction. *Natural Computing*,
    1, 3-52.

    Hansen (2016), *The CMA Evolution Strategy: A Tutorial*, gives the
    cumulative step-size constants used by the Gaussian default formulas.
    """

    _child_roles: ClassVar[Mapping[str, str]] = {
        "survivor_selection": "survivor_selection",
        "recombination": "recombination",
        "step_size": "step_size",
        "covariance": "covariance",
    }
    _optional_children: ClassVar[tuple[str, ...]] = ("covariance",)
    _requires_full_population = False
    _allows_concurrent_asks = False
    _representation_requirement = RepresentationSpec(kind="vector")

    def __init__(
        self,
        mu: int,
        lam: int,
        rho: int = 1,
        *,
        survivor_selection: SurvivorSelection | None = None,
        recombination: Recombination | None = None,
        step_size: StepSize | None = None,
        covariance: Covariance | None = None,
        initial_step: float | None = None,
    ) -> None:
        """Initialize an evolution strategy."""
        super().__init__()
        owner = _component_name(self)
        self.mu = _positive_int("mu", mu)
        self.lam = _positive_int("lam", lam)
        self.rho = _positive_int("rho", rho)
        selection = (
            OffspringTruncation() if survivor_selection is None else survivor_selection
        )
        recombination_part = (
            IntermediateRecombination() if recombination is None else recombination
        )
        step_part = SelfAdaptationStepSize() if step_size is None else step_size
        self.survivor_selection = cast(
            SurvivorSelection,
            _require_role(selection, "survivor_selection", owner=owner),
        )
        self.recombination = cast(
            Recombination,
            _require_role(recombination_part, "recombination", owner=owner),
        )
        self.step_size = cast(
            StepSize, _require_role(step_part, "step_size", owner=owner)
        )
        self.covariance = (
            None
            if covariance is None
            else cast(
                Covariance,
                _require_role(covariance, "covariance", owner=owner),
            )
        )
        self.initial_step = _initial_step_value(initial_step)
        self._es_algorithm_started = False
        self._validate_combination()

    def _validate_sizes(
        self, mu: int, lam: int, rho: int, error_type: type[Exception]
    ) -> None:
        """Refuse size combinations the assembled parts cannot carry out."""
        owner = _component_name(self)
        if rho > mu:
            raise error_type(
                f"{owner} needs rho <= mu so that a family can use distinct "
                f"parents, but rho={rho} and mu={mu}"
            )
        if isinstance(self.survivor_selection, OffspringTruncation) and mu >= lam:
            raise error_type(
                f"{owner} with OffspringTruncation (comma selection) needs "
                f"mu < lam so that offspring compete, but mu={mu} and "
                f"lam={lam}; increase lam above {mu} or use "
                "survivor_selection.Truncation() for plus selection"
            )
        if isinstance(self.step_size, CSAStepSize) and rho != mu:
            raise error_type(
                f"{owner} with CSAStepSize follows one common centre and "
                f"needs rho == mu, but rho={rho} and mu={mu}"
            )
        if self.covariance is not None and rho != mu:
            raise error_type(
                f"{owner} with a covariance component needs rho == mu so that "
                f"the selected rows and parent families match, but rho={rho} "
                f"and mu={mu}; set rho=mu or use covariance=None"
            )
        if isinstance(self.step_size, CSAStepSize) and isinstance(
            self.recombination, DominantRecombination
        ):
            raise error_type(
                f"{owner} with CSAStepSize needs every offspring to start from "
                "one common centre, but DominantRecombination draws each "
                "coordinate from a uniformly chosen parent independently per "
                "offspring; use IntermediateRecombination(), "
                "WeightedRecombination(), or a different step_size"
            )
        if self.covariance is not None and isinstance(
            self.recombination, DominantRecombination
        ):
            raise error_type(
                f"{owner} with a covariance component needs every offspring to "
                "start from one common centre, but DominantRecombination draws "
                "each coordinate from a uniformly chosen parent independently "
                "per offspring; use IntermediateRecombination(), "
                "WeightedRecombination(), or ES without a covariance component"
            )
        if isinstance(self.step_size, OneFifthStepSize) and (mu != 1 or lam != 1):
            raise error_type(
                f"{owner} with OneFifthStepSize implements the (1+1) "
                f"one-fifth rule and needs mu == 1 and lam == 1, but mu={mu} "
                f"and lam={lam}"
            )
        if (
            isinstance(self.recombination, WeightedRecombination)
            and self.recombination.weights is not None
            and len(self.recombination.weights) != rho
        ):
            raise error_type(
                "algorithm.es.WeightedRecombination has "
                f"{len(self.recombination.weights)} weight(s), but rho={rho} "
                "parents form each family"
            )

    def _validate_weight_policy(
        self, mu: int, lam: int, error_type: type[Exception]
    ) -> None:
        """Check recombination weights a strategy derives from its sizes."""
        del mu, lam, error_type

    def _lower_parent_advice(self) -> str:
        """Return how a caller can reduce the required parent count."""
        return "lower rho or mu"

    def _lower_survivor_advice(self) -> str:
        """Return how a caller can reduce the required survivor count."""
        return "lower mu to at most the number of offspring rows"

    def _current_step_value(self, steps: np.ndarray, initial_step: float) -> float:
        """Return a current step size from rows, or ``initial_step``."""
        array = np.asarray(steps, dtype=float)
        valid = array[np.isfinite(array) & (array > 0.0)]
        if not valid.size:
            return initial_step
        return float(np.mean(valid))

    def _validate_combination(self) -> None:
        """Refuse combinations the strategy cannot carry out."""
        self._validate_sizes(self.mu, self.lam, self.rho, ConfigurationError)
        self._validate_weight_policy(self.mu, self.lam, ConfigurationError)

    def _resolved_validation_sizes(self, dim: int) -> tuple[int, int, int]:
        """Return the sizes that a configuration would use for ``dim``."""
        del dim
        return self.mu, self.lam, self.rho

    def _validate_for_dimension(self, dim: int) -> None:
        """Validate the assembled strategy for a problem dimension."""
        mu, lam, rho = self._resolved_validation_sizes(int(dim))
        self._validate_sizes(mu, lam, rho, ValidationError)
        self._validate_weight_policy(mu, lam, ValidationError)

    @updates("mu", "lam")
    def _change_sizes(self, mu: int, lam: int) -> None:
        """Validate and apply runtime changes to ``mu`` and ``lam``."""
        new_mu = _positive_int("mu", mu)
        new_lam = _positive_int("lam", lam)
        if self.rho == self.mu and new_mu != self.mu:
            raise ValidationError(
                f"{_component_name(self)} with rho=mu={self.mu} cannot change mu "
                "during a run because every offspring recombines all mu parents; "
                "change mu before the run or use rho smaller than mu"
            )
        self._validate_sizes(new_mu, new_lam, self.rho, ValidationError)
        self._validate_weight_policy(new_mu, new_lam, ValidationError)
        self.mu = new_mu
        self.lam = new_lam

    def get_required_attrs(self, problem: Problem) -> list[PopulationAttribute]:
        """Return the step-size column stored with each candidate row.

        Parameters
        ----------
        problem : Problem
            The optimization problem.

        Returns
        -------
        list of PopulationAttribute
            One float column of one step size per decision variable.
        """
        return [_step_size_attribute(problem.dim)]

    def on_population_change(
        self,
        population: Population,
        removed: Any,
        added: Any,
    ) -> None:
        """Leave learned adaptation state intact after external row changes.

        Parameters
        ----------
        population : Population
            The population after rows were replaced from outside.
        removed : numpy.ndarray
            Candidate identifiers removed by the change.
        added : numpy.ndarray
            Candidate identifiers added by the change.
        """
        del population, removed, added

    def check_problem(
        self, problem: ProblemView, population_size: int | None
    ) -> tuple[Diagnostic, ...]:
        """Check objectives, bounds, variables, combinations, and live sizes.

        The assembled component tree is validated for this problem dimension,
        including dimension-derived sizes of deferred CMA-ES configurations and
        passive weight positivity, so replacements and parameter changes are
        refused before publication. A live replacement is also refused when
        the current population has fewer rows than the required ``rho``.

        Parameters
        ----------
        problem : ProblemView
            The bound problem.
        population_size : int or None
            Current population row count for a live change, or ``None`` during
            preparation before a population exists.

        Returns
        -------
        tuple of Diagnostic
            One error diagnostic when the problem is not accepted.
        """
        owner = _component_name(self)
        if problem.n_obj != 1:
            return (
                Diagnostic(
                    severity=Severity.ERROR,
                    code="component_protocol_mismatch",
                    message=(
                        f"{owner} optimises one objective (single-objective "
                        f"problems only), and the problem has {problem.n_obj} "
                        "objectives; use a multi-objective algorithm instead"
                    ),
                    path=ContractPath(components=("algorithm",)),
                    resolutions=(
                        "Use a single-objective problem for ES or CMA-ES, or "
                        "use algorithm.GA with comparator.NSGA2() for a "
                        "multi-objective problem.",
                    ),
                ),
            )
        _driver_bounds(cast(Any, problem))
        self._validate_for_dimension(int(problem.dim))
        if problem.categorical_mask.any():
            return (
                Diagnostic(
                    severity=Severity.ERROR,
                    code="component_protocol_mismatch",
                    message=(
                        f"{owner} varies continuous coordinates with Gaussian "
                        "mutations and cannot update categorical variables; "
                        "integer variables are allowed and rounded at the ask exit"
                    ),
                    path=ContractPath(components=("algorithm",)),
                    resolutions=(
                        "Use a continuous or continuous-integer problem, or use a "
                        "different algorithm for categorical variables.",
                    ),
                ),
            )
        if population_size is not None:
            _, _, rho = self._resolved_validation_sizes(int(problem.dim))
            if population_size < rho:
                return (
                    Diagnostic(
                        severity=Severity.ERROR,
                        code="component_protocol_mismatch",
                        message=(
                            f"{owner} needs at least rho={rho} parent rows to "
                            f"form each parent family, but the current population "
                            f"has {population_size} row(s); increase the "
                            f"population to at least {rho} before replacing the "
                            f"algorithm, or {self._lower_parent_advice()}"
                        ),
                        path=ContractPath(components=("algorithm",)),
                        resolutions=(
                            f"Increase the population to at least {rho} rows, or "
                            f"{self._lower_parent_advice()} before replacing the "
                            "algorithm.",
                        ),
                    ),
                )
        return ()

    def _resolved_initial_step(self, problem: Problem) -> float:
        """Return the explicit initial step or 0.3 times the mean bound width."""
        if self.initial_step is not None:
            return self.initial_step
        bounds = _driver_bounds(problem)
        lb, ub = (np.asarray(value, dtype=float) for value in bounds.bounds)
        width = float(np.mean(ub - lb))
        if not math.isfinite(width) or width <= 0.0:
            raise ValidationError(
                f"{_component_name(self)} needs finite positive bound widths to "
                f"derive initial_step, but the mean width is {width!r}; pass "
                "initial_step"
            )
        return 0.3 * width

    def _ensure_adaptation(
        self,
        dim: int,
        mu_eff: float,
        initial_step: float,
        current_step: float | None = None,
    ) -> None:
        """Start unstarted adaptation components with the current or initial step."""
        if not self.step_size.is_started:
            start_step = initial_step if current_step is None else current_step
            self.step_size.start(dim, mu_eff, start_step)
        if self.covariance is None:
            return
        if not self.covariance.is_started:
            self.covariance.start(dim, mu_eff)

    def _weights_for_count(self, count: int) -> np.ndarray:
        """Return recombination weights for ``count`` parent rows."""
        return _weights_for(self.recombination, count)

    def _mu_eff(self) -> float:
        """Return the effective parent count from recombination weights."""
        weights = self._weights_for_count(self.rho)
        value = 1.0 / float(np.sum(weights * weights))
        if not math.isfinite(value) or value <= 0.0:
            raise ValidationError(
                f"{_component_name(self.recombination)} produced invalid "
                "recombination weights"
            )
        return value

    def _parent_steps(
        self,
        population: Population,
        order: np.ndarray,
        dim: int,
        initial_step: float,
    ) -> np.ndarray:
        """Return finite positive step sizes for the selected parent rows."""
        if _STEP_SIZE_COLUMN in population.schema:
            raw = np.asarray(population.get_array(_STEP_SIZE_COLUMN), dtype=float)[
                order
            ].copy()
            if raw.shape != (len(order), dim):
                raise ValidationError(
                    f"population column {_STEP_SIZE_COLUMN!r} has shape "
                    f"{np.asarray(population.get_array(_STEP_SIZE_COLUMN)).shape}; "
                    f"expected (*, {dim})"
                )
        else:
            raw = np.full((len(order), dim), np.nan, dtype=float)
        invalid = ~np.isfinite(raw) | (raw <= 0.0)
        if invalid.any():
            raw[invalid] = initial_step
        return raw

    def _combine_row(
        self,
        parents: np.ndarray,
        expected: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Combine one parent family and validate the resulting row."""
        result = np.asarray(
            self.recombination.combine(parents, rng=rng),
            dtype=float,
        )
        if result.shape != (expected,):
            raise ValidationError(
                f"{_component_name(self.recombination)}.combine() returned shape "
                f"{result.shape}; expected ({expected},)"
            )
        if not np.all(np.isfinite(result)):
            raise ValidationError(
                f"{_component_name(self.recombination)}.combine() returned "
                "non-finite values"
            )
        return result

    def _parent_reference(
        self,
        parent_x: np.ndarray,
        parent_count: int,
    ) -> np.ndarray:
        """Return the weighted reference centre of the parent rows."""
        if parent_count == 0:
            raise ValidationError(
                f"{_component_name(self)} needs parent rows to compute a "
                "generation reference"
            )
        try:
            weights = self._weights_for_count(parent_count)
        except ValidationError:
            if parent_count == self.rho:
                raise
            weights = np.full(parent_count, 1.0 / parent_count, dtype=float)
        return weights @ parent_x

    def _selection_weights(self, count: int) -> np.ndarray:
        """Return weights for selected offspring in ranked order."""
        try:
            return self._weights_for_count(count)
        except ValidationError:
            if count == self.rho:
                raise
            return np.full(count, 1.0 / count, dtype=float)

    def _covariance_matrix(self, value: Any, dim: int, method: str) -> np.ndarray:
        """Return a validated square transform matrix from a covariance part."""
        if self.covariance is None:
            raise ConfigurationError(
                f"{_component_name(self)} has no covariance component"
            )
        matrix = np.asarray(value, dtype=float)
        if matrix.shape != (dim, dim) or not np.all(np.isfinite(matrix)):
            raise ValidationError(
                f"{_component_name(self.covariance)}.{method}() returned shape "
                f"{matrix.shape}; expected a finite ({dim}, {dim}) matrix"
            )
        return matrix

    def ask(
        self,
        population: Population,
        archive: Archive,
        *,
        n_offspring: int | None,
        comparator: Comparator,
    ) -> Population:
        """Return ``lam`` offspring sampled from recombined parents.

        Parameters
        ----------
        population : Population
            Working population; its best ``mu`` evaluated rows are parents.
        archive : Archive
            Working archive, unused by this algorithm.
        n_offspring : int or None
            Requested candidate count, ignored because ``lam`` sets the
            offspring count.
        comparator : Comparator
            Comparator used to rank the parent rows.

        Returns
        -------
        Population
            ``lam`` candidates with ``x`` and ``step_size`` columns.
        """
        del archive, n_offspring
        problem = cast(Problem, self.problem)
        dim = int(problem.dim)
        if not len(population):
            candidates = population.empty_like(capacity=0)
            _ensure_step_size_column(candidates, dim)
            return candidates
        parent_count = min(self.mu, len(population))
        order = np.asarray(comparator.rank_population(population), dtype=np.intp)[
            :parent_count
        ]
        if len(order) != parent_count:
            raise ValidationError(
                f"{_component_name(self)} parent ranking returned {len(order)} "
                f"rows for {parent_count} requested parents"
            )
        if self.rho > parent_count:
            raise ValidationError(
                f"{_component_name(self)} needs at least rho={self.rho} parent "
                f"rows to form each parent family, but only {parent_count} "
                "row(s) are available; increase the initial population to at "
                f"least {self.rho}, or {self._lower_parent_advice()}"
            )
        initial_step = self._resolved_initial_step(problem)
        parent_x = np.asarray(population.get_array("x"), dtype=float)[order].copy()
        if parent_x.shape != (parent_count, dim):
            raise ValidationError(
                f"population x column has shape {parent_x.shape}; expected (..., {dim})"
            )
        parent_steps = self._parent_steps(population, order, dim, initial_step)
        contracted = np.asarray(self.step_size.parent_steps(parent_steps), dtype=float)
        if contracted.ndim != 2 or contracted.shape[0] != parent_count:
            raise ValidationError(
                f"{_component_name(self.step_size)}.parent_steps() returned shape "
                f"{contracted.shape}; expected ({parent_count}, k)"
            )
        if contracted.shape[1] == 0:
            raise ValidationError(
                f"{_component_name(self.step_size)}.parent_steps() returned no "
                "step-size columns"
            )
        mu_eff = self._mu_eff()
        start_from_rows = self._es_algorithm_started or self.initial_step is None
        self._ensure_adaptation(
            dim,
            mu_eff,
            initial_step,
            self._current_step_value(parent_steps, initial_step)
            if start_from_rows
            else None,
        )
        self._es_algorithm_started = True
        count = self.lam
        families = _families(parent_count, count, self.rho, self.rng)
        base_x = np.empty((count, dim), dtype=float)
        if self.step_size.uses_parent_steps:
            recombined_steps = np.empty((count, contracted.shape[1]), dtype=float)
        else:
            recombined_steps = np.empty((count, 0), dtype=float)
        for row in range(count):
            family = families[row]
            base_x[row] = self._combine_row(parent_x[family], dim, self.rng)
            if self.step_size.uses_parent_steps:
                recombined_steps[row] = self._combine_row(
                    contracted[family], contracted.shape[1], self.rng
                )
        child_steps = np.asarray(
            self.step_size.propose(recombined_steps, count, dim, rng=self.rng),
            dtype=float,
        )
        if child_steps.shape != (count, dim):
            raise ValidationError(
                f"{_component_name(self.step_size)}.propose() returned shape "
                f"{child_steps.shape}; expected ({count}, {dim})"
            )
        if not np.all(np.isfinite(child_steps)) or np.any(child_steps <= 0.0):
            raise ValidationError(
                f"{_component_name(self.step_size)}.propose() returned non-finite "
                "or non-positive step sizes"
            )
        normal = self.rng.standard_normal((count, dim))
        if self.covariance is None:
            transformed = normal
        else:
            root = self._covariance_matrix(self.covariance.root(), dim, "root")
            transformed = normal @ root.T
        child_x = base_x + child_steps * transformed
        candidates = population.empty_like(capacity=count)
        _ensure_step_size_column(candidates, dim)
        candidates.extend({"x": child_x, _STEP_SIZE_COLUMN: child_steps})
        return candidates

    def _ranked_selected(
        self,
        comparator: Comparator,
        pool: Population,
        survivor_idx: np.ndarray,
        first_child: int,
    ) -> np.ndarray:
        """Return the selected row indices in comparator rank order."""
        if isinstance(self.survivor_selection, OffspringTruncation):
            offspring = pool.extract(np.arange(first_child, len(pool), dtype=np.intp))
            ranked = np.asarray(comparator.rank_population(offspring), dtype=np.intp)
            offsets = np.asarray(survivor_idx, dtype=np.intp) - first_child
            if np.any(offsets < 0) or np.any(offsets >= len(offspring)):
                raise ValidationError(
                    f"{_component_name(self)} comma selection chose a survivor "
                    "outside the offspring rows"
                )
            selected_mask = np.zeros(len(offspring), dtype=bool)
            selected_mask[offsets] = True
            ranked_selected = ranked[selected_mask[ranked]] + first_child
        else:
            ranked = np.asarray(comparator.rank_population(pool), dtype=np.intp)
            selected_mask = np.zeros(len(pool), dtype=bool)
            selected_mask[survivor_idx] = True
            ranked_selected = ranked[selected_mask[ranked]]
        if len(ranked_selected) != len(survivor_idx):
            raise ValidationError(
                f"{_component_name(self)} could not order the selected survivors "
                "from the comparator ranking"
            )
        return ranked_selected.astype(np.intp, copy=False)

    def _covariance_stall_coefficient(self) -> float:
        """Return the step-size component's path stall coefficient."""
        method = getattr(self.step_size, "h_sigma", None)
        if not callable(method):
            return 1.0
        value = method()
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValidationError(
                f"{_component_name(self.step_size)}.h_sigma() must return a "
                f"number in [0, 1], got {value!r}"
            )
        coefficient = float(value)
        if not math.isfinite(coefficient) or coefficient < 0.0 or coefficient > 1.0:
            raise ValidationError(
                f"{_component_name(self.step_size)}.h_sigma() must return a "
                f"number in [0, 1], got {value!r}"
            )
        return coefficient

    def _success_rate(
        self,
        comparator: Comparator,
        pool: Population,
        first_child: int,
    ) -> float | None:
        """Return the fraction of offspring rows better than the best parent."""
        if first_child == 0:
            return None
        children = len(pool) - first_child
        if children <= 0:
            return None
        better = 0
        for row in range(first_child, len(pool)):
            if comparator.compare_population(pool, row, 0) < 0:
                better += 1
        return better / children

    def tell(
        self,
        population: Population,
        offspring: Population,
        feedback: FeedbackResult,
        *,
        comparator: Comparator,
    ) -> Population:
        """Select ``mu`` survivors, adapt step sizes, and return the next population.

        Parameters
        ----------
        population : Population
            Working population before the generation.
        offspring : Population
            Evaluated offspring rows in feedback order.
        feedback : FeedbackResult
            Feedback associated with the offspring.
        comparator : Comparator
            Comparator used to rank parents, offspring and survivors.

        Returns
        -------
        Population
            Next population of ``mu`` survivors with preserved row identities.

        Raises
        ------
        ValidationError
            If fewer than ``min(mu, lam)`` offspring rows arrived, or a
            selection, recombination or adaptation component returns an
            invalid result.

        Notes
        -----
        Every row in ``offspring`` counts toward the minimum, whether it came
        from a true evaluation, a prediction, or a fallback value. For plus
        selection with ``lam < mu`` the minimum is ``lam`` because parent rows
        compete in the selection pool. Selected predicted or fallback rows take
        part in ranking and adaptation exactly like evaluated rows.
        """
        del feedback
        problem = cast(Problem, self.problem)
        dim = int(problem.dim)
        needed = min(self.mu, self.lam)
        if len(offspring) < needed:
            raise ValidationError(
                f"{_component_name(self)} needs at least {needed} offspring "
                f"rows to select {self.mu} survivor(s) (mu={self.mu}, "
                f"lam={self.lam}), but only {len(offspring)} arrived. Evaluate "
                "or predict more offspring rows (raise evaluation_ratio or "
                "evaluate every candidate), use "
                "feedback.ComparatorWorstFallback(), or "
                f"{self._lower_survivor_advice()}"
            )
        if len(population):
            parent_count = min(self.mu, len(population))
            parent_order = np.asarray(
                comparator.rank_population(population), dtype=np.intp
            )[:parent_count]
            parent_rows = population.extract(parent_order)
            parent_x = np.asarray(population.get_array("x"), dtype=float)[
                parent_order
            ].copy()
        else:
            parent_count = 0
            parent_rows = population.empty_like(capacity=0)
            _ensure_step_size_column(parent_rows, int(problem.dim))
            parent_x = np.empty((0, int(problem.dim)), dtype=float)
        pool = population.empty_like(capacity=parent_count + len(offspring))
        _ensure_step_size_column(pool, int(problem.dim))
        pool._extend_internal(parent_rows, preserve_ids=True)
        first_child = parent_count
        pool._extend_internal(offspring, preserve_ids=True)
        if len(pool) < self.mu:
            raise ValidationError(
                f"{_component_name(self)} needs {self.mu} survivor rows, but "
                f"the selection pool has {len(pool)} row(s) from {parent_count} "
                f"parent(s) and {len(offspring)} offspring rows; evaluate or "
                "predict more offspring or reduce mu"
            )
        selected = self.survivor_selection.select(
            pool,
            self.mu,
            rng=None,
            first_child=first_child,
            comparator=comparator,
        )
        survivor_idx = np.asarray(selected)
        if (
            survivor_idx.ndim != 1
            or survivor_idx.dtype.kind not in "iu"
            or len(survivor_idx) != self.mu
        ):
            raise ValidationError(
                f"{_component_name(self.survivor_selection)}.select() returned "
                f"{survivor_idx.shape} row indices for {self.mu} requested "
                f"survivors; expected ({self.mu},)"
            )
        if (
            np.any(survivor_idx < 0)
            or np.any(survivor_idx >= len(pool))
            or len(np.unique(survivor_idx)) != len(survivor_idx)
        ):
            raise ValidationError(
                f"{_component_name(self.survivor_selection)}.select() returned "
                "out-of-range or repeated row indices"
            )
        survivor_idx = survivor_idx.astype(np.intp, copy=False)
        ranked_idx = self._ranked_selected(comparator, pool, survivor_idx, first_child)
        selected_x = np.asarray(pool.get_array("x"), dtype=float)[ranked_idx].copy()
        selected_steps_raw = np.asarray(pool.get_array(_STEP_SIZE_COLUMN), dtype=float)[
            ranked_idx
        ].copy()
        if selected_x.shape != (self.mu, dim):
            raise ValidationError(
                f"{_component_name(self)} selection produced x shape "
                f"{selected_x.shape}; expected ({self.mu}, {dim})"
            )
        initial_step = self._resolved_initial_step(problem)
        mu_eff = self._mu_eff()
        start_from_rows = self._es_algorithm_started or self.initial_step is None
        self._ensure_adaptation(
            int(problem.dim),
            mu_eff,
            initial_step,
            self._current_step_value(selected_steps_raw, initial_step)
            if start_from_rows
            else None,
        )
        self._es_algorithm_started = True
        old_global = self.step_size.current_step_size()
        success = self._success_rate(comparator, pool, first_child)
        need_shift = (
            old_global is not None
            or self.covariance is not None
            or not isinstance(self.step_size, SelfAdaptationStepSize)
        )
        conjugated: np.ndarray | None = None
        weights_selected: np.ndarray | None = None
        normalized_steps: np.ndarray | None = None
        shift: np.ndarray | None = None
        if need_shift:
            if old_global is not None:
                denominator: Any = np.asarray(old_global, dtype=float)
                if denominator.ndim == 0:
                    scalar = float(denominator)
                    if not math.isfinite(scalar) or scalar <= 0.0:
                        raise ValidationError(
                            f"{_component_name(self.step_size)}.current_step_size() "
                            f"returned {old_global!r}; expected a positive finite value"
                        )
                elif (
                    denominator.shape == (dim,)
                    and np.all(np.isfinite(denominator))
                    and np.all(denominator > 0.0)
                ):
                    pass
                else:
                    raise ValidationError(
                        f"{_component_name(self.step_size)}.current_step_size() "
                        "must return a positive scalar or one positive value per "
                        f"variable, got shape {denominator.shape}"
                    )
            else:
                denominator = selected_steps_raw.copy()
                invalid = ~np.isfinite(denominator) | (denominator <= 0.0)
                if invalid.any():
                    denominator[invalid] = initial_step
            if parent_count:
                centre = self._parent_reference(parent_x, parent_count)
            else:
                centre = np.mean(selected_x, axis=0)
            normalized_steps = (selected_x - centre) / denominator
            weights_selected = self._selection_weights(self.mu)
            shift = weights_selected @ normalized_steps
            if self.covariance is None:
                conjugated = shift.copy()
            else:
                inverse = self._covariance_matrix(
                    self.covariance.inverse(), dim, "inverse"
                )
                conjugated = inverse @ shift
        self.step_size.learn(step=conjugated, success=success, mu_eff=mu_eff)
        if self.covariance is not None:
            if normalized_steps is None or weights_selected is None or shift is None:
                raise ValidationError(
                    f"{_component_name(self)} could not compute selected steps "
                    "for the covariance component"
                )
            self.covariance.learn(
                normalized_steps.copy(),
                weights_selected.copy(),
                shift.copy(),
                mu_eff=mu_eff,
                h_sigma=self._covariance_stall_coefficient(),
            )
        next_population = pool.extract(survivor_idx)
        steps_next = np.asarray(
            next_population.get_array(_STEP_SIZE_COLUMN), dtype=float
        ).copy()
        new_global = self.step_size.current_step_size()
        if new_global is not None:
            value = np.asarray(new_global, dtype=float)
            if value.ndim == 0:
                if not math.isfinite(float(value)) or float(value) <= 0.0:
                    raise ValidationError(
                        f"{_component_name(self.step_size)}.current_step_size() "
                        "must be a positive finite value"
                    )
                steps_next = np.full((len(next_population), dim), float(value))
            elif (
                value.shape == (dim,)
                and np.all(np.isfinite(value))
                and np.all(value > 0.0)
            ):
                steps_next = np.tile(value, (len(next_population), 1))
            else:
                raise ValidationError(
                    f"{_component_name(self.step_size)}.current_step_size() must "
                    "return a positive scalar or one positive value per variable, "
                    f"got shape {value.shape}"
                )
        else:
            invalid = ~np.isfinite(steps_next) | (steps_next <= 0.0)
            if invalid.any():
                steps_next[invalid] = initial_step
        next_population.update_array(_STEP_SIZE_COLUMN, steps_next)
        return next_population
