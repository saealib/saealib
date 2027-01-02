"""Parameter-control parts and roles for differential evolution."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._argument_checks import _positive_int, _positive_probability, _probability
from saealib.algorithm.de._helpers import _checked_bool
from saealib.component.base import Component
from saealib.component.roles import (
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.exceptions import ValidationError
from saealib.registry import register

if TYPE_CHECKING:
    from saealib.comparator import Comparator
    from saealib.population import Population

_F_COLUMN = "F"
_CR_COLUMN = "CR"
_INITIAL_F = 0.5
_INITIAL_CR = 0.9
_JDE_LOWER_F = 0.1
_JDE_SPAN_F = 0.9
_CODE_SETTINGS = ((1.0, 0.1), (1.0, 0.9), (0.8, 0.2))
_SADE_INITIAL_F = 0.5
_SADE_INITIAL_CR = 0.5
_SADE_F_STD = 0.3
_SADE_CR_STD = 0.1


def _weighted_lehmer(values: np.ndarray, weights: np.ndarray) -> float:
    denominator = float(np.sum(weights * values))
    if denominator > 0.0:
        return float(np.sum(weights * values**2) / denominator)
    return float(np.mean(values))


def _checked_target_indices(population: Population, parent_indices: Any) -> np.ndarray:
    indices = np.asarray(parent_indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise ValidationError(
            "parent_indices must be a one-dimensional integer array with one "
            "entry per child"
        )
    targets = indices.astype(np.intp, copy=False)
    if len(targets) and (np.min(targets) < 0 or np.max(targets) >= len(population)):
        raise ValidationError(f"parent_indices must lie in [0, {len(population)})")
    return targets


def _checked_learning_arrays(
    population: Population,
    offspring: Population,
    parent_indices: Any,
    F: Any,  # noqa: N803
    CR: Any,  # noqa: N803
    accepted: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = len(offspring)
    targets = _checked_target_indices(population, parent_indices)
    if targets.shape != (count,):
        raise ValidationError(
            "parent_indices must hold one target index per offspring row; got "
            f"{len(targets)} for {count} offspring"
        )
    f_values = np.asarray(F, dtype=float)
    cr_values = np.asarray(CR, dtype=float)
    accepted_values = np.asarray(accepted)
    if f_values.shape != (count,):
        raise ValidationError("F must hold one value per offspring row")
    if cr_values.shape != (count,):
        raise ValidationError("CR must hold one value per offspring row")
    if accepted_values.shape != (count,):
        raise ValidationError("accepted must hold one value per offspring row")
    if not np.all(np.isfinite(f_values)) or np.any(f_values < 0.0):
        raise ValidationError("F values must be finite and non-negative")
    if (
        not np.all(np.isfinite(cr_values))
        or np.any(cr_values < 0.0)
        or np.any(cr_values > 1.0)
    ):
        raise ValidationError("CR values must be finite and in [0, 1]")
    if accepted_values.dtype.kind != "b":
        raise ValidationError("accepted must be a boolean mask")
    return targets, f_values, cr_values, accepted_values


def _success_mask_and_gains(
    component: Component,
    population: Population,
    offspring: Population,
    targets: np.ndarray,
    accepted: np.ndarray,
    comparator: Comparator,
) -> tuple[np.ndarray, np.ndarray]:
    from saealib.algorithm.de._replacement import (
        _compare_rows,
        _direction_of,
        _recorded_strict_outcome,
    )

    count = len(offspring)
    if count == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=float)
    direction = _direction_of(component, comparator)
    better = np.zeros(count, dtype=bool)
    for row in range(count):
        if not accepted[row]:
            continue
        recorded = _recorded_strict_outcome(
            offspring, row, population, int(targets[row])
        )
        if recorded is not None:
            better[row] = recorded
            continue
        sign = _compare_rows(
            offspring,
            row,
            population,
            int(targets[row]),
            comparator,
            direction,
        )
        better[row] = sign < 0
    success = accepted & better
    gains = np.zeros(count, dtype=float)
    if "f" not in offspring.schema or "f" not in population.schema:
        return success, gains
    off_values = np.asarray(offspring.get_array("f"), dtype=float)
    pop_values = np.asarray(population.get_array("f"), dtype=float)
    if (
        off_values.ndim != 2
        or pop_values.ndim != 2
        or off_values.shape[1] != pop_values.shape[1]
        or off_values.shape[1] == 0
    ):
        return success, gains
    n_obj = off_values.shape[1]
    if direction is None:
        factor = np.ones(n_obj, dtype=float)
    else:
        raw = np.asarray(direction, dtype=float)
        factor = -raw if len(raw) == n_obj else np.ones(n_obj, dtype=float)
    delta = factor * (pop_values[targets] - off_values)
    positive = np.maximum(delta, 0.0)
    gains = positive[:, 0] if n_obj == 1 else positive.sum(axis=1)
    gains = np.where(np.isfinite(gains) & success, gains, 0.0)
    return success, gains


class Control(Component):
    """Base class for a differential-evolution parameter controller.

    A control part samples a mutation scale and crossover rate for each child
    and learns from the evaluated children of one generation.  Values travel
    with the candidate rows in the ``F`` and ``CR`` population columns, so
    every returned child keeps its sampled values beside the candidate;
    ``DE`` and ``EnsembleDE`` require complete feedback batches.
    """

    @abstractmethod
    def sample(
        self,
        population: Population,
        parent_indices: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return per-child scale factors and crossover rates.

        Parameters
        ----------
        population : Population
            Working parent population.
        parent_indices : np.ndarray
            Target parent row index for each child, shape ``(m,)``.
        rng : np.random.Generator
            Random stream of the differential-evolution run.

        Returns
        -------
        tuple of np.ndarray
            ``F`` and ``CR`` arrays, each of shape ``(m,)``.
        """

    @abstractmethod
    def learn(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        CR: np.ndarray,  # noqa: N803
        accepted: np.ndarray,
        comparator: Comparator,
    ) -> None:
        """Update the controller from the children of one generation.

        Parameters
        ----------
        population : Population
            Parent population used to propose the children.
        offspring : Population
            Evaluated children received from feedback, in feedback order.
        parent_indices : np.ndarray
            Target parent row index for each child row.
        F : np.ndarray
            Scale factor carried by each child.
        CR : np.ndarray
            Crossover rate carried by each child.
        accepted : np.ndarray
            Boolean mask marking children present in the returned population.
        comparator : Comparator
            Comparator of the optimization run.
        """


register_role(
    Control,
    Role(
        name="control",
        methods=(
            RoleMethod(
                name="sample",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("parent_indices"),
                    ParameterSpec("rng", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="the F and CR arrays, one value per child",
            ),
            RoleMethod(
                name="learn",
                parameters=(
                    ParameterSpec("population"),
                    ParameterSpec("offspring"),
                    ParameterSpec("parent_indices", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("F", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("CR", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("accepted", kind=ParameterKind.KEYWORD_ONLY),
                    ParameterSpec("comparator", kind=ParameterKind.KEYWORD_ONLY),
                ),
                returns="nothing; the controller updates its own attributes",
            ),
        ),
    ),
)


@register("algorithm.de.JDEControl")
class JDEControl(Control):
    """Per-solution self-adaptation of ``F`` and ``CR`` from jDE.

    Each target row inherits the ``F`` and ``CR`` values carried by its
    population row, using ``0.5`` and ``0.9`` when the columns hold no value.
    With probability ``tau_f`` the scale is redrawn uniformly from
    ``[0.1, 1.0]``; with probability ``tau_cr`` the crossover rate is redrawn
    uniformly from ``[0, 1]``.

    Parameters
    ----------
    tau_f : float, optional
        Probability of redrawing a target row's scale factor. Default is
        ``0.1``.
    tau_cr : float, optional
        Probability of redrawing a target row's crossover rate. Default is
        ``0.1``.

    Notes
    -----
    The sampled values travel in the candidate rows, so an accepted child
    keeps them as its population row values and a rejected child leaves the
    parent's values in place.  The controller keeps no mutable state.
    """

    def __init__(self, tau_f: float = 0.1, tau_cr: float = 0.1) -> None:
        self.tau_f = _probability("tau_f", tau_f)
        self.tau_cr = _probability("tau_cr", tau_cr)

    def sample(
        self,
        population: Population,
        parent_indices: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return updated per-target scales and crossover rates for jDE."""
        targets = _checked_target_indices(population, parent_indices)
        count = len(targets)
        if count == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
        if _F_COLUMN in population.schema:
            inherited_f = np.asarray(population.get_array(_F_COLUMN), dtype=float)
            if inherited_f.shape != (len(population),):
                raise ValidationError("F must hold one value per population row")
            current_f = inherited_f[targets]
        else:
            current_f = np.full(count, _INITIAL_F, dtype=float)
        if _CR_COLUMN in population.schema:
            inherited_cr = np.asarray(population.get_array(_CR_COLUMN), dtype=float)
            if inherited_cr.shape != (len(population),):
                raise ValidationError("CR must hold one value per population row")
            current_cr = inherited_cr[targets]
        else:
            current_cr = np.full(count, _INITIAL_CR, dtype=float)
        current_f = np.where(np.isnan(current_f), _INITIAL_F, current_f)
        current_cr = np.where(np.isnan(current_cr), _INITIAL_CR, current_cr)
        draws = np.asarray(rng.random((4, count)), dtype=float)
        if draws.shape != (4, count):
            raise ValidationError(
                "the random generator returned an unexpected number of uniforms"
            )
        resample_f = draws[0] < self.tau_f
        new_f = _JDE_LOWER_F + _JDE_SPAN_F * draws[1]
        f_values = np.where(resample_f, new_f, current_f)
        resample_cr = draws[2] < self.tau_cr
        cr_values = np.where(resample_cr, draws[3], current_cr)
        if not np.all(np.isfinite(f_values)) or np.any(f_values < 0.0):
            raise ValidationError("sampled F must be finite and non-negative")
        cr_values = np.clip(cr_values, 0.0, 1.0)
        return np.array(f_values, dtype=float), np.array(cr_values, dtype=float)

    def learn(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        CR: np.ndarray,  # noqa: N803
        accepted: np.ndarray,
        comparator: Comparator,
    ) -> None:
        """Validate the learning input; jDE inherits values through the rows."""
        del comparator
        _checked_learning_arrays(population, offspring, parent_indices, F, CR, accepted)


@register("algorithm.de.JADEControl")
class JADEControl(Control):
    """Adaptive parameter control for JADE.

    The controller keeps one crossover mean ``mu_cr`` and one scale location
    ``mu_f``, both initialized to ``0.5``.  Candidate crossover rates are drawn
    from a normal distribution with standard deviation ``0.1`` and clipped to
    ``[0, 1]``.  Candidate scales are drawn from a Cauchy distribution with
    scale ``0.1``, truncated above at ``1``, and redrawn until positive.

    Parameters
    ----------
    c : float, optional
        Adaptation rate in ``(0, 1]``. Default is ``0.1``.

    Notes
    -----
    A successful child is an accepted child that is strictly better than its
    target under the run comparator.  Updates use the arithmetic mean of
    successful crossover rates and the Lehmer mean of successful scales.
    """

    def __init__(self, c: float = 0.1) -> None:
        self.c = _positive_probability("c", c)
        self.mu_f = _INITIAL_F
        self.mu_cr = _INITIAL_F

    def sample(
        self,
        population: Population,
        parent_indices: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw per-child scales and crossover rates around the current means."""
        targets = _checked_target_indices(population, parent_indices)
        count = len(targets)
        if count == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
        cr_values = np.clip(
            self.mu_cr + 0.1 * np.asarray(rng.standard_normal(count), dtype=float),
            0.0,
            1.0,
        )
        f_values = np.zeros(count, dtype=float)
        pending = np.arange(count, dtype=np.intp)
        for _ in range(10000):
            draws = np.asarray(
                self.mu_f + 0.1 * rng.standard_cauchy(size=len(pending)),
                dtype=float,
            )
            if draws.shape != (len(pending),):
                raise ValidationError(
                    "the random generator returned an unexpected number of draws"
                )
            invalid = draws <= 0.0
            f_values[pending[~invalid]] = draws[~invalid]
            pending = pending[invalid]
            if len(pending) == 0:
                break
        else:
            raise ValidationError(
                "JADE scale sampling did not produce a positive value"
            )
        f_values = np.minimum(f_values, 1.0)
        if f_values.shape != (count,) or cr_values.shape != (count,):
            raise ValidationError(
                "the random generator returned an unexpected number of values"
            )
        return np.array(f_values, dtype=float), np.array(cr_values, dtype=float)

    def learn(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        CR: np.ndarray,  # noqa: N803
        accepted: np.ndarray,
        comparator: Comparator,
    ) -> None:
        """Update the two parameter means from strictly improved children."""
        targets, f_values, cr_values, accepted_values = _checked_learning_arrays(
            population, offspring, parent_indices, F, CR, accepted
        )
        success, _ = _success_mask_and_gains(
            self,
            population,
            offspring,
            targets,
            accepted_values,
            comparator,
        )
        if not np.any(success):
            return
        successful_cr = cr_values[success]
        successful_f = f_values[success]
        self.mu_cr = (1.0 - self.c) * self.mu_cr + self.c * float(
            np.mean(successful_cr)
        )
        denominator = float(np.sum(successful_f))
        if denominator > 0.0:
            lehmer = float(np.sum(successful_f**2) / denominator)
            self.mu_f = (1.0 - self.c) * self.mu_f + self.c * lehmer


@register("algorithm.de.SHADEControl")
class SHADEControl(Control):
    """Success-history adaptive parameter control for SHADE.

    The controller keeps ``memory_size`` remembered pairs of successful
    crossover rates and scales, initialized to ``0.5``.  Each child chooses one
    memory slot uniformly and draws its crossover rate from a normal
    distribution around that slot with standard deviation ``0.1`` (clipped to
    ``[0, 1]``) and its scale from a Cauchy distribution with location equal to
    that slot and scale ``0.1`` (truncated at ``1`` and redrawn when not
    positive).

    Parameters
    ----------
    memory_size : int, optional
        Positive number of historical memory slots. Default is ``100``.
    terminal_cr : bool, optional
        When true, use the weighted Lehmer mean for both successful crossover
        rates and scales, store a terminal crossover memory value as ``NaN``
        when the selected cell is already terminal or when every successful
        crossover rate in the generation is zero, and return crossover rate
        ``0`` for candidates that select a terminal cell.  The scale memory is
        updated after every successful generation, including a terminal
        crossover update, and the memory index still advances.  When false,
        keep the weighted arithmetic crossover mean and never store a terminal
        value.  Default is ``False``.

    Notes
    -----
    A generation with successful children updates the next slot in cyclic
    order: the crossover memory receives the weighted mean of successful
    crossover rates and the scale memory receives the weighted Lehmer mean of
    successful scales.  A generation without a strictly improved accepted child
    leaves both memories and the slot counter unchanged.
    """

    def __init__(self, memory_size: int = 100, terminal_cr: bool = False) -> None:
        self.memory_size = _positive_int("memory_size", memory_size)
        self.terminal_cr = _checked_bool("terminal_cr", terminal_cr)
        self.memory_f = np.full(self.memory_size, _INITIAL_F, dtype=float)
        self.memory_cr = np.full(self.memory_size, _INITIAL_F, dtype=float)
        self.memory_index = 0

    def sample(
        self,
        population: Population,
        parent_indices: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw scales and crossover rates from randomly chosen memory slots."""
        targets = _checked_target_indices(population, parent_indices)
        count = len(targets)
        if count == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
        slots = np.asarray(rng.integers(0, self.memory_size, size=count), dtype=np.intp)
        if slots.shape != (count,):
            raise ValidationError(
                "the random generator returned an unexpected number of memory slots"
            )
        if len(slots) and (np.min(slots) < 0 or np.max(slots) >= self.memory_size):
            raise ValidationError(
                "the random generator returned an invalid memory slot"
            )
        means_cr = self.memory_cr[slots]
        means_f = self.memory_f[slots]
        if self.terminal_cr:
            terminal = np.isnan(means_cr)
        else:
            terminal = np.zeros(count, dtype=bool)
        cr_values = np.zeros(count, dtype=float)
        active = ~terminal
        if np.any(active):
            active_count = int(np.sum(active))
            draws = np.asarray(rng.standard_normal(active_count), dtype=float)
            if draws.shape != (active_count,):
                raise ValidationError(
                    "the random generator returned an unexpected number of draws"
                )
            cr_values[active] = np.clip(
                means_cr[active] + 0.1 * draws,
                0.0,
                1.0,
            )
        f_values = np.zeros(count, dtype=float)
        pending = np.arange(count, dtype=np.intp)
        for _ in range(10000):
            draws = np.asarray(
                means_f[pending] + 0.1 * rng.standard_cauchy(size=len(pending)),
                dtype=float,
            )
            if draws.shape != (len(pending),):
                raise ValidationError(
                    "the random generator returned an unexpected number of draws"
                )
            invalid = draws <= 0.0
            f_values[pending[~invalid]] = draws[~invalid]
            pending = pending[invalid]
            if len(pending) == 0:
                break
        else:
            raise ValidationError(
                "SHADE scale sampling did not produce a positive value"
            )
        f_values = np.minimum(f_values, 1.0)
        return np.array(f_values, dtype=float), np.array(cr_values, dtype=float)

    def learn(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        CR: np.ndarray,  # noqa: N803
        accepted: np.ndarray,
        comparator: Comparator,
    ) -> None:
        """Update the next memory slot from strictly improved children."""
        targets, f_values, cr_values, accepted_values = _checked_learning_arrays(
            population, offspring, parent_indices, F, CR, accepted
        )
        success, gains = _success_mask_and_gains(
            self,
            population,
            offspring,
            targets,
            accepted_values,
            comparator,
        )
        if not np.any(success):
            return
        successful_f = f_values[success]
        successful_cr = cr_values[success]
        success_gains = gains[success]
        total = float(np.sum(success_gains))
        if total > 0.0:
            weights = success_gains / total
        else:
            weights = np.full(len(successful_f), 1.0 / len(successful_f))
        mean_cr = float(np.sum(weights * successful_cr))
        denominator = float(np.sum(weights * successful_f))
        if denominator > 0.0:
            mean_f = float(np.sum(weights * successful_f**2) / denominator)
        else:
            mean_f = float(np.mean(successful_f))
        slot = self.memory_index
        if self.terminal_cr:
            if np.isnan(self.memory_cr[slot]) or float(np.max(successful_cr)) == 0.0:
                self.memory_cr[slot] = np.nan
            else:
                self.memory_cr[slot] = _weighted_lehmer(successful_cr, weights)
        else:
            self.memory_cr[slot] = mean_cr
        self.memory_f[slot] = (
            _weighted_lehmer(successful_f, weights) if self.terminal_cr else mean_f
        )
        self.memory_index = (slot + 1) % self.memory_size


@register("algorithm.de.CoDEControl")
class CoDEControl(Control):
    """Sample control parameters from the composite DE candidate pool.

    Each child draws uniformly from the three fixed parameter settings
    ``(F=1.0, CR=0.1)``, ``(F=1.0, CR=0.9)``, and ``(F=0.8, CR=0.2)``.  The
    controller is stateless; attach a separate instance to every strategy
    variant so each variant selects its own setting for each target.
    """

    def __init__(self) -> None:
        pass

    def sample(
        self,
        population: Population,
        parent_indices: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return one randomly paired scale and crossover rate per child."""
        targets = _checked_target_indices(population, parent_indices)
        count = len(targets)
        if count == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
        raw = np.asarray(
            rng.integers(0, len(_CODE_SETTINGS), size=count), dtype=np.intp
        )
        if (
            raw.shape != (count,)
            or np.any(raw < 0)
            or np.any(raw >= len(_CODE_SETTINGS))
        ):
            raise ValidationError(
                "the random generator returned an invalid parameter setting"
            )
        settings = np.asarray(_CODE_SETTINGS, dtype=float)
        return settings[raw, 0].copy(), settings[raw, 1].copy()

    def learn(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        CR: np.ndarray,  # noqa: N803
        accepted: np.ndarray,
        comparator: Comparator,
    ) -> None:
        """Validate the learning input; composite DE parameter pairing is fixed."""
        del comparator
        _checked_learning_arrays(population, offspring, parent_indices, F, CR, accepted)


@register("algorithm.de.SaDEControl")
class SaDEControl(Control):
    """Adaptive parameter control for one strategy of a SaDE ensemble.

    Scale factors are drawn from a normal distribution with mean ``0.5`` and
    standard deviation ``0.3`` and clipped to ``[0, 1]``.  Crossover rates are
    drawn from a normal distribution around the strategy's median successful
    crossover rate with standard deviation ``0.1``, clipped to ``[0, 1]``.  The
    median during the learning period is ``0.5``; before each generation after
    the learning period it becomes the median of successful crossover rates
    from the last ``learning_period`` generations.  Each strategy variant needs
    its own instance so the medians are kept per variant.

    Parameters
    ----------
    learning_period : int, optional
        Positive number of active generations in the successful crossover-rate
        history window. A generation counts for this control only when the
        variant received at least one child in that generation; wall-clock
        generations without trials for the variant do not enter the window.
        Default is ``50``.
    """

    def __init__(self, learning_period: int = 50) -> None:
        self.learning_period = _positive_int("learning_period", learning_period)
        self.median_cr = _SADE_INITIAL_CR
        self._cr_history: list[np.ndarray] = []

    def sample(
        self,
        population: Population,
        parent_indices: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw per-child scales and crossover rates around the current median."""
        targets = _checked_target_indices(population, parent_indices)
        count = len(targets)
        if count == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
        f_draws = np.asarray(rng.standard_normal(count), dtype=float)
        cr_draws = np.asarray(rng.standard_normal(count), dtype=float)
        if f_draws.shape != (count,) or cr_draws.shape != (count,):
            raise ValidationError(
                "the random generator returned an unexpected number of draws"
            )
        if not np.all(np.isfinite(f_draws)) or not np.all(np.isfinite(cr_draws)):
            raise ValidationError(
                "the random generator returned non-finite normal draws"
            )
        f_values = np.clip(_SADE_INITIAL_F + _SADE_F_STD * f_draws, 0.0, 1.0)
        cr_values = np.clip(self.median_cr + _SADE_CR_STD * cr_draws, 0.0, 1.0)
        return (
            np.array(f_values, dtype=float),
            np.array(cr_values, dtype=float),
        )

    def learn(
        self,
        population: Population,
        offspring: Population,
        *,
        parent_indices: np.ndarray,
        F: np.ndarray,  # noqa: N803
        CR: np.ndarray,  # noqa: N803
        accepted: np.ndarray,
        comparator: Comparator,
    ) -> None:
        """Record successful crossover rates and update the median after LP."""
        del comparator
        _, _, cr_values, accepted_values = _checked_learning_arrays(
            population, offspring, parent_indices, F, CR, accepted
        )
        self._cr_history.append(cr_values[accepted_values].copy())
        if len(self._cr_history) > self.learning_period:
            self._cr_history.pop(0)
        if len(self._cr_history) < self.learning_period:
            return
        successful = [values for values in self._cr_history if len(values) > 0]
        if successful:
            self.median_cr = float(np.median(np.concatenate(successful)))


__all__ = [
    "CoDEControl",
    "Control",
    "JADEControl",
    "JDEControl",
    "SHADEControl",
    "SaDEControl",
]
