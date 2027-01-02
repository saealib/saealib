"""Generalized differential evolution for multi-objective optimization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from saealib._component_names import _component_name
from saealib.algorithm._de import DE
from saealib.algorithm.de._base import RandomBase
from saealib.algorithm.de._replacement import DominanceReplacement
from saealib.crossover import Binomial
from saealib.exceptions import ConfigurationError
from saealib.registry import register
from saealib.survivor_selection import Truncation

if TYPE_CHECKING:
    from saealib.algorithm.de._base import Base
    from saealib.algorithm.de._control import Control
    from saealib.crossover._crossover import Crossover
    from saealib.survivor_selection import SurvivorSelection


@register("algorithm.GDE3")
class GDE3(DE):
    """Generalized differential evolution with dominance replacement.

    GDE3 uses DE/rand/1/bin by default, lets a child replace its target only
    when it Pareto-dominates the target, keeps both rows when neither dominates,
    and trims an overflow pool with survivor selection.  With the default
    comparator for multi-objective problems that selection is non-dominated
    ranking with crowding distance.

    Parameters
    ----------
    base : saealib.algorithm.de.Base or None, optional
        Donor policy.  Default is :class:`~saealib.algorithm.de.RandomBase`.
    n_differences : int, optional
        Positive number of difference pairs.  Default is ``1``.
    crossover : saealib.crossover.Crossover or None, optional
        One-child crossover.  Default is :class:`~saealib.crossover.Binomial`.
    F : float or None, optional
        Fixed non-negative scale factor, or ``None`` for the DE default or a
        control.
    control : saealib.algorithm.de.Control or None, optional
        Adaptive parameter controller.
    survivor_selection : saealib.survivor_selection.SurvivorSelection or None, optional
        Overflow survivor selection.  Default is
        :class:`~saealib.survivor_selection.Truncation`.
    mutant_repair : saealib.algorithm.de.MutantRepair or saealib.repair.Repair
        or None, optional
        Local donor repair applied before crossover.
    replaced_archive : float, optional
        Non-negative fraction of the population kept as replaced parents.
    population_size : int or None, optional
        Optional positive runtime population size.
    """

    def __init__(
        self,
        base: Base | None = None,
        n_differences: int = 1,
        crossover: Crossover | None = None,
        *,
        F: float | None = None,  # noqa: N803
        control: Control | None = None,
        survivor_selection: SurvivorSelection | None = None,
        mutant_repair: Any = None,
        replaced_archive: float = 0,
        population_size: int | None = None,
    ) -> None:
        super().__init__(
            base=RandomBase() if base is None else base,
            n_differences=n_differences,
            crossover=Binomial() if crossover is None else crossover,
            F=F,
            control=control,
            replacement=DominanceReplacement(),
            survivor_selection=(
                Truncation() if survivor_selection is None else survivor_selection
            ),
            mutant_repair=mutant_repair,
            replaced_archive=replaced_archive,
            population_size=population_size,
        )

    def _validate_specific_graph(self, owner: str) -> None:
        replacement = getattr(self, "replacement", None)
        if not isinstance(replacement, DominanceReplacement):
            raise ConfigurationError(
                f"{owner} fixes replacement to DominanceReplacement, and "
                f"{_component_name(replacement)} cannot replace it"
            )


__all__ = ["GDE3"]
