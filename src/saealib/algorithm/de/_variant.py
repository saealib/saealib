"""One variant of a differential-evolution ensemble."""

from __future__ import annotations

from typing import ClassVar, cast

from saealib._argument_checks import _finite_min, _positive_int
from saealib._component_names import _component_name
from saealib.algorithm.de._base import Base
from saealib.algorithm.de._control import Control
from saealib.component.base import Component
from saealib.crossover._crossover import Crossover
from saealib.exceptions import ConfigurationError
from saealib.registry import register


def _supports_child_rate(crossover: Crossover) -> bool:
    return callable(getattr(crossover, "_crossover_batch_with_rate", None)) or callable(
        getattr(crossover, "crossover_batch_with_rate", None)
    )


@register("algorithm.de.Variant")
class Variant(Component):
    """Base vector, difference count, crossover, and parameters of one variant.

    A variant is one trial-generation recipe inside
    :class:`~saealib.algorithm.EnsembleDE`.  Its parts follow the same rules
    as the single-variant :class:`~saealib.algorithm.DE`: a fixed scale and a
    per-child crossover rate are supplied without a control, and a control
    supplies both per-child values.

    Parameters
    ----------
    base : saealib.algorithm.de.Base
        Donor policy of the variant.
    n_differences : int
        Positive number of difference pairs.
    crossover : saealib.crossover.Crossover
        One-child crossover that combines a target and its donor.
    F : float or None, optional
        Fixed non-negative scale factor.  ``None`` uses ``0.5`` when no
        ``control`` is given and must be omitted with a ``control``.
    control : saealib.algorithm.de.Control or None, optional
        Adaptive parameter controller of this variant.
    """

    _child_roles: ClassVar[dict[str, str]] = {
        "base": "base",
        "crossover": "crossover",
        "control": "control",
    }
    _optional_children: ClassVar[tuple[str, ...]] = ("control",)

    def __init__(
        self,
        base: Base,
        n_differences: int,
        crossover: Crossover,
        *,
        F: float | None = None,  # noqa: N803
        control: Control | None = None,
    ) -> None:
        super().__init__()
        owner = _component_name(self)
        self.base = cast(Base, _checked_component(base, "base", owner=owner))
        self.n_differences = _positive_int("n_differences", n_differences)
        self.crossover = cast(
            Crossover, _checked_component(crossover, "crossover", owner=owner)
        )
        if (
            getattr(self.crossover, "n_parents", 2) != 2
            or getattr(self.crossover, "n_children", 2) != 1
        ):
            raise ConfigurationError(
                f"{owner} needs a crossover with n_parents=2 and n_children=1, and "
                f"{_component_name(self.crossover)} has n_parents="
                f"{getattr(self.crossover, 'n_parents', None)!r}, n_children="
                f"{getattr(self.crossover, 'n_children', None)!r}"
            )
        checked_control = (
            None
            if control is None
            else cast(Control, _checked_component(control, "control", owner=owner))
        )
        checked_f = None if F is None else _finite_min("F", F, 0.0)
        if checked_control is not None:
            if F is not None:
                raise ConfigurationError(
                    f"{owner} cannot take both F and control: the control supplies "
                    "the scale factor for each child"
                )
            if getattr(self.crossover, "rate", None) is not None:
                raise ConfigurationError(
                    f"{owner} cannot take both a fixed crossover rate and control: "
                    f"{_component_name(self.crossover)} sets rate, and the control "
                    "supplies the crossover rate for each child"
                )
            if not _supports_child_rate(self.crossover):
                raise ConfigurationError(
                    f"{owner} needs a crossover that accepts a per-child rate when "
                    f"control is set, and {_component_name(self.crossover)} does not"
                )
        self.control = checked_control
        self.F = (
            None
            if checked_control is not None
            else (0.5 if checked_f is None else checked_f)
        )


def _checked_component(component: object, role: str, *, owner: str) -> object:
    from saealib.component.roles import roles_of

    if not any(role_name.name == role for role_name in roles_of(type(component))):
        raise ConfigurationError(
            f"{_component_name(component)} cannot take the {role!r} position of "
            f"{owner}: it does not carry the {role!r} role"
        )
    return component


__all__ = ["Variant"]
