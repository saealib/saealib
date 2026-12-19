"""Loader for component-spec presets and bundled defaults."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import yaml

from saealib.exceptions import ValidationError

_PRESET_KEYS = {
    "schema_version",
    "algorithm",
    "surrogate_manager",
    "strategy",
    "evaluation_planner",
    "feedback_builder",
    "termination",
}


@functools.lru_cache(maxsize=1)
def load_defaults() -> dict[str, Any]:
    """Return the cached bundled defaults mapping."""
    from saealib.defaults.builtin import bundled_defaults

    return bundled_defaults()


def select_preset_name(defaults: dict, problem, algorithm_name: str | None) -> str:
    """Select a preset name using algorithm and problem-shape precedence."""
    if algorithm_name is not None:
        preset_name = defaults["by_algorithm"].get(algorithm_name)
        if preset_name is not None:
            return preset_name
    for rule in defaults["by_problem_shape"]:
        when = rule["when"]
        if all(getattr(problem, key, None) == value for key, value in when.items()):
            return rule["preset"]
    return defaults["fallback"]


def load_preset(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load and validate a user-defined preset.

    Parameters
    ----------
    source : str, Path, or dict
        A path to a YAML file, or an already-parsed preset dict.

    Returns
    -------
    dict
        The validated preset dict.

    Raises
    ------
    ValidationError
        If the source is not a mapping, ``schema_version`` is not 1, or an
        unknown top-level key is present.
    """
    if isinstance(source, str | Path):
        preset = yaml.safe_load(Path(source).read_text("utf-8"))
    else:
        preset = source
    if not isinstance(preset, dict):
        raise ValidationError(f"Preset must be a mapping, got {type(preset).__name__}.")
    schema_version = preset.get("schema_version")
    if schema_version is not None and schema_version != 1:
        raise ValidationError(f"Unsupported preset schema_version: {schema_version!r}.")
    preset = dict(preset)
    unknown = set(preset) - _PRESET_KEYS
    if unknown:
        raise ValidationError(
            f"Unknown preset key(s): {sorted(unknown)}. Allowed keys: "
            f"{sorted(_PRESET_KEYS)}."
        )
    return preset


def dump_preset(preset: dict[str, Any], path: str | Path) -> Path:
    """Write a preset dict to a YAML file.

    Parameters
    ----------
    preset : dict
        The preset dict to write. ``schema_version: 1`` is added if absent.
    path : str or Path
        Destination file path. The ``.yaml`` extension is added if absent.

    Returns
    -------
    Path
        The path the preset was written to.
    """
    p = Path(path)
    if not p.suffix:
        p = p.with_suffix(".yaml")
    preset = load_preset(preset)
    preset = {"schema_version": preset.get("schema_version", 1), **preset}
    p.write_text(yaml.safe_dump(preset, sort_keys=False), encoding="utf-8")
    return p
