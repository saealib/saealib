"""Allowlisted randomness findings for the randomness guard and its tests."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AllowlistEntry:
    count: int
    reason: str
    runtime_only: bool = False


PERMANENT: dict[tuple[str, str, str], AllowlistEntry] = {
    (
        "execution/_step_execution.py",
        "_Runtime.__init__",
        "os-entropy",
    ): AllowlistEntry(
        1,
        "an external-ID namespace identifies a run instance; it is not stream "
        "randomness and never enters a plan's logical identity",
    ),
    (
        "execution/_random_streams.py",
        "_fresh_entropy",
        "unseeded-generator",
    ): AllowlistEntry(
        1, "a run or a standalone call without a seed draws fresh entropy here"
    ),
    (
        "_rng.py",
        "<module>",
        "stdlib-random",
    ): AllowlistEntry(
        1, "bridge saves and restores Python's process-global random state"
    ),
    (
        "_rng.py",
        "seeded_global_numpy_random",
        "global-numpy-random",
    ): AllowlistEntry(
        3,
        "bridge seeds and restores NumPy's process-global RNG from the run's generator",
    ),
    (
        "_rng.py",
        "seeded_global_random",
        "stdlib-random",
    ): AllowlistEntry(
        3,
        "bridge saves, seeds, and restores Python's process-global random state",
        runtime_only=True,
    ),
    (
        "algorithm/_pymoo_algorithm.py",
        "_initialize_engine",
        "runtime-creation",
    ): AllowlistEntry(
        1,
        "pymoo builds generators from an integer seed drawn from the run's stream",
        runtime_only=True,
    ),
    (
        "algorithm/_pymoo_algorithm.py",
        "_simulated_population_size",
        "runtime-creation",
    ): AllowlistEntry(
        1,
        "pymoo builds generators from an integer seed drawn from the run's stream",
        runtime_only=True,
    ),
}


PENDING: dict[tuple[str, str, str], AllowlistEntry] = {}
