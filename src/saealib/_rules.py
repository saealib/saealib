"""Rules that compare what one component needs with what reaches it.

Every rule returns ``True``, ``False``, or ``None`` when a fact is not known.
"""

from __future__ import annotations

from collections.abc import Collection


def _kind_is_read(reads: Collection[str] | None, kind: str | None) -> bool | None:
    """Return whether predictions of ``kind`` are read as what they are."""
    if reads is not None and not reads:
        return True
    return None if reads is None or kind is None else kind in reads


def _uncertainty_arrives(required: bool, provided: bool | None) -> bool | None:
    """Return whether an uncertainty estimate is there if one is required."""
    return provided if required else True


def _weights_fit(count: int | None, expected: int | None) -> bool | None:
    """Return whether there is one weight for each value they weigh."""
    if count is None:
        return True
    return None if expected is None else count == expected
