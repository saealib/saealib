"""Convert saved experiment documents and trial metadata to current names."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_OLD_KEYS = {"history_channels": "record"}


def _converted_saved_document(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a saved document with old key names converted."""
    converted = dict(document)
    for old, new in _OLD_KEYS.items():
        if old in converted:
            value = converted.pop(old)
            converted.setdefault(new, value)
    return converted
