"""Containers that keep test observations and failure scripts across rollbacks."""

from __future__ import annotations


class StickyList(list):
    _saealib_snapshot_exempt = True


class StickyDict(dict):
    _saealib_snapshot_exempt = True


class StickySet(set):
    _saealib_snapshot_exempt = True


class StickyDefaultDict(dict):
    """Sticky mapping that creates a value with a factory for missing keys."""

    _saealib_snapshot_exempt = True

    def __init__(self, factory, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.factory = factory

    def __missing__(self, key):
        value = self.factory()
        self[key] = value
        return value
