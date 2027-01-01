"""Assign the public module path to re-exported public classes.

Many public classes are defined in shared implementation modules or private
implementation files and re-exported by the public module of their kind, by
``saealib.core``, or by the root package.  Python keeps the defining module in
``__module__``, so without this assignment their ``repr``, tracebacks, pickles,
and saved configuration specs name an implementation module.  Each defining
module calls :func:`_publish_public_module` with the classes it re-exports
under a public path.
"""

from __future__ import annotations

from collections.abc import Iterable


def _publish_public_module(module_name: str, classes: Iterable[type]) -> None:
    """Set ``__module__`` of public classes re-exported from another module.

    Only classes already defined under the ``saealib`` package are changed, and
    only to the root package or to a public module path without underscore
    components.  Classes whose module is already the target keep their value.
    """
    if module_name != "saealib" and (
        not module_name.startswith("saealib.")
        or any(part.startswith("_") for part in module_name.split("."))
    ):
        raise ValueError(f"{module_name!r} is not a public saealib module")
    for cls in classes:
        if not isinstance(cls, type):
            raise TypeError(f"{cls!r} is not a class")
        current = getattr(cls, "__module__", None)
        if not isinstance(current, str) or not current.startswith("saealib"):
            continue
        if current == module_name:
            continue
        type.__setattr__(cls, "__module__", module_name)
