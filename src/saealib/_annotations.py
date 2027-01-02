"""Read annotations and signatures without evaluating undefined names."""

from __future__ import annotations

import importlib
import inspect
import sys
from collections.abc import Mapping
from typing import Any, cast

annotationlib: Any = None
if sys.version_info >= (3, 14):  # pragma: no cover - version dependent
    annotationlib = importlib.import_module("annotationlib")


def _forwardref_format() -> Any:
    if annotationlib is None:
        return None
    return annotationlib.Format.FORWARDREF


def signature(function: Any, *, follow_wrapped: bool = True) -> inspect.Signature:
    """Return ``inspect.signature`` without evaluating undefined annotations."""
    annotation_format = _forwardref_format()
    if annotation_format is None:
        return inspect.signature(function, follow_wrapped=follow_wrapped)
    return cast(
        inspect.Signature,
        cast(Any, inspect.signature)(
            function,
            follow_wrapped=follow_wrapped,
            annotation_format=annotation_format,
        ),
    )


def class_annotations(cls: type) -> Mapping[str, Any]:
    """Return a class's own annotations without raising on undefined names."""
    annotation_format = _forwardref_format()
    if annotation_format is not None:
        return annotationlib.get_annotations(cls, format=annotation_format)
    namespace = type.__dict__["__dict__"].__get__(cls)
    annotations = namespace.get("__annotations__")
    return annotations if isinstance(annotations, Mapping) else {}


def namespace_annotations(namespace: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the annotations of a class namespace before the class exists."""
    annotation_format = _forwardref_format()
    if annotation_format is not None:
        annotate = annotationlib.get_annotate_from_class_namespace(namespace)
        if annotate is not None:
            annotations = annotationlib.call_annotate_function(
                annotate, annotation_format
            )
            return annotations if isinstance(annotations, Mapping) else {}
    annotations = namespace.get("__annotations__")
    return annotations if isinstance(annotations, Mapping) else {}
