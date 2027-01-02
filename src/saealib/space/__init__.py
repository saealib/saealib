"""SearchSpace protocol and built-in spaces."""

from saealib.space._object_space import ObjectSpace
from saealib.space._permutation import PermutationSpace
from saealib.space._sequence import SequenceSpace
from saealib.space._services import FeatureEncoder
from saealib.space._space import SearchSpace
from saealib.space._vector import VectorSpace

__all__ = [
    "FeatureEncoder",
    "ObjectSpace",
    "PermutationSpace",
    "SearchSpace",
    "SequenceSpace",
    "VectorSpace",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)
