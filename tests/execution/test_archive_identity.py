"""Driven archives resolve and keep the identity settings of their space."""

from __future__ import annotations

import importlib
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from test_driver import ScriptedEvaluator
from test_genome_ga_pso_runtime import _PairSwapCrossover
from test_initializer_comparator_runtime import RecordingStrategy

from saealib import (
    GA,
    CrossoverBLXAlpha,
    DirectStrategy,
    GenomeGA,
    MutationUniform,
    Problem,
    RandomInitializer,
    SequenceMutation,
    SequentialSelection,
    Termination,
    TruncationSelection,
    max_gen,
)
from saealib.exceptions import ValidationError
from saealib.execution.driver import _copy_collection
from saealib.execution.driving import Optimizer as DrivenOptimizer
from saealib.execution.driving import StepStatus
from saealib.execution.evaluator import EvaluationQuery
from saealib.execution.initializer import GenomeInitializer
from saealib.execution.initializer import (
    RandomInitializer as DrivenRandomInitializer,
)
from saealib.operators import OrderCrossover, SwapMutation
from saealib.operators.crossover import Crossover
from saealib.operators.mutation import Mutation
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.population.genome import (
    DenseVectorBatch,
    ObjectBatch,
    PermutationBatch,
    VariableLengthBatch,
)
from saealib.space import ObjectSpace, PermutationSpace, SequenceSpace, VectorSpace
from saealib.space.space import RepresentationSpec, ValidationResult
from saealib.strategies.direct import _direct_component


def _vector_problem(atol: float, rtol: float = 0.0) -> Problem:
    space = VectorSpace(2, [-5.0, -5.0], [5.0, 5.0], atol=atol, rtol=rtol)
    return Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def _permutation_problem() -> Problem:
    space = PermutationSpace(4)
    return Problem(
        func=lambda g: np.asarray([float(np.sum(np.asarray(g, dtype=float)))]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


def _sequence_problem() -> Problem:
    space = SequenceSpace(tuple(range(8)), 2, 6)
    return Problem(
        func=lambda g: np.asarray([float(sum(g))]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )


class _ObjectIdentitySpace(ObjectSpace):
    """An object space with exact identity, codec, and cloning services."""

    def __init__(self, values: tuple[str, ...] = tuple("abcdefgh")) -> None:
        super().__init__(RepresentationSpec(kind="sequence"))
        self._values = values
        self._next = 0

        class _Fingerprint:
            def fingerprint(self, genomes: ObjectBatch) -> tuple[object, ...]:
                return tuple(genomes.items)

            def create_index(self) -> dict[object, int]:
                return {}

            def add_to_index(
                self, index: dict[object, int], genomes: ObjectBatch
            ) -> None:
                offset = max(index.values(), default=-1) + 1
                for row, item in enumerate(genomes.items):
                    index.setdefault(item, offset + row)

            def find_matches(
                self, index: dict[object, int], genomes: ObjectBatch
            ) -> np.ndarray:
                return np.asarray(
                    [index.get(item, -1) for item in genomes.items], dtype=np.intp
                )

        class _Codec:
            def encode(self, genomes: ObjectBatch) -> dict[str, object]:
                return {"items": list(genomes.items)}

            def decode(self, payload: dict[str, object]) -> ObjectBatch:
                return ObjectBatch(payload["items"])

        class _Clone:
            def clone(self, genomes: ObjectBatch) -> ObjectBatch:
                return ObjectBatch(list(genomes.items))

        self.services.register("FingerprintService", _Fingerprint())
        self.services.register("GenomeCodec", _Codec())
        self.services.register("CloneService", _Clone())

    @property
    def dim(self) -> int:
        return len(self._values)

    def sample(self, n: int, rng: np.random.Generator | None = None) -> ObjectBatch:
        del rng
        start = self._next
        self._next += n
        return ObjectBatch(
            [self._values[(start + row) % len(self._values)] for row in range(n)]
        )

    def validate(self, genomes: Any) -> ValidationResult:
        if not isinstance(genomes, ObjectBatch):
            raise ValidationError("object space validation requires ObjectBatch")
        return ValidationResult(
            valid_mask=tuple(item in self._values for item in genomes.items)
        )


class _ObjectAdapter:
    """Map object genomes to numeric values for evaluation."""

    def transform(self, genomes: ObjectBatch, request: EvaluationQuery) -> list[float]:
        del request
        return [float(ord(item)) for item in genomes.items]


class _ObjectCrossover(Crossover):
    """Return the first parent once per child to create repeated genomes."""

    def crossover_batch(
        self, parents_batch: Any, bounds: Any = None, rng: Any = None
    ) -> Any:
        del bounds, rng
        return parents_batch

    def crossover_genomes(
        self,
        parents: ObjectBatch,
        *,
        n_pair: int,
        n_parents: int,
        rng: Any = None,
    ) -> ObjectBatch:
        del n_parents, rng
        return ObjectBatch([parents.items[0]] * (n_pair * self.n_children))


class _ObjectMutation(Mutation):
    """Keep the offspring unchanged while dropping bounds requirements."""

    def contract(self) -> Any:
        base = super().contract()
        role = base.ports["mutation"]
        return replace(
            base,
            ports={
                "mutation": replace(
                    role,
                    inputs=tuple(
                        replace(port, required_services=()) for port in role.inputs
                    ),
                )
            },
        )

    def mutate_batch(
        self, candidates_batch: Any, mutate_range: Any = None, rng: Any = None
    ) -> Any:
        del mutate_range, rng
        return candidates_batch

    def mutate_genomes(
        self, candidates: ObjectBatch, *, rng: Any = None, space: Any = None
    ) -> ObjectBatch:
        del rng, space
        return candidates


def _object_problem() -> Problem:
    space = _ObjectIdentitySpace()
    problem = Problem(
        func=lambda x: np.asarray([float(x)]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )
    problem.evaluation_adapter = _ObjectAdapter()
    return problem


def _public_archive(kind: str, problem: Problem) -> Any:
    if kind == "vector":
        algorithm: Any = GA(
            CrossoverBLXAlpha(prob=1.0, alpha=0.4),
            MutationUniform(prob_var=0.5),
            SequentialSelection(),
            TruncationSelection(),
        )
        initializer: Any = RandomInitializer(4, 2, seed=5)
    elif kind == "permutation":
        algorithm = GenomeGA(
            OrderCrossover(),
            SwapMutation(),
            SequentialSelection(),
            TruncationSelection(),
        )
        initializer = GenomeInitializer(4, 2, seed=5)
    elif kind == "sequence":
        algorithm = GenomeGA(
            _PairSwapCrossover(),
            SequenceMutation(alphabet=tuple(range(8)), min_length=2, max_length=6),
            SequentialSelection(),
            TruncationSelection(),
        )
        initializer = GenomeInitializer(4, 2, seed=5)
    else:
        algorithm = GenomeGA(
            _ObjectCrossover(),
            _ObjectMutation(),
            SequentialSelection(),
            TruncationSelection(),
        )
        initializer = GenomeInitializer(4, 2, seed=5)
    optimizer = (
        PublicOptimizer(problem, seed=5)
        .set_algorithm(algorithm)
        .set_initializer(initializer)
        .set_strategy(DirectStrategy())
        .set_termination(Termination(max_gen(0)))
    )
    return optimizer.run().archive


def _driven_archive(kind: str, problem: Problem) -> Any:
    if kind == "object":
        algorithm = GenomeGA(
            _ObjectCrossover(),
            _ObjectMutation(),
            SequentialSelection(),
            TruncationSelection(),
        )._for_driver()
        strategy = _direct_component(n_offspring=2, algorithm=algorithm)
        root = DrivenOptimizer(
            strategy=strategy,
            initializer=GenomeInitializer(4, 2, seed=5),
            termination=max_gen(0),
        )
    else:
        initializer: Any = (
            DrivenRandomInitializer(4, 2, seed=5)
            if kind == "vector"
            else GenomeInitializer(4, 2, seed=5)
        )
        root = DrivenOptimizer(
            strategy=RecordingStrategy(),
            initializer=initializer,
            termination=max_gen(0),
        )
    runtime = _runtime_configured(root, problem, ScriptedEvaluator(), seed=5)
    try:
        assert runtime.step() is not StepStatus.WAITING
        return _copy_collection(runtime.optimization.published.archive)
    finally:
        runtime.close()


def _identity_settings(archive: Any) -> dict[str, Any]:
    return {
        "mode": getattr(archive, "_identity_mode", None),
        "atol": archive.atol,
        "rtol": archive.rtol,
        "key_attr": archive.key_attr,
        "duplicate_policy": archive.duplicate_policy,
    }


def _kept_rows(archive: Any, genomes: list[Any]) -> tuple[int, list[float], list[int]]:
    copied = _copy_collection(archive)
    copied.clear()
    for index, genome in enumerate(genomes):
        row: dict[str, Any] = {
            "genome": genome,
            "f": np.asarray([float(index + 1)]),
            "id": np.int64(100 + index),
        }
        if "x" in copied.schema:
            row["x"] = np.asarray(genome.array, dtype=float).reshape(-1)
        copied.add(**row)
    size = len(copied)
    return (
        size,
        np.asarray(copied.get_array("f")[:size], dtype=float).reshape(-1).tolist(),
        np.asarray(copied.get_array("id")[:size], dtype=np.int64).tolist(),
    )


def _identity_case(
    kind: str,
) -> tuple[Problem, dict[str, Any], list[Any], tuple[Any, ...]]:
    if kind == "vector_exact":
        first = DenseVectorBatch([[1.0, 1.0]])
        near = DenseVectorBatch([[1.0 + 1e-9, 1.0]])
        return (
            _vector_problem(0.0, 0.0),
            {
                "mode": "fingerprint",
                "atol": 0.0,
                "rtol": 0.0,
                "key_attr": "x",
                "duplicate_policy": "keep_first",
            },
            [first, near, first],
            (2, [1.0, 2.0], [100, 101]),
        )
    if kind == "vector_tolerance":
        first = DenseVectorBatch([[1.0, 1.0]])
        near = DenseVectorBatch([[1.0 + 1e-9, 1.0]])
        return (
            _vector_problem(1e-5, 1e-3),
            {
                "mode": "equivalence",
                "atol": 1e-5,
                "rtol": 1e-3,
                "key_attr": "x",
                "duplicate_policy": "keep_first",
            },
            [first, near, first],
            (1, [1.0], [100]),
        )
    if kind == "permutation":
        first = PermutationBatch([[0, 1, 2, 3]])
        other = PermutationBatch([[0, 1, 3, 2]])
        return (
            _permutation_problem(),
            {
                "mode": "fingerprint",
                "atol": 0.0,
                "rtol": 0.0,
                "key_attr": "x",
                "duplicate_policy": "keep_first",
            },
            [first, first, other],
            (2, [1.0, 3.0], [100, 102]),
        )
    if kind == "sequence":
        first = VariableLengthBatch([(0, 1)])
        other = VariableLengthBatch([(1, 0)])
        return (
            _sequence_problem(),
            {
                "mode": "fingerprint",
                "atol": 0.0,
                "rtol": 0.0,
                "key_attr": "x",
                "duplicate_policy": "keep_first",
            },
            [first, first, other],
            (2, [1.0, 3.0], [100, 102]),
        )
    first = ObjectBatch(["a"])
    other = ObjectBatch(["b"])
    return (
        _object_problem(),
        {
            "mode": "fingerprint",
            "atol": 0.0,
            "rtol": 0.0,
            "key_attr": "x",
            "duplicate_policy": "keep_first",
        },
        [first, first, other],
        (2, [1.0, 3.0], [100, 102]),
    )


@pytest.mark.parametrize(
    "kind",
    ["vector_exact", "vector_tolerance", "permutation", "sequence", "object"],
)
def test_driven_archive_identity_matches_public_optimizer_on_each_space(
    kind: str,
) -> None:
    problem, expected_settings, genomes, expected_rows = _identity_case(kind)
    public_kind = "vector" if kind.startswith("vector") else kind
    public_archive = _public_archive(public_kind, problem)
    driven_archive = _driven_archive(public_kind, problem)

    assert _identity_settings(public_archive) == expected_settings
    assert _identity_settings(driven_archive) == expected_settings
    assert _kept_rows(public_archive, genomes) == expected_rows
    assert _kept_rows(driven_archive, genomes) == expected_rows


def test_copied_or_replaced_driven_archive_keeps_identity_settings() -> None:
    problem = _vector_problem(1e-5, 1e-3)
    runtime = _runtime_configured(
        DrivenOptimizer(
            strategy=RecordingStrategy(),
            initializer=DrivenRandomInitializer(4, 2, seed=5),
            termination=max_gen(0),
        ),
        problem,
        ScriptedEvaluator(),
        seed=5,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        original = runtime.optimization.published.archive
        original_equivalence = original._equivalence_service
        original_distance = original._distance_service
        assert _identity_settings(original) == {
            "mode": "equivalence",
            "atol": 1e-5,
            "rtol": 1e-3,
            "key_attr": "x",
            "duplicate_policy": "keep_first",
        }

        replacement = VectorSpace(2, [-5.0, -5.0], [5.0, 5.0], atol=0.5)
        problem.space.services.register(
            "EquivalenceService", replacement.services.require("EquivalenceService")
        )

        copied = _copy_collection(original)
        assert _identity_settings(copied) == _identity_settings(original)
        assert copied._equivalence_service is original_equivalence
        assert copied._distance_service is original_distance
        assert _kept_rows(
            copied,
            [
                DenseVectorBatch([[1.0, 1.0]]),
                DenseVectorBatch([[1.01, 1.0]]),
            ],
        ) == (2, [1.0, 2.0], [100, 101])

        pareto = runtime.optimization.published.pareto_archive
        expected_pareto = {
            "mode": None,
            "atol": 0.0,
            "rtol": 0.0,
            "key_attr": "id",
            "duplicate_policy": "keep_first",
        }
        assert _identity_settings(pareto) == expected_pareto
        copied_pareto = _copy_collection(pareto)
        assert _identity_settings(copied_pareto) == expected_pareto
    finally:
        runtime.close()


def test_object_space_with_identity_service_runs_and_keeps_duplicates_out() -> None:
    public_state = (
        PublicOptimizer(_object_problem(), seed=5)
        .set_algorithm(
            GenomeGA(
                _ObjectCrossover(),
                _ObjectMutation(),
                SequentialSelection(),
                TruncationSelection(),
            )
        )
        .set_initializer(GenomeInitializer(8, 8, seed=5))
        .set_strategy(DirectStrategy())
        .set_termination(Termination(max_gen(1)))
        .run()
    )

    driven_problem = _object_problem()
    driven_algorithm = GenomeGA(
        _ObjectCrossover(),
        _ObjectMutation(),
        SequentialSelection(),
        TruncationSelection(),
    )._for_driver()
    driven_strategy = _direct_component(n_offspring=2, algorithm=driven_algorithm)
    runtime = _runtime_configured(
        DrivenOptimizer(
            strategy=driven_strategy,
            initializer=GenomeInitializer(8, 8, seed=5),
            termination=max_gen(1),
        ),
        driven_problem,
        ScriptedEvaluator(),
        seed=5,
    )
    try:
        charged = 0
        for _ in range(20):
            status = runtime.step()
            if status is StepStatus.WAITING:
                continue
            charged = runtime.ledger.charged
            if status is StepStatus.FINISHED:
                break
        assert status is StepStatus.FINISHED
        driven_items = runtime.optimization.published.archive.genomes.items
        public_items = public_state.archive.genomes.items
        assert driven_items == tuple("abcdefgh")
        assert public_items == driven_items
        assert len(driven_items) == len(set(driven_items))
        assert len(public_items) == len(set(public_items))
        assert set(driven_items) == set(public_items)
        assert charged > len(driven_items)
    finally:
        runtime.close()


def test_service_less_object_space_keeps_keep_first_service_error() -> None:
    space = ObjectSpace(RepresentationSpec(kind="sequence"))
    problem = Problem(
        func=lambda x: np.asarray([0.0]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )
    with pytest.raises(ValidationError, match="FingerprintService"):
        _runtime_configured(
            DrivenOptimizer(
                strategy=RecordingStrategy(),
                initializer=DrivenRandomInitializer(4, 2, seed=5),
                termination=max_gen(0),
            ),
            problem,
            ScriptedEvaluator(),
            seed=5,
        )


def test_driven_archive_adds_ten_thousand_rows_through_fingerprint_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive_module = importlib.import_module("saealib.population.archive")

    def fail_tree(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("exact identity must not construct Archive cKDTree")

    monkeypatch.setattr(archive_module, "cKDTree", fail_tree)
    runtime = _runtime_configured(
        DrivenOptimizer(
            strategy=RecordingStrategy(),
            initializer=DrivenRandomInitializer(4, 2, seed=5),
            termination=max_gen(0),
        ),
        _vector_problem(0.0, 0.0),
        ScriptedEvaluator(),
        seed=5,
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        archive = _copy_collection(runtime.optimization.published.archive)
        archive.clear()
        service = archive._fingerprint_service
        create_calls = 0
        original_create = service.create_index

        def counted_create() -> Any:
            nonlocal create_calls
            create_calls += 1
            return original_create()

        monkeypatch.setattr(service, "create_index", counted_create)
        rows = np.random.default_rng(4).random((10_000, 2))
        for index, row in enumerate(rows):
            archive.add(
                genome=DenseVectorBatch(row.reshape(1, -1)),
                f=np.asarray([float(index)]),
                id=np.int64(index),
            )
        archive.add(
            genome=DenseVectorBatch(rows[0].reshape(1, -1)),
            f=np.asarray([-1.0]),
            id=np.int64(10_000),
        )

        assert len(archive) == 10_000
        assert archive._identity_mode == "fingerprint"
        assert archive._fingerprint_index is not None
        assert archive._kdtree is None
        assert create_calls == 1
    finally:
        runtime.close()
