"""Differential evolution core, parts, GDE3, and runtime behavior."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import FixedRows
from _support.de_fixtures import population_attrs as _attrs
from _support.de_fixtures import sphere_problem as _sphere
from _support.problems import (
    optional_constraint_sphere_problem,
    sphere_problem_bounded_by_five,
)

import saealib as sl
from saealib import (
    CategoricalVariable,
    IntegerVariable,
    Optimizer,
    Problem,
    ReplaceComponent,
    SetParameter,
    max_gen,
    standalone,
)
from saealib.algorithm import DE, GDE3, EnsembleDE
from saealib.algorithm.de import (
    Base,
    BestBase,
    CoDEAllocation,
    Control,
    CurrentToBestBase,
    CurrentToPBestBase,
    CurrentToRandomBase,
    DominanceReplacement,
    JADEControl,
    JDEControl,
    MidpointToParentMutantRepair,
    OneToOneReplacement,
    RandomBase,
    RandomToBestBase,
    SaDEAllocation,
    SaDEControl,
    SHADEControl,
    Variant,
)
from saealib.comparator import NSGA2, SingleObjective
from saealib.component.roles import roles_of
from saealib.crossover import Binomial, Crossover, Exponential, NoCrossover
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, Population, PopulationAttribute
from saealib.registry import build, get, to_spec
from saealib.repair import BoundReflect
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation


def _population(
    problem: Problem,
    xs: Any,
    fs: Any,
    *,
    template: DE | None = None,
    cv: Any = None,
    ids: Any = None,
    target_idx: Any = None,
    f_scale: Any = None,
    cr: Any = None,
) -> Population:
    attrs = _attrs(problem, template)
    values = {
        "x": np.asarray(xs, dtype=float),
        "f": np.asarray(fs, dtype=float),
        "g": np.zeros((len(xs), problem.n_constraints)),
        "cv": np.zeros(len(xs)) if cv is None else np.asarray(cv, dtype=float),
        "id": np.arange(len(xs), dtype=np.int64)
        if ids is None
        else np.asarray(ids, dtype=np.int64),
    }
    if target_idx is not None:
        values["target_idx"] = np.asarray(target_idx, dtype=np.int64)
    if f_scale is not None:
        values["F"] = np.asarray(f_scale, dtype=float)
    if cr is not None:
        values["CR"] = np.asarray(cr, dtype=float)
    population = Population(attrs, init_capacity=len(xs) + 2)
    population._extend_internal(values, preserve_ids=True)
    return population


class _SequenceRNG:
    def __init__(
        self,
        choices: list[list[int]],
        integers: list[list[int]] | None = None,
    ) -> None:
        self._choices = [list(batch) for batch in choices]
        self._integers = [] if integers is None else [list(batch) for batch in integers]

    def choice(
        self, a: int, size: int | None = None, replace: bool = True
    ) -> np.ndarray:
        assert not replace
        batch = self._choices.pop(0)
        assert len(batch) == size
        return np.asarray(batch, dtype=np.int64)

    def integers(
        self, low: int, high: int | None = None, size: int | None = None
    ) -> np.ndarray:
        assert high is not None
        batch = self._integers.pop(0)
        assert len(batch) == size
        return np.asarray(batch, dtype=np.int64)


def _reference_donor(
    base: Base,
    x: np.ndarray,
    targets: np.ndarray,
    f: np.ndarray,
    *,
    ranking: np.ndarray,
    archive: np.ndarray,
    n_differences: int,
    rng: Any,
    problem: Problem,
) -> np.ndarray:
    with standalone(base, problem=problem, rng=np.random.default_rng(0)):
        return np.asarray(
            base.donor(
                x,
                targets,
                f,
                ranking=ranking,
                archive=archive,
                n_differences=n_differences,
                rng=rng,
            )
        )


def test_random_base_formula_and_distinct_parents() -> None:
    x = np.arange(10, dtype=float).reshape(5, 2)
    targets = np.array([2], dtype=np.int64)
    F = np.array([0.4])
    ranking = np.arange(5, dtype=np.int64)
    # available rows for target 2 are 0,1,3,4; draws 0,1,3 map to 0,1,4
    rng = _SequenceRNG([[0, 1, 3]])
    donor = _reference_donor(
        RandomBase(),
        x,
        targets,
        F,
        ranking=ranking,
        archive=np.empty((0, 2)),
        n_differences=1,
        rng=rng,
        problem=_sphere(),
    )
    expected = x[0] + 0.4 * (x[1] - x[4])
    np.testing.assert_allclose(donor[0], expected)


def test_random_base_refuses_too_small_population() -> None:
    x = np.arange(6, dtype=float).reshape(3, 2)
    with pytest.raises(ValidationError, match="at least 4 population rows"):
        _reference_donor(
            RandomBase(),
            x,
            np.array([0], dtype=np.int64),
            np.array([0.5]),
            ranking=np.arange(3, dtype=np.int64),
            archive=np.empty((0, 2)),
            n_differences=1,
            rng=np.random.default_rng(0),
            problem=_sphere(),
        )


def test_best_base_formula() -> None:
    x = np.arange(10, dtype=float).reshape(5, 2)
    targets = np.array([4], dtype=np.int64)
    F = np.array([0.25])
    ranking = np.array([1, 3, 0, 2, 4], dtype=np.int64)
    rng = _SequenceRNG([[1, 2]])
    donor = _reference_donor(
        BestBase(),
        x,
        targets,
        F,
        ranking=ranking,
        archive=np.empty((0, 2)),
        n_differences=1,
        rng=rng,
        problem=_sphere(),
    )
    np.testing.assert_allclose(donor[0], x[1] + 0.25 * (x[2] - x[3]))


def test_current_to_best_base_formula() -> None:
    x = np.arange(10, dtype=float).reshape(5, 2)
    targets = np.array([3], dtype=np.int64)
    F = np.array([0.5])
    ranking = np.array([2, 1, 0, 4, 3], dtype=np.int64)
    rng = _SequenceRNG([[0, 3]])
    donor = _reference_donor(
        CurrentToBestBase(),
        x,
        targets,
        F,
        ranking=ranking,
        archive=np.empty((0, 2)),
        n_differences=1,
        rng=rng,
        problem=_sphere(),
    )
    expected = x[3] + 0.5 * (x[2] - x[3] + x[0] - x[4])
    np.testing.assert_allclose(donor[0], expected)


def test_current_to_pbest_base_uses_top_fraction_and_formula() -> None:
    x = np.arange(10, dtype=float).reshape(5, 2)
    targets = np.array([4, 3], dtype=np.int64)
    F = np.array([0.5, 0.25])
    ranking = np.array([2, 1, 0, 4, 3], dtype=np.int64)
    # p=0.5 of 5 rows -> top 2 rows; choices 1 and 0 select rows 1 and 2
    rng = _SequenceRNG([[0, 1], [1, 2]], integers=[[1, 0]])
    donor = _reference_donor(
        CurrentToPBestBase(p=0.5),
        x,
        targets,
        F,
        ranking=ranking,
        archive=np.empty((0, 2)),
        n_differences=1,
        rng=rng,
        problem=_sphere(),
    )
    expected0 = x[4] + 0.5 * (x[1] - x[4] + x[0] - x[1])
    expected1 = x[3] + 0.25 * (x[2] - x[3] + x[1] - x[2])
    np.testing.assert_allclose(donor[0], expected0)
    np.testing.assert_allclose(donor[1], expected1)


class _ScriptedRNG:
    def __init__(
        self,
        choices: list[list[int]] | None = None,
        integers: list[list[int]] | None = None,
        uniforms: list[list[float]] | None = None,
    ) -> None:
        self._choices = [list(batch) for batch in (choices or [])]
        self._integers = [list(batch) for batch in (integers or [])]
        self._uniforms = [list(batch) for batch in (uniforms or [])]

    def choice(self, a: int, size: int | None = None, replace: bool = True):
        del a
        assert not replace
        batch = self._choices.pop(0)
        assert len(batch) == size
        return np.asarray(batch, dtype=np.int64)

    def integers(self, low: int, high: int | None = None, size: int | None = None):
        del low, high
        batch = self._integers.pop(0)
        if size is None:
            assert len(batch) == 1
            return np.int64(batch[0])
        assert len(batch) == size
        return np.asarray(batch, dtype=np.int64)

    def random(self, size: int | None = None):
        batch = np.asarray(self._uniforms.pop(0), dtype=float)
        if size is not None:
            assert batch.shape == (size,)
        return batch


def test_current_to_pbest_base_uses_archive_for_second_difference_row() -> None:
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]])
    archive = np.array([[2.0, 3.0]])
    targets = np.array([0], dtype=np.int64)
    ranking = np.array([1, 4, 0, 2, 3], dtype=np.int64)
    rng = _SequenceRNG(
        choices=[[1], [3]],
        integers=[[0]],
    )
    donor = _reference_donor(
        CurrentToPBestBase(p=0.5),
        x,
        targets,
        np.array([0.5]),
        ranking=ranking,
        archive=archive,
        n_differences=1,
        rng=rng,
        problem=_sphere(),
    )
    expected = x[0] + 0.5 * (x[1] - x[0] + x[2] - archive[0])
    np.testing.assert_allclose(donor[0], expected)


def test_current_to_pbest_base_keeps_distinct_donors_with_archive() -> None:
    x = np.array([[0.0, 0.0], [1.0, 0.0]])
    archive = np.array([[5.0, 5.0]])
    rng = _SequenceRNG(choices=[[0], [0]], integers=[[0]])
    donor = _reference_donor(
        CurrentToPBestBase(p=1.0),
        x,
        np.array([0], dtype=np.int64),
        np.array([0.25]),
        ranking=np.array([1, 0], dtype=np.int64),
        archive=archive,
        n_differences=1,
        rng=rng,
        problem=_sphere(),
    )
    expected = x[0] + 0.25 * (x[1] - x[0] + x[1] - archive[0])
    np.testing.assert_allclose(donor[0], expected)

    with pytest.raises(ValidationError, match="at least 3 population rows"):
        _reference_donor(
            CurrentToPBestBase(p=1.0),
            x,
            np.array([0], dtype=np.int64),
            np.array([0.25]),
            ranking=np.array([1, 0], dtype=np.int64),
            archive=np.empty((0, 2)),
            n_differences=1,
            rng=_SequenceRNG(choices=[[0]]),
            problem=_sphere(),
        )
    with pytest.raises(ValidationError, match="population rows"):
        _reference_donor(
            CurrentToPBestBase(p=1.0),
            x[:1],
            np.array([0], dtype=np.int64),
            np.array([0.25]),
            ranking=np.array([0], dtype=np.int64),
            archive=archive,
            n_differences=1,
            rng=_ScriptedRNG(),
            problem=_sphere(),
        )


def test_current_to_pbest_base_archive_validation_and_reproducibility() -> None:
    x = np.arange(10, dtype=float).reshape(5, 2)
    targets = np.array([1, 3], dtype=np.int64)
    ranking = np.array([2, 0, 4, 1, 3], dtype=np.int64)
    base = CurrentToPBestBase(p=0.5)
    archive = np.array([[9.0, -9.0], [-8.0, 8.0]])
    first = _reference_donor(
        base,
        x,
        targets,
        np.array([0.5, 0.25]),
        ranking=ranking,
        archive=archive,
        n_differences=1,
        rng=np.random.default_rng(17),
        problem=_sphere(),
    )
    second = _reference_donor(
        base,
        x,
        targets,
        np.array([0.5, 0.25]),
        ranking=ranking,
        archive=archive,
        n_differences=1,
        rng=np.random.default_rng(17),
        problem=_sphere(),
    )
    np.testing.assert_array_equal(first, second)
    with pytest.raises(ValidationError, match="archive must have shape"):
        _reference_donor(
            base,
            x,
            targets,
            np.array([0.5, 0.25]),
            ranking=ranking,
            archive=np.ones((1, 3)),
            n_differences=1,
            rng=np.random.default_rng(18),
            problem=_sphere(),
        )


def test_current_to_pbest_base_random_p_draws_per_candidate() -> None:
    x = np.arange(40, dtype=float).reshape(20, 2)
    ranking = np.arange(20, dtype=np.int64)
    targets = np.array([0], dtype=np.int64)
    lower_rng = _ScriptedRNG(
        choices=[[0, 1]],
        integers=[[1]],
        uniforms=[[0.0]],
    )
    lower = _reference_donor(
        CurrentToPBestBase(p=0.1, random_p=True),
        x,
        targets,
        np.array([0.5]),
        ranking=ranking,
        archive=np.empty((0, 2)),
        n_differences=1,
        rng=lower_rng,
        problem=_sphere(),
    )
    expected_lower = x[0] + 0.5 * (x[1] - x[0] + x[1] - x[2])
    np.testing.assert_allclose(lower[0], expected_lower)

    upper_rng = _ScriptedRNG(
        choices=[[0, 1]],
        integers=[[3]],
        uniforms=[[1.0]],
    )
    upper = _reference_donor(
        CurrentToPBestBase(p=0.1, random_p=True),
        x,
        targets,
        np.array([0.5]),
        ranking=ranking,
        archive=np.empty((0, 2)),
        n_differences=1,
        rng=upper_rng,
        problem=_sphere(),
    )
    expected_upper = x[0] + 0.5 * (x[3] - x[0] + x[1] - x[2])
    np.testing.assert_allclose(upper[0], expected_upper)
    over_rng = _ScriptedRNG(
        choices=[[0, 1]],
        integers=[[4]],
        uniforms=[[1.0]],
    )
    with pytest.raises(ValidationError, match="p-best"):
        _reference_donor(
            CurrentToPBestBase(p=0.1, random_p=True),
            x,
            targets,
            np.array([0.5]),
            ranking=ranking,
            archive=np.empty((0, 2)),
            n_differences=1,
            rng=over_rng,
            problem=_sphere(),
        )

    small_x = np.arange(10, dtype=float).reshape(5, 2)
    small = _reference_donor(
        CurrentToPBestBase(p=0.1, random_p=True),
        small_x,
        targets,
        np.array([0.5]),
        ranking=np.arange(5, dtype=np.int64),
        archive=np.empty((0, 2)),
        n_differences=1,
        rng=_ScriptedRNG(choices=[[0, 1]], integers=[[1]], uniforms=[[0.0]]),
        problem=_sphere(),
    )
    expected_small = small_x[0] + 0.5 * (
        small_x[1] - small_x[0] + small_x[1] - small_x[2]
    )
    np.testing.assert_allclose(small[0], expected_small)


def test_current_to_pbest_p_is_validated() -> None:
    for bad in (0.0, -0.1, 1.1, float("nan"), True):
        with pytest.raises(ValidationError):
            CurrentToPBestBase(p=bad)
    for bad in (1, 0, "yes", None):
        with pytest.raises(ValidationError):
            CurrentToPBestBase(random_p=bad)
    assert CurrentToPBestBase().random_p is False


def test_midpoint_to_parent_mutant_repair() -> None:
    repair = MidpointToParentMutantRepair()
    with standalone(repair, problem=_sphere()):
        repaired = repair.repair(
            np.array([-4.0, 4.0, 0.5]),
            parent=np.array([1.0, -1.0, -0.5]),
            lb=np.array([-2.0, -2.0, -2.0]),
            ub=np.array([2.0, 2.0, 2.0]),
        )
    np.testing.assert_allclose(repaired, [-0.5, 0.5, 0.5])


def test_mutant_repair_runs_before_crossover() -> None:
    seen: list[np.ndarray] = []

    class FixedDonor(Base):
        def __init__(self) -> None:
            pass

        def donor(
            self,
            x,
            target_indices,
            F,  # noqa: N803
            *,
            ranking,
            archive,
            n_differences,
            rng,
        ):
            del F, ranking, archive, n_differences, rng
            return np.tile(np.array([-5.0, 5.0]), (len(target_indices), 1))

    class RecordingCrossover(Crossover):
        n_children = 1

        def __init__(self) -> None:
            self.prob = 1.0

        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            del bounds, rng
            seen.append(np.asarray(parents_batch[:, 1, :], dtype=float).copy())
            return parents_batch[:, 1:2, :].copy()

    problem = _sphere()
    de = DE(
        FixedDonor(),
        1,
        RecordingCrossover(),
        F=1.0,
        mutant_repair=MidpointToParentMutantRepair(),
    )
    parents = np.array([[0.5, -0.5], [1.0, 1.0], [-1.0, 1.0], [0.25, 0.75]])
    population = _population(
        problem,
        parents,
        [[0.5], [2.0], [2.0], [0.625]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(4)):
        de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
    expected = np.empty_like(parents)
    for row, parent in enumerate(parents):
        expected[row, 0] = 0.5 * (-2.0 + parent[0])
        expected[row, 1] = 0.5 * (2.0 + parent[1])
    np.testing.assert_allclose(seen[0], expected)


def test_one_to_one_replacement_accepts_better_and_ties_and_keeps_ids() -> None:
    problem = _sphere()
    replacement = OneToOneReplacement()
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
        [[0.0], [2.0], [4.0]],
        ids=[10, 11, 12],
    )
    offspring = _population(
        problem,
        [[0.5, 0.5], [1.0, 1.0], [3.0, 3.0]],
        [[0.5], [2.0], [6.0]],
        ids=[20, 21, 22],
        target_idx=[0, 1, 2],
    )
    with standalone(replacement, problem=problem):
        result = replacement.replace(
            population,
            offspring,
            parent_indices=np.array([0, 1, 2]),
            comparator=SingleObjective(),
        )
    assert len(result) == 3
    np.testing.assert_array_equal(result.get_array("id"), [10, 21, 12])
    np.testing.assert_allclose(result.get_array("f")[:, 0], [0.0, 2.0, 4.0])


def test_one_to_one_replacement_handles_maximize_and_constraints() -> None:
    problem = _sphere(direction=1.0)
    replacement = OneToOneReplacement()
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0]],
        [[-5.0], [-4.0]],
        ids=[1, 2],
    )
    offspring = _population(
        problem,
        [[2.0, 2.0], [0.5, 0.5]],
        [[-4.5], [-1.0]],
        ids=[3, 4],
    )
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0]],
        [[-5.0], [-4.0]],
        ids=[10, 11],
    )
    offspring = _population(
        problem,
        [[2.0, 2.0], [0.5, 0.5]],
        [[-4.5], [-5.0]],
        ids=[30, 31],
    )
    with standalone(replacement, problem=problem):
        result = replacement.replace(
            population,
            offspring,
            parent_indices=np.array([0, 1]),
            comparator=SingleObjective(),
        )
    np.testing.assert_array_equal(result.get_array("id"), [30, 11])
    assert result.get_array("f")[0, 0] == pytest.approx(-4.5)
    assert result.get_array("f")[1, 0] == pytest.approx(-4.0)

    constrained = optional_constraint_sphere_problem()
    with standalone(replacement, problem=constrained):
        infeasible = _population(
            constrained,
            [[0.5, 0.5], [0.2, 0.2]],
            [[0.5], [0.08]],
            ids=[1, 2],
            cv=[1.0, 0.0],
        )
        trial = _population(
            constrained,
            [[0.6, 0.6], [0.1, 0.1]],
            [[0.72], [0.02]],
            ids=[3, 4],
            cv=[0.0, 2.0],
        )
        accepted = replacement.replace(
            infeasible,
            trial,
            parent_indices=np.array([0, 1]),
            comparator=SingleObjective(),
        )
    np.testing.assert_array_equal(accepted.get_array("id"), [3, 2])


def test_dominance_replacement_relations_and_pure_pareto() -> None:
    problem = Problem(
        lambda x: np.asarray(x, dtype=float),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[0.0, 0.0],
        ub=[10.0, 10.0],
    )
    replacement = DominanceReplacement()
    population = _population(
        problem,
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
        ids=[1, 2, 3],
    )
    offspring = _population(
        problem,
        [[0.0, 0.0], [4.0, 4.0], [1.5, 2.5]],
        [[0.0, 0.0], [4.0, 4.0], [2.5, 4.0]],
        ids=[4, 5, 6],
    )
    with standalone(replacement, problem=problem):
        result = replacement.replace(
            population,
            offspring,
            parent_indices=np.array([0, 1, 2]),
            comparator=NSGA2(),
        )
    # child 4 dominates parent 0 -> replaces it; child 5 dominated -> dropped;
    # child 6 is non-dominated with parent 2 -> both kept (appended)
    assert len(result) == 4
    np.testing.assert_array_equal(result.get_array("id"), [4, 2, 3, 6])
    assert result.get_array("f")[0, 0] == 0.0
    assert result.get_array("f")[1, 0] == 2.0
    assert result.get_array("f")[3, 0] == 2.5


def test_dominance_replacement_keeps_equal_points_both() -> None:
    problem = _sphere()
    replacement = DominanceReplacement()
    population = _population(
        problem,
        [[1.0, 1.0]],
        [[1.0]],
        ids=[1],
    )
    offspring = _population(
        problem,
        [[1.0, 1.0]],
        [[1.0]],
        ids=[2],
    )
    with standalone(replacement, problem=problem):
        result = replacement.replace(
            population,
            offspring,
            parent_indices=np.array([0]),
            comparator=SingleObjective(),
        )
    np.testing.assert_array_equal(result.get_array("id"), [1, 2])


def test_de_requires_component_roles_and_valid_settings() -> None:
    with pytest.raises(ConfigurationError):
        DE("rand", 1, Binomial())
    with pytest.raises(ConfigurationError):
        DE(RandomBase(), 1, "bin")
    with pytest.raises(ConfigurationError):
        DE(RandomBase(), 1, SBX_for_test())
    with pytest.raises(ConfigurationError):
        DE(RandomBase(), 1, Binomial(), replacement=OneToOneReplacement)
    with pytest.raises(ValidationError):
        DE(RandomBase(), 0, Binomial())
    with pytest.raises(ValidationError):
        DE(RandomBase(), True, Binomial())
    with pytest.raises(ValidationError):
        DE(RandomBase(), 1, Binomial(), F=-0.1)
    with pytest.raises(ValidationError):
        DE(RandomBase(), 1, Binomial(), F=float("nan"))
    with pytest.raises(ValidationError):
        DE(RandomBase(), 1, Binomial(), replaced_archive=-0.1)
    with pytest.raises(ConfigurationError):
        DE(RandomBase(), 1, Binomial(), F=0.5, control=NoOpControl())
    with pytest.raises(ConfigurationError):
        DE(
            RandomBase(),
            1,
            Binomial(rate=0.9),
            control=NoOpControl(),
        )
    with pytest.raises(ConfigurationError):
        DE(RandomBase(), 1, BoundedCrossover(), control=NoOpControl())
    with pytest.raises(ConfigurationError):
        DE(RandomBase(), 1, Binomial(), mutant_repair=RandomBase())


def SBX_for_test():
    return sl.crossover.SBX(prob=0.9, eta=2.0)


class NoOpControl(Control):
    def __init__(self) -> None:
        self.calls = 0

    def sample(self, population, parent_indices, *, rng):
        self.calls += 1
        return np.full(len(parent_indices), 0.5), np.full(len(parent_indices), 0.9)

    def learn(
        self,
        population,
        offspring,
        *,
        parent_indices,
        F,  # noqa: N803
        CR,  # noqa: N803
        accepted,
        comparator,
    ):
        del population, offspring, parent_indices, F, CR, accepted, comparator


class BoundedCrossover(Crossover):
    n_children = 1

    def __init__(self) -> None:
        self.prob = 1.0

    def crossover_batch(self, parents_batch, bounds=None, rng=None):
        del bounds, rng
        return parents_batch[:, :1, :].copy()


def test_de_registry_schema_roundtrip_and_defaults() -> None:
    assert get("algorithm.DE") is DE
    assert get("algorithm.GDE3") is GDE3
    assert get("algorithm.de.RandomBase") is RandomBase
    assert get("crossover.Binomial") is Binomial
    assert get("crossover.Exponential") is Exponential
    assert [role.name for role in roles_of(RandomBase)] == ["base"]
    assert [role.name for role in roles_of(OneToOneReplacement)] == ["replacement"]
    de = DE(RandomBase(), 2, Binomial())
    assert pytest.approx(0.5) == de.F
    assert de.replaced_archive == 0.0
    assert de.population_size is None
    spec = to_spec(de)
    assert spec["type"] == "algorithm.DE"
    rebuilt = build(spec)
    assert type(rebuilt) is DE
    assert rebuilt.n_differences == 2
    assert pytest.approx(0.5) == rebuilt.F
    assert isinstance(rebuilt.base, RandomBase)
    assert isinstance(rebuilt.crossover, Binomial)
    assert isinstance(rebuilt.replacement, OneToOneReplacement)


def test_de_get_required_attrs_declares_child_columns() -> None:
    algorithm = DE(RandomBase(), 1, Binomial())
    attrs = {attr.name: attr for attr in algorithm.get_required_attrs(_sphere())}
    assert set(attrs) == {"target_idx", "F", "CR"}
    assert attrs["target_idx"].dtype == np.int64
    assert attrs["F"].dtype == np.float64
    assert attrs["CR"].dtype == np.float64


def test_de_ask_carries_trial_columns_and_handles_partial_reversed_feedback() -> None:
    problem = _sphere()
    de = DE(RandomBase(), 1, Binomial(rate=0.9), F=0.5)
    population = _population(
        problem,
        [[1.0, 1.0], [-1.0, -1.0], [0.5, -0.5], [0.0, 0.0]],
        [[2.0], [2.0], [0.5], [0.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(1)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        np.testing.assert_array_equal(candidates.get_array("target_idx"), [0, 1, 2, 3])
        np.testing.assert_allclose(candidates.get_array("F"), 0.5)
        np.testing.assert_allclose(candidates.get_array("CR"), 0.9)
        candidates.update_array("f", np.full((4, 1), -1.0))
        subset = candidates.extract([2, 0])
        result = de.tell(population, subset, None, comparator=SingleObjective())
    assert len(result) == 4
    result_ids = result.get_array("id")
    assert result_ids[0] == candidates.get_array("id")[0]
    assert result_ids[2] == candidates.get_array("id")[2]
    assert result_ids[1] == 1
    assert result_ids[3] == 3
    assert len(set(result_ids.tolist())) == 4


def test_de_partial_feedback_keeps_unevaluated_parent_and_updates_control() -> None:
    class RecordingControl(NoOpControl):
        def __init__(self) -> None:
            super().__init__()
            self.learned: list[Any] = []

        def learn(
            self,
            population,
            offspring,
            *,
            parent_indices,
            F,  # noqa: N803
            CR,  # noqa: N803
            accepted,
            comparator,
        ):
            del population, offspring, F, CR, comparator
            self.learned.append((parent_indices.copy(), accepted.copy()))

    control = RecordingControl()
    problem = _sphere()
    de = DE(RandomBase(), 1, Binomial(), control=control)
    population = _population(
        problem,
        [[1.0, 1.0], [-1.0, -1.0], [0.5, -0.5], [0.0, 0.0]],
        [[2.0], [2.0], [0.5], [0.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(2)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidates.update_array("f", np.array([[0.0], [-1.0], [0.0], [1.0]]))
        subset = candidates.extract([3, 1])
        result = de.tell(population, subset, None, comparator=SingleObjective())
    np.testing.assert_array_equal(control.learned[-1][0], [3, 1])
    np.testing.assert_array_equal(control.learned[-1][1], [False, True])
    assert len(result) == 4


def test_de_uses_control_sampled_parameters_and_forces_binomial_gene() -> None:
    class FixedControl(Control):
        def __init__(self, f: float, cr: float) -> None:
            self.f = f
            self.cr = cr

        def sample(self, population, parent_indices, *, rng):
            del population, rng
            return (
                np.full(len(parent_indices), self.f),
                np.full(len(parent_indices), self.cr),
            )

        def learn(
            self,
            population,
            offspring,
            *,
            parent_indices,
            F,  # noqa: N803
            CR,  # noqa: N803
            accepted,
            comparator,
        ):
            pass

    problem = _sphere()
    de = DE(
        RandomBase(),
        1,
        Binomial(),
        control=FixedControl(f=0.0, cr=0.0),
    )
    population = _population(
        problem,
        [[1.0, 1.0], [-1.0, -1.0], [0.5, -0.5], [0.0, 0.0]],
        [[2.0], [2.0], [0.5], [0.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(5)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
    np.testing.assert_allclose(candidates.get_array("F"), 0.0)
    np.testing.assert_allclose(candidates.get_array("CR"), 0.0)
    parents = population.get_array("x")
    children = candidates.get_array("x")
    for row in range(len(children)):
        changed = np.sum(children[row] != parents[row])
        assert changed <= 1


def test_de_replaced_archive_is_available_to_base() -> None:
    seen_archives: list[np.ndarray] = []

    class RecordingBase(Base):
        def __init__(self) -> None:
            self.pass_count = 0

        def donor(
            self,
            x,
            target_indices,
            F,  # noqa: N803
            *,
            ranking,
            archive,
            n_differences,
            rng,
        ):
            seen_archives.append(np.asarray(archive, dtype=float).copy())
            return np.asarray(x[target_indices], dtype=float).copy()

    problem = _sphere()
    base = RecordingBase()
    de = DE(base, 1, Binomial(rate=1.0), F=1.0, replaced_archive=1.0)
    population = _population(
        problem,
        [[1.0, 1.0], [-1.0, -1.0], [0.5, -0.5], [0.0, 0.0]],
        [[2.0], [2.0], [0.5], [0.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(6)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        # child equal to parent is accepted by the greedy tie rule
        candidates.update_array("f", np.array([[1.0], [1.0], [0.4], [-0.5]]))
        updated = de.tell(
            population,
            candidates.extract([0, 2]),
            None,
            comparator=SingleObjective(),
        )
        de.ask(
            updated,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
    assert len(seen_archives[0]) == 0
    assert len(seen_archives[-1]) == 2
    np.testing.assert_allclose(seen_archives[-1], np.array([[1.0, 1.0], [0.5, -0.5]]))


def test_de_population_size_cannot_grow_and_shrinks_on_tell() -> None:
    problem = _sphere()
    de = DE(RandomBase(), 1, Binomial(), population_size=4)
    population = _population(
        problem,
        [[1.0, 1.0], [-1.0, -1.0], [0.5, -0.5], [0.0, 0.0], [0.25, 0.25]],
        [[2.0], [2.0], [0.5], [0.0], [0.125]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(7)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        assert len(candidates) == 4
        candidates.update_array("f", np.full((4, 1), -1.0))
        result = de.tell(population, candidates, None, comparator=SingleObjective())
    assert len(result) == 4
    assert len(population) == 5

    growing = DE(RandomBase(), 1, Binomial(), population_size=6)
    with (
        standalone(growing, problem=problem, rng=np.random.default_rng(8)),
        pytest.raises(ValidationError, match="cannot propose 6"),
    ):
        growing.ask(
            population,
            Archive(_attrs(problem, growing)),
            n_offspring=None,
            comparator=SingleObjective(),
        )


def test_de_survivor_selection_runs_only_on_overflow() -> None:
    recorded: list[tuple[int, int]] = []
    overflow = DE(
        RandomBase(),
        1,
        Binomial(rate=1.0),
        replacement=DominanceReplacement(),
    )

    class RecordingSelection(Truncation):
        def select(self, pool, n_survivors, rng=None, *, first_child=None, comparator):
            recorded.append((len(pool), n_survivors))
            return super().select(
                pool,
                n_survivors,
                rng=rng,
                first_child=first_child,
                comparator=comparator,
            )

    overflow.survivor_selection = RecordingSelection()
    problem = _sphere()
    population = _population(
        problem,
        [[1.0, 1.0], [1.0, 0.5], [0.5, 1.0], [0.5, 0.5]],
        [[1.0], [0.5], [0.5], [0.25]],
        template=overflow,
    )
    # all equal points are non-dominated in a single-objective? comparator
    # SingleObjective compares values: child better on two, tie on two.
    with standalone(overflow, problem=problem, rng=np.random.default_rng(9)):
        candidates = overflow.ask(
            population,
            Archive(_attrs(problem, overflow)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidates.update_array("f", np.array([[0.25], [0.4], [0.5], [0.25]]))
        result = overflow.tell(
            population, candidates, None, comparator=SingleObjective()
        )
    assert recorded[-1] == (6, 4)
    assert len(result) == 4

    recorded.clear()
    standard = DE(RandomBase(), 1, Binomial(rate=1.0), population_size=4)
    standard.survivor_selection = RecordingSelection()
    population2 = _population(
        problem,
        [[1.0, 1.0], [-1.0, -1.0], [0.5, -0.5], [0.0, 0.0]],
        [[2.0], [2.0], [0.5], [0.0]],
        template=standard,
    )
    with standalone(standard, problem=problem, rng=np.random.default_rng(10)):
        candidates = standard.ask(
            population2,
            Archive(_attrs(problem, standard)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidates.update_array("f", np.full((4, 1), -1.0))
        standard.tell(population2, candidates, None, comparator=SingleObjective())
    assert recorded == []


def test_de_survivor_selection_wrong_count_is_refused() -> None:
    class ShortSelection(Truncation):
        def select(self, pool, n_survivors, rng=None, *, first_child=None, comparator):
            return super().select(
                pool,
                max(0, n_survivors - 1),
                rng=rng,
                first_child=first_child,
                comparator=comparator,
            )

    problem = _sphere()
    de = DE(
        BestBase(),
        1,
        Binomial(),
        replacement=DominanceReplacement(),
        population_size=3,
    )
    de.survivor_selection = ShortSelection()
    population = _population(
        problem,
        [[1.0, 1.0], [-1.0, -1.0], [0.5, -0.5], [0.0, 0.0]],
        [[2.0], [2.0], [0.5], [0.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(11)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        with pytest.raises(ValidationError, match="survivor"):
            de.tell(population, candidates, None, comparator=SingleObjective())


def test_de_check_problem_refuses_categorical_and_accepts_integer() -> None:
    de = DE(RandomBase(), 1, Binomial())
    categorical = Problem(
        lambda x: np.array([0.0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            sl.ContinuousVariable(0.0, 1.0),
            CategoricalVariable(["a", "b", "c"]),
        ],
    )
    from saealib.core import ProblemView

    diagnostics = de.check_problem(ProblemView(categorical), None)
    assert diagnostics
    assert diagnostics[0].severity is sl.Severity.ERROR
    assert "categorical" in diagnostics[0].message

    integer = Problem(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-2, 2), IntegerVariable(-2, 2)],
    )
    assert de.check_problem(ProblemView(integer), None) == ()


def test_de_runtime_handles_integer_variables_and_maximization(checked_runtime) -> None:
    problem = Problem(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[IntegerVariable(-2, 2), IntegerVariable(-2, 2)],
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=DE(RandomBase(), 1, Binomial())),
        initializer=sl.initializer.LHS(4, 4),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=4) as runtime:
        runtime.run()
        population = runtime.optimizer.observation.population
        x = population.get_array("x")
        assert np.all(x == np.rint(x))
        assert np.all(x >= -2.0) and np.all(x <= 2.0)

    max_problem = Problem(
        lambda x: np.array([-float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    max_de = DE(
        CurrentToBestBase(),
        1,
        Binomial(rate=0.9),
        F=0.5,
    )
    max_opt = Optimizer(
        max_problem,
        strategy=Direct(algorithm=max_de),
        initializer=FixedRows([[2.0, 2.0], [1.5, 1.5], [0.0, 0.0], [-1.0, 1.0]]),
        termination=max_gen(3),
    )
    with checked_runtime(max_opt, seed=8) as runtime:
        runtime.run()
        f = runtime.optimizer.observation.population.get_array("f")[:, 0]
    assert f.max() >= -4.0


def test_de_runtime_handles_constraints(checked_runtime) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    de = DE(RandomBase(), 1, Binomial(rate=0.9), F=0.5)
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=de),
        initializer=FixedRows([[0.5, 0.5], [-0.5, -0.5], [0.1, 0.1], [0.8, 0.8]]),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=5) as runtime:
        runtime.run()
        population = runtime.optimizer.observation.population
        cv = population.get_array("cv")
        assert np.any(cv == 0.0)


def test_de_refuses_multi_objective_one_to_one_and_accepts_dominance_or_gde3(
    checked_runtime,
) -> None:
    from saealib.algorithm import EnsembleDE
    from saealib.algorithm.de import CoDEAllocation, Variant
    from saealib.diagnostics import Severity

    problem = sl.benchmarks.zdt1(4)
    algorithms = (
        DE(RandomBase(), 1, Binomial(), F=0.5),
        EnsembleDE([Variant(RandomBase(), 1, Binomial(), F=0.5)], CoDEAllocation()),
    )
    for algorithm in algorithms:
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=sl.initializer.LHS(4, 4),
            termination=max_gen(1),
        )
        with pytest.raises(ConfigurationError) as refused:
            optimizer.create_runtime(seed=0)
        message = str(refused.value)
        assert "DominanceReplacement" in message and "GDE3" in message
        from saealib.core import ProblemView

        diagnostics = algorithm.check_problem(ProblemView(problem), 4)
        assert any(
            item.severity is Severity.ERROR
            and "DominanceReplacement" in item.message
            and "GDE3" in item.message
            for item in diagnostics
        )
    for algorithm in (
        DE(
            RandomBase(),
            1,
            Binomial(),
            F=0.5,
            replacement=DominanceReplacement(),
        ),
        GDE3(F=0.5, crossover=Binomial(rate=0.9)),
    ):
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=sl.initializer.LHS(4, 4),
            termination=max_gen(1),
        )
        with checked_runtime(optimizer, seed=3) as runtime:
            runtime.run()
            assert len(runtime.optimizer.observation.population) == 4


def test_de_invalid_parameter_changes_warn_and_keep_running(checked_runtime) -> None:
    problem = sphere_problem_bounded_by_five()
    for position, name, bad, expected_f, expected_rate in (
        ("strategy.algorithm", "F", -1.0, 0.5, None),
        ("strategy.algorithm.crossover", "rate", 2.0, 0.5, None),
        ("strategy.algorithm.crossover", "rate", "bad", 0.5, None),
    ):
        de = DE(RandomBase(), 1, Binomial(), F=0.5)
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=de),
            initializer=sl.initializer.LHS(5, 5),
            termination=max_gen(4),
        )
        with checked_runtime(optimizer, seed=6, on_rejection="continue") as runtime:
            runtime.step()
            runtime.step()
            runtime.request(SetParameter(position, name, bad))
            with pytest.warns(RuntimeWarning, match="refused a change"):
                runtime.step()
            algorithm = runtime.optimizer.strategy.algorithm
            assert pytest.approx(expected_f) == algorithm.F
            assert algorithm.crossover.rate is expected_rate
            runtime.step()
        assert pytest.approx(0.5) == de.F
        if name == "F":
            with pytest.raises(ValidationError):
                de.set_params(F=bad)
        else:
            for crossover in (Binomial(), Exponential()):
                with pytest.raises(ValidationError):
                    crossover.set_params(rate=bad)

    de = DE(RandomBase(), 1, Binomial(), F=0.5)
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=de),
        initializer=sl.initializer.LHS(5, 5),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=7) as runtime:
        runtime.step()
        runtime.step()
        runtime.request(SetParameter("strategy.algorithm", "F", 0.7))
        runtime.request(SetParameter("strategy.algorithm.crossover", "rate", 0.4))
        runtime.step()
        assert pytest.approx(0.7) == runtime.optimizer.strategy.algorithm.F
        assert pytest.approx(0.4) == runtime.optimizer.strategy.algorithm.crossover.rate
        runtime.step()


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_de_refuses_f_change_when_control_is_set(mode: str, checked_runtime) -> None:
    problem = sphere_problem_bounded_by_five()
    de = DE(RandomBase(), 1, Binomial(), control=JDEControl())
    with pytest.raises(ConfigurationError, match="F and control"):
        de.set_params(F=0.7)
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=de),
        initializer=sl.initializer.LHS(5, 5),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=38, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        runtime.request(SetParameter("strategy.algorithm", "F", 0.7))
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.F is None
        runtime.step()


def test_de_requires_complete_batch_and_strategies_keep_running(
    checked_runtime,
) -> None:
    from _support.strategy_builders import (
        generation_strategy,
        individual_strategy,
        preselection_strategy,
    )

    from saealib.feedback import TrueOnly
    from saealib.strategy import Direct, GenerationBased, IndividualBased, PreSelection

    problem = sphere_problem_bounded_by_five()
    de = DE(RandomBase(), 1, Binomial(), F=0.5)
    strategy = Direct(algorithm=de)
    strategy.completion = "partial_allowed"
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=sl.initializer.LHS(4, 4),
        termination=max_gen(1),
    )
    with pytest.raises(ConfigurationError, match=r"complete-batch|partial"):
        optimizer.create_runtime(seed=0)

    factories = (
        (Direct, lambda: Direct(algorithm=DE(RandomBase(), 1, Binomial(), F=0.5))),
        (
            IndividualBased,
            lambda: individual_strategy(
                problem,
                algorithm=DE(RandomBase(), 1, Binomial(), F=0.5),
                feedback=TrueOnly(),
            ),
        ),
        (
            PreSelection,
            lambda: preselection_strategy(
                problem,
                algorithm=DE(RandomBase(), 1, Binomial(), F=0.5),
                n_candidates=6,
                n_select=2,
            ),
        ),
        (
            GenerationBased,
            lambda: generation_strategy(
                problem,
                gen_ctrl=0,
                manager=None,
                acquisition=None,
                algorithm=DE(RandomBase(), 1, Binomial(), F=0.5),
            ),
        ),
    )
    for expected_type, factory in factories:
        strategy = factory()
        assert isinstance(strategy, expected_type)
        assert strategy.completion == "complete_batch"
        optimizer = Optimizer(
            problem,
            strategy=strategy,
            initializer=sl.initializer.LHS(6, 6),
            termination=max_gen(2),
        )
        with checked_runtime(optimizer, seed=11) as runtime:
            runtime.run()
            observation = runtime.optimizer.observation
            assert len(observation.population) == 6
            assert np.isfinite(observation.population.get_array("f")).all()


def test_pre_selection_refuses_candidates_above_known_population(
    checked_runtime,
) -> None:
    from _support.problems import optional_constraint_sphere_problem
    from _support.strategy_builders import rbf_surrogate_manager

    from saealib.acquisition import MeanPrediction
    from saealib.core import ProblemView
    from saealib.diagnostics import Severity
    from saealib.strategy import PreSelection

    problem = optional_constraint_sphere_problem()
    algorithm = DE(RandomBase(), 1, Binomial(), F=0.5)
    strategy = PreSelection(
        9,
        2,
        algorithm=algorithm,
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    diagnostics = strategy.check_problem(ProblemView(problem), 8)
    assert any(
        item.severity is Severity.ERROR
        and "n_candidates" in item.resolutions[0]
        and "9" in item.message
        and "8" in item.message
        for item in diagnostics
    )
    assert not any(
        item.severity is Severity.ERROR
        for item in strategy.check_problem(ProblemView(problem), 9)
    )

    strategy = PreSelection(
        6,
        2,
        algorithm=DE(RandomBase(), 1, Binomial(), F=0.5),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=sl.initializer.LHS(8, 8),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=5, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(SetParameter("strategy", "n_candidates", 9))
        with pytest.raises(sl.ReplacementRejectedError):
            runtime.step()
        assert runtime.optimizer.strategy.n_candidates == 6
        runtime.step()


def test_pre_selection_refuses_population_shrink_below_candidates(
    checked_runtime,
) -> None:
    from _support.strategy_builders import rbf_surrogate_manager

    from saealib.acquisition import MeanPrediction
    from saealib.core import ProblemView
    from saealib.diagnostics import Severity
    from saealib.strategy import PreSelection

    problem = sl.benchmarks.sphere(n_var=4)
    too_small = DE(RandomBase(), 1, Binomial(rate=0.9), population_size=8)
    construction = PreSelection(
        12,
        6,
        algorithm=too_small,
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    diagnostics = construction.check_problem(ProblemView(problem), None)
    assert any(
        item.severity is Severity.ERROR and "12" in item.message and "8" in item.message
        for item in diagnostics
    )
    construction_optimizer = Optimizer(
        problem,
        strategy=construction,
        initializer=sl.initializer.LHS(24, 12),
        termination=sl.max_fe(70),
    )
    with pytest.raises(ConfigurationError):
        construction_optimizer.create_runtime(seed=0)

    de = DE(RandomBase(), 1, Binomial(rate=0.9), population_size=12)
    strategy = PreSelection(
        12,
        6,
        algorithm=de,
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=sl.initializer.LHS(24, 12),
        termination=sl.max_fe(70),
    )
    with checked_runtime(optimizer, seed=0, on_rejection="continue") as runtime:
        runtime.step()
        runtime.step()
        runtime.request(SetParameter("strategy.algorithm", "population_size", 8))
        with pytest.warns(RuntimeWarning, match="refused a change"):
            runtime.step()
        assert runtime.optimizer.strategy.algorithm.population_size == 12
        runtime.run()
        assert len(runtime.optimizer.observation.population) == 12


def test_de_runtime_population_size_change_and_invalid_value(checked_runtime) -> None:
    problem = sphere_problem_bounded_by_five()
    de = DE(RandomBase(), 1, Binomial(), population_size=5)
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=de),
        initializer=sl.initializer.LHS(6, 6),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=6, on_rejection="stop") as runtime:
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 6
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 5
        runtime.request(SetParameter("strategy.algorithm", "population_size", 4))
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 4
        runtime.request(SetParameter("strategy.algorithm", "population_size", 0))
        with pytest.raises(sl.ReplacementRejectedError):
            runtime.step()
        assert runtime.optimizer.strategy.algorithm.population_size == 4


def test_de_runtime_refuses_population_growth_beyond_current_rows(
    checked_runtime,
) -> None:
    problem = sphere_problem_bounded_by_five()
    de = DE(RandomBase(), 1, Binomial(), population_size=4)
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=de),
        initializer=FixedRows([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4]]),
        termination=max_gen(2),
    )
    with checked_runtime(optimizer, seed=7, on_rejection="stop") as runtime:
        runtime.step()
        runtime.request(SetParameter("strategy.algorithm", "population_size", 5))
        with pytest.raises(sl.ReplacementRejectedError, match="cannot grow"):
            runtime.step()
        assert runtime.optimizer.strategy.algorithm.population_size == 4


def test_de_runtime_supports_partial_feedback_from_a_planner(checked_runtime) -> None:
    from saealib.evaluation_planner import EvaluateAll, EvaluationPlan

    class PrefixPlanner(EvaluateAll):
        def plan(self, candidates, acquisition):
            del acquisition
            ids = np.asarray(candidates.get_array("id"), dtype=np.int64)[:2]
            return EvaluationPlan.of(ids)

    problem = sphere_problem_bounded_by_five()
    de = DE(RandomBase(), 1, Binomial(rate=0.9), F=0.5)
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=de, evaluation_planner=PrefixPlanner()),
        initializer=sl.initializer.LHS(6, 6),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=13) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        assert len(observation.population) == 6
        ids = observation.population.get_array("id")
        assert len(set(ids.tolist())) == len(ids)
        assert observation.fe == 6 + 3 * 2


def test_de_runtime_refuses_categorical_problem_before_running() -> None:
    problem = Problem(
        lambda x: np.array([float(np.sum(np.asarray(x[:1], dtype=float)))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            sl.ContinuousVariable(0.0, 1.0),
            CategoricalVariable(["a", "b", "c"]),
        ],
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=DE(RandomBase(), 1, Binomial())),
        initializer=sl.initializer.LHS(4, 4),
        termination=max_gen(1),
    )
    with pytest.raises(ConfigurationError, match="categorical"):
        optimizer.create_runtime(seed=1)


def test_de_accepts_a_bounds_repair_part_as_mutant_repair() -> None:
    problem = _sphere()
    de = DE(
        RandomBase(),
        1,
        Binomial(rate=1.0),
        F=1.0,
        mutant_repair=BoundReflect(),
    )
    population = _population(
        problem,
        [[1.0, 1.0], [-1.0, -1.0], [0.5, -0.5], [0.0, 0.0]],
        [[2.0], [2.0], [0.5], [0.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(14)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidates.update_array("f", np.full((4, 1), -1.0))
        result = de.tell(population, candidates, None, comparator=SingleObjective())
    assert len(result) == 4


def test_de_archive_capacity_limits_replaced_parents() -> None:
    seen_archives: list[np.ndarray] = []

    class RecordingBase(Base):
        def __init__(self) -> None:
            pass

        def donor(
            self,
            x,
            target_indices,
            F,  # noqa: N803
            *,
            ranking,
            archive,
            n_differences,
            rng,
        ):
            del F, ranking, n_differences, rng
            seen_archives.append(np.asarray(archive, dtype=float).copy())
            return np.asarray(x[target_indices], dtype=float).copy()

    problem = _sphere()
    de = DE(
        RecordingBase(),
        1,
        Binomial(rate=1.0),
        F=1.0,
        replaced_archive=0.5,
    )
    population = _population(
        problem,
        [[1.0, 1.0], [-1.0, -1.0], [0.5, -0.5], [0.0, 0.0]],
        [[2.0], [2.0], [0.5], [0.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(15)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidates.update_array("f", np.full((4, 1), -1.0))
        updated = de.tell(population, candidates, None, comparator=SingleObjective())
        de.ask(
            updated,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
    assert len(seen_archives[-1]) == 2


def test_de_default_parallel_ask_is_disabled() -> None:
    assert DE(RandomBase(), 1, Binomial())._allows_concurrent_asks is False


def test_gde3_defaults_use_dominance_and_pure_pareto() -> None:
    gde = GDE3()
    assert isinstance(gde.base, RandomBase)
    assert isinstance(gde.crossover, Binomial)
    assert isinstance(gde.replacement, DominanceReplacement)
    assert isinstance(gde.survivor_selection, Truncation)
    assert gde.n_differences == 1
    assert pytest.approx(0.5) == gde.F


def test_gde3_runs_on_biobjective_problem_and_keeps_population_size(
    checked_runtime,
) -> None:
    problem = sl.benchmarks.zdt1(5)
    gde = GDE3()
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=gde),
        initializer=FixedRows(
            [
                [0.2, 0.2, 0.2, 0.2, 0.2],
                [0.4, 0.4, 0.4, 0.4, 0.4],
                [0.6, 0.6, 0.6, 0.6, 0.6],
                [0.8, 0.8, 0.8, 0.8, 0.8],
            ]
        ),
        termination=max_gen(3),
    )
    with checked_runtime(optimizer, seed=12) as runtime:
        runtime.run()
        observation = runtime.optimizer.observation
        assert len(observation.population) == 4
        ids = observation.population.get_array("id")
        assert len(set(ids.tolist())) == len(ids)
        f = observation.population.get_array("f")
        assert np.isfinite(f).all()


def test_gde3_configuration_roundtrip() -> None:
    gde = GDE3(F=0.4, replaced_archive=0.5)
    spec = to_spec(gde)
    rebuilt = build(spec)
    assert type(rebuilt) is GDE3
    assert pytest.approx(0.4) == rebuilt.F
    assert rebuilt.replaced_archive == pytest.approx(0.5)
    assert isinstance(rebuilt.replacement, DominanceReplacement)


class _TargetBase(Base):
    def __init__(self) -> None:
        pass

    def donor(
        self,
        x,
        target_indices,
        F,  # noqa: N803
        *,
        ranking,
        archive,
        n_differences,
        rng,
    ):
        del F, ranking, archive, n_differences, rng
        return np.asarray(x[target_indices], dtype=float).copy()


def _reject_step(runtime, mode: str) -> None:
    if mode == "stop":
        with pytest.raises(sl.ReplacementRejectedError):
            runtime.step()
    else:
        with pytest.warns(RuntimeWarning, match="refused a change"):
            runtime.step()


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_de_and_gde3_live_swaps_are_validated_atomically(
    mode: str, checked_runtime
) -> None:
    problem = sphere_problem_bounded_by_five()
    de = DE(RandomBase(), 1, Binomial(), F=0.5)
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=de),
        initializer=sl.initializer.LHS(5, 5),
        termination=max_gen(6),
    )
    broken = DE(RandomBase(), 1, Binomial(), F=0.5)
    broken.mutant_repair = Binomial()
    broken_optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=broken),
        initializer=sl.initializer.LHS(5, 5),
        termination=max_gen(1),
    )
    with pytest.raises(ConfigurationError):
        broken_optimizer.create_runtime(seed=0)

    with checked_runtime(optimizer, seed=31, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        runtime.request(
            ReplaceComponent("strategy.algorithm.mutant_repair", Binomial())
        )
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.mutant_repair is None
        runtime.request(ReplaceComponent("strategy.algorithm.control", JDEControl()))
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.control is None
        runtime.request(
            ReplaceComponent("strategy.algorithm.mutant_repair", BoundReflect())
        )
        runtime.step()
        assert isinstance(
            runtime.optimizer.strategy.algorithm.mutant_repair, BoundReflect
        )
        runtime.step()
        assert runtime.optimizer.observation.fe > 10

    controlled = DE(
        RandomBase(),
        1,
        Binomial(),
        control=JDEControl(),
    )
    controlled_optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=controlled),
        initializer=sl.initializer.LHS(5, 5),
        termination=max_gen(4),
    )
    with checked_runtime(controlled_optimizer, seed=33, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        algorithm = runtime.optimizer.strategy.algorithm
        original_crossover = algorithm.crossover
        runtime.request(
            ReplaceComponent("strategy.algorithm.crossover", Binomial(rate=0.3))
        )
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.crossover is original_crossover
        runtime.step()

    gde3 = GDE3(F=0.5)
    gde_optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=gde3),
        initializer=sl.initializer.LHS(5, 5),
        termination=max_gen(4),
    )
    with checked_runtime(gde_optimizer, seed=32, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        algorithm = runtime.optimizer.strategy.algorithm
        original_replacement = algorithm.replacement
        runtime.request(
            ReplaceComponent("strategy.algorithm.replacement", OneToOneReplacement())
        )
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.replacement is original_replacement
        runtime.step()

    invalid_gde = GDE3(F=0.5)
    invalid_gde.replacement = OneToOneReplacement()
    invalid_optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=invalid_gde),
        initializer=sl.initializer.LHS(5, 5),
        termination=max_gen(1),
    )
    with pytest.raises(ConfigurationError):
        invalid_optimizer.create_runtime(seed=0)


def test_custom_base_declares_minimum_population_and_check_problem_checks_it() -> None:
    from saealib.core import ProblemView
    from saealib.diagnostics import Severity

    class LimitedBase(Base):
        def __init__(self) -> None:
            pass

        def minimum_population(self, n_differences: int) -> int:
            return 2 * int(n_differences) + 4

        def donor(
            self,
            x,
            target_indices,
            F,  # noqa: N803
            *,
            ranking,
            archive,
            n_differences,
            rng,
        ):
            del F, ranking, archive, n_differences, rng
            return np.asarray(x[target_indices], dtype=float).copy()

    assert RandomBase().minimum_population(2) == 6
    assert BestBase().minimum_population(2) == 5
    assert CurrentToBestBase().minimum_population(2) == 5
    assert CurrentToPBestBase().minimum_population(2) == 5
    assert CurrentToRandomBase().minimum_population(1) == 4
    assert RandomToBestBase().minimum_population(1) == 4
    assert RandomToBestBase().minimum_population(2) == 6
    assert RandomToBestBase().minimum_population(3) == 8
    with pytest.raises(ConfigurationError, match="at least 6"):
        DE(LimitedBase(), 1, Binomial(), population_size=5)
    accepted = DE(LimitedBase(), 1, Binomial(), population_size=6)
    assert accepted.population_size == 6
    checked = DE(LimitedBase(), 1, Binomial())
    diagnostics = checked.check_problem(ProblemView(_sphere()), 5)
    assert any(
        item.severity is Severity.ERROR and "at least 6" in item.message
        for item in diagnostics
    )
    assert not any(
        item.severity is Severity.ERROR
        for item in accepted.check_problem(ProblemView(_sphere()), 6)
    )


def test_gde3_archive_and_jade_learning_use_only_strict_dominance() -> None:
    seen: list[np.ndarray] = []

    class RecordingArchiveBase(Base):
        def __init__(self) -> None:
            pass

        def donor(
            self,
            x,
            target_indices,
            F,  # noqa: N803
            *,
            ranking,
            archive,
            n_differences,
            rng,
        ):
            del F, ranking, n_differences, rng
            seen.append(np.asarray(archive, dtype=float).copy())
            return np.asarray(x[target_indices], dtype=float).copy()

    problem = Problem(
        lambda x: np.array([float(x[0] ** 2), float(x[1] ** 2)]),
        dim=2,
        n_obj=2,
        direction=np.array([-1.0, -1.0]),
        lb=[-1.0, -1.0],
        ub=[1.0, 1.0],
    )
    parent_x = [[1.0, 1.0], [0.6, 0.6], [0.2, 0.2]]
    parent_f = [[1.0, 1.0], [0.6, 0.6], [0.2, 0.2]]
    child_x = [[0.5, 0.5], [0.2, 0.8], [0.5, 0.5]]
    child_f = [[0.5, 0.5], [0.2, 0.8], [0.5, 0.5]]
    gde = GDE3(
        base=RecordingArchiveBase(),
        control=JADEControl(c=0.5),
        replaced_archive=1.0,
    )
    population = _population(
        problem,
        parent_x,
        parent_f,
        template=gde,
        ids=[1, 2, 3],
    )
    offspring = _population(
        problem,
        child_x,
        child_f,
        template=gde,
        ids=[10, 11, 12],
        target_idx=[0, 1, 2],
        f_scale=[0.2, 0.8, 0.4],
        cr=[0.2, 0.8, 0.6],
    )
    comparator = NSGA2()
    with standalone(gde, problem=problem, rng=np.random.default_rng(0)):
        updated = gde.tell(population, offspring, None, comparator=comparator)
        assert 11 in updated.get_array("id")
        assert gde.control.mu_f == pytest.approx(0.35)
        assert gde.control.mu_cr == pytest.approx(0.35)
        gde.ask(
            updated,
            Archive(_attrs(problem, gde)),
            n_offspring=None,
            comparator=comparator,
        )
    assert len(seen) == 1
    np.testing.assert_allclose(seen[0], [[1.0, 1.0]])


def test_de_assembly_rejects_impossible_donor_counts_and_minimum_size() -> None:
    with pytest.raises(ConfigurationError, match=r"n_differences|CurrentToRand"):
        DE(CurrentToRandomBase(), 2, Binomial())
    with pytest.raises(ConfigurationError, match="at least 4"):
        DE(RandomBase(), 1, Binomial(), population_size=3)
    with pytest.raises(ConfigurationError, match="at least 6"):
        DE(RandomBase(), 2, Binomial(), population_size=5)
    assert DE(BestBase(), 1, Binomial(), population_size=3).population_size == 3


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_de_shrink_below_donor_minimum_is_refused_and_run_continues(
    mode: str, checked_runtime
) -> None:
    problem = sphere_problem_bounded_by_five()
    de = DE(RandomBase(), 1, Binomial(), population_size=4)
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=de),
        initializer=sl.initializer.LHS(6, 6),
        termination=max_gen(6),
    )
    with checked_runtime(optimizer, seed=34, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 4
        runtime.request(SetParameter("strategy.algorithm", "population_size", 3))
        _reject_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.population_size == 4
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 4


def test_de_partial_feedback_keeps_identity_for_equal_or_repaired_x() -> None:
    problem = _sphere()
    de = DE(BestBase(), 1, NoCrossover(), F=0.0)
    population = _population(
        problem,
        [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]],
        [[1.0], [4.0], [9.0], [16.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(0)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        np.testing.assert_allclose(
            candidates.get_array("x"), np.tile([1.0, 0.0], (4, 1))
        )
        selected = candidates.extract([3])
        selected.update_array("f", np.array([[1.0]]))
        updated = de.tell(population, selected, None, comparator=SingleObjective())
    np.testing.assert_allclose(updated.get_array("f")[:, 0], [1.0, 4.0, 9.0, 1.0])

    repaired = DE(BestBase(), 1, NoCrossover(), F=0.0)
    with standalone(repaired, problem=problem, rng=np.random.default_rng(0)):
        candidates = repaired.ask(
            population,
            Archive(_attrs(problem, repaired)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        subset = candidates.extract([2, 0])
        subset.update_array("x", np.array([[8.0, -7.0], [6.0, 5.0]], dtype=float))
        subset.update_array("f", np.array([[0.0], [0.0]]))
        updated_repaired = repaired.tell(
            population, subset, None, comparator=SingleObjective()
        )
    np.testing.assert_allclose(
        updated_repaired.get_array("f")[:, 0], [0.0, 4.0, 0.0, 16.0]
    )

    ambiguous = DE(BestBase(), 1, NoCrossover(), F=0.0)
    plain = _population(problem, [[1.0, 0.0]], [[1.0]])
    with standalone(ambiguous, problem=problem, rng=np.random.default_rng(0)):
        ambiguous.ask(
            population,
            Archive(_attrs(problem, ambiguous)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        with pytest.raises(ValidationError, match=r"unique|same coordinates"):
            ambiguous.tell(population, plain, None, comparator=SingleObjective())


@pytest.mark.parametrize(
    ("signs", "expected_archive", "expected_index"),
    [([-1, 1, 1], 1, 1), ([0, 1, 1], 0, 0)],
)
def test_de_stochastic_replacement_outcome_is_not_redrawn(
    signs: list[int], expected_archive: int, expected_index: int
) -> None:
    class ScriptedComparator(SingleObjective):
        def __init__(self) -> None:
            super().__init__()
            self.signs = list(signs)
            self.calls: list[int] = []

        def compare_population(self, population, idx_a, idx_b, *, direction=None):
            del population, idx_a, idx_b, direction
            result = self.signs[min(len(self.calls), len(self.signs) - 1)]
            self.calls.append(result)
            return result

    problem = _sphere()
    de = DE(
        RandomBase(),
        1,
        Binomial(),
        control=SHADEControl(memory_size=2),
        replaced_archive=1.0,
    )
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [[1.0], [2.0], [3.0]],
        template=de,
    )
    child = _population(
        problem,
        [[0.0, 0.0]],
        [[0.0]],
        template=de,
        ids=[4],
        target_idx=[0],
        f_scale=[0.6],
        cr=[0.6],
        cv=[1.0],
    )
    comparator = ScriptedComparator()
    with (
        standalone(de, problem=problem, rng=np.random.default_rng(1)),
        standalone(comparator, problem=problem),
    ):
        updated = de.tell(population, child, None, comparator=comparator)
    assert comparator.calls == [signs[0]]
    assert len(de._archive_x) == expected_archive
    if expected_archive:
        np.testing.assert_allclose(de._archive_x[0], [0.0, 0.0])
    assert de.control.memory_index == expected_index
    assert updated.get_array("f")[0, 0] == pytest.approx(0.0)


def test_de_partial_batches_rotate_target_rows_and_keep_true_targets() -> None:
    problem = Problem(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-10.0, -10.0],
        ub=[10.0, 10.0],
    )
    de = DE(_TargetBase(), 1, Binomial(rate=1.0), F=0.5)
    population = _population(
        problem,
        [[float(index), 0.0] for index in range(6)],
        [[float(index)] for index in range(6)],
        template=de,
    )
    seen: list[int] = []
    with standalone(de, problem=problem, rng=np.random.default_rng(0)):
        for _ in range(3):
            candidates = de.ask(
                population,
                Archive(_attrs(problem, de)),
                n_offspring=2,
                comparator=SingleObjective(),
            )
            targets = candidates.get_array("target_idx")
            assert len(targets) == 2
            assert len(set(int(value) for value in targets)) == 2
            for row, target in enumerate(targets):
                np.testing.assert_allclose(
                    candidates.get_array("x")[row],
                    population.get_array("x")[int(target)],
                )
            seen.extend(int(value) for value in targets)
    assert set(seen) == set(range(6))


def test_de_archive_uniformly_trims_combined_generation_insertions() -> None:
    problem = _sphere()
    counts = {99: 0, 10: 0, 20: 0}
    for seed in range(180):
        de = DE(
            _TargetBase(),
            1,
            Binomial(rate=1.0),
            F=0.5,
            replaced_archive=0.5,
        )
        population = _population(
            problem,
            [[10.0, 0.0], [20.0, 0.0]],
            [[10.0], [20.0]],
            template=de,
        )
        de._archive_x = np.array([[99.0, 0.0]])
        with standalone(de, problem=problem, rng=np.random.default_rng(seed)):
            candidates = de.ask(
                population,
                Archive(_attrs(problem, de)),
                n_offspring=None,
                comparator=SingleObjective(),
            )
            candidates.update_array("f", np.array([[0.0], [1.0]]))
            de.tell(population, candidates, None, comparator=SingleObjective())
        assert len(de._archive_x) == 1
        counts[int(de._archive_x[0, 0])] += 1
    assert all(40 <= value <= 80 for value in counts.values()), counts


def test_de_survivor_indices_are_checked_before_extraction() -> None:
    modes = (
        "scalar",
        "float",
        "negative",
        "out_of_bounds",
        "bool",
        "duplicate",
    )

    class BadSelection(Truncation):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode

        def select(self, pool, n_survivors, rng=None, *, first_child=None, comparator):
            del rng, first_child, comparator
            if self.mode == "scalar":
                return np.intp(0)
            if self.mode == "float":
                return np.arange(n_survivors, dtype=float) + 0.75
            if self.mode == "negative":
                values = np.arange(n_survivors, dtype=np.intp)
                values[0] = -1
                return values
            if self.mode == "out_of_bounds":
                return np.full(n_survivors, len(pool), dtype=np.intp)
            if self.mode == "bool":
                return np.ones(n_survivors, dtype=bool)
            return np.zeros(n_survivors, dtype=np.intp)

    problem = _sphere()
    for mode in modes:
        de = DE(
            BestBase(),
            1,
            Binomial(rate=1.0),
            replacement=DominanceReplacement(),
            population_size=3,
            survivor_selection=BadSelection(mode),
        )
        population = _population(
            problem,
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]],
            [[10.0], [20.0], [30.0], [40.0]],
            template=de,
        )
        with standalone(de, problem=problem, rng=np.random.default_rng(0)):
            candidates = de.ask(
                population,
                Archive(_attrs(problem, de)),
                n_offspring=None,
                comparator=SingleObjective(),
            )
            targets = candidates.get_array("target_idx")
            candidates.update_array(
                "f",
                population.get_array("f")[targets],
            )
            with pytest.raises(ValidationError, match="survivor"):
                de.tell(population, candidates, None, comparator=SingleObjective())


def test_de_ranking_permutations_are_checked_before_indexing() -> None:
    modes = (
        "scalar",
        "float",
        "negative",
        "out_of_bounds",
        "bool",
        "duplicate",
    )

    class BrokenRanking(SingleObjective):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode

        def rank_population(self, population, direction=None):
            del direction
            count = len(population)
            if self.mode == "scalar":
                return np.intp(0)
            if self.mode == "float":
                return np.arange(count, dtype=float) + 0.75
            if self.mode == "negative":
                values = np.arange(count, dtype=np.intp)
                values[0] = -1
                return values
            if self.mode == "out_of_bounds":
                values = np.arange(count, dtype=np.intp)
                values[-1] = count
                return values
            if self.mode == "bool":
                return np.ones(count, dtype=bool)
            return np.zeros(count, dtype=np.intp)

    problem = _sphere()
    de = DE(RandomBase(), 1, Binomial())
    population = _population(
        problem,
        [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]],
        [[10.0], [20.0], [30.0], [40.0]],
        template=de,
    )
    for mode in modes:
        with (
            standalone(de, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError, match="rank_population"),
        ):
            de.ask(
                population,
                Archive(_attrs(problem, de)),
                n_offspring=None,
                comparator=BrokenRanking(mode),
            )


def test_de_tell_matches_pending_children_without_optional_metadata() -> None:
    problem = _sphere()
    de = DE(RandomBase(), 1, Binomial(), F=0.5)
    population = Population(
        [
            PopulationAttribute("x", np.float64, (problem.dim,)),
            PopulationAttribute("f", np.float64, (problem.n_obj,)),
            PopulationAttribute("g", np.float64, (problem.n_constraints,)),
            PopulationAttribute("cv", np.float64, ()),
            PopulationAttribute("id", np.int64, (), -1),
        ],
        init_capacity=4,
    )
    population._extend_internal(
        {
            "x": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            "f": np.array([[0.0], [1.0], [1.0], [2.0]]),
            "g": np.zeros((4, problem.n_constraints)),
            "cv": np.zeros(4),
            "id": np.arange(4, dtype=np.int64),
        },
        preserve_ids=True,
    )
    comparator = SingleObjective()
    with (
        standalone(de, problem=problem, rng=np.random.default_rng(2)),
        standalone(comparator, problem=problem),
    ):
        asked = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=1,
            comparator=comparator,
        )
        child = Population(
            [
                PopulationAttribute("x", np.float64, (problem.dim,)),
                PopulationAttribute("f", np.float64, (problem.n_obj,)),
                PopulationAttribute("g", np.float64, (problem.n_constraints,)),
                PopulationAttribute("cv", np.float64, ()),
                PopulationAttribute("id", np.int64, (), -1),
            ],
            init_capacity=1,
        )
        child._extend_internal(
            {
                "x": asked.get_array("x").copy(),
                "f": np.array([[0.0]]),
                "g": np.zeros((1, problem.n_constraints)),
                "cv": np.zeros(1),
                "id": np.array([-1], dtype=np.int64),
            },
            preserve_ids=True,
        )
        updated = de.tell(population, child, None, comparator=comparator)
    assert len(updated) == len(population)
    assert "F" not in child.schema and "CR" not in child.schema


def test_de_control_setter_accepts_none_and_missing_de_attribute_refuses() -> None:
    de_fixed = DE(RandomBase(), 1, Binomial(), F=0.7)
    assert de_fixed.F == 0.7
    de_fixed.set_params(F=None)
    assert de_fixed.F == 0.5
    de = DE(RandomBase(), 1, Binomial(), control=JDEControl())
    with pytest.raises(ConfigurationError, match="control"):
        de.set_params(F=0.5)
    de.set_params(F=None)
    assert de.F is None
    with pytest.raises(AttributeError, match="not_a_component"):
        getattr(sl.algorithm.de, "not_a_component")


class _ScalarHighRNG:
    def __init__(self) -> None:
        self.choice_calls = 0
        self.random_values = iter([0.0, 1.0])

    def choice(self, a: int, size: int, replace: bool) -> np.ndarray:
        del replace
        self.choice_calls += 1
        return np.zeros(size, dtype=np.int64)

    def random(self, size: int) -> np.ndarray:
        return np.asarray([next(self.random_values) for _ in range(size)])

    def integers(self, low: int, high: int) -> int:
        assert low == 0
        return high - 1


def test_current_to_pbest_random_p_uses_scalar_integer_high() -> None:
    rng = _ScalarHighRNG()
    values = np.arange(40, dtype=float).reshape(20, 2)
    donor = _reference_donor(
        CurrentToPBestBase(random_p=True),
        values,
        np.array([0, 1]),
        np.array([0.5, 0.5]),
        ranking=np.arange(20, dtype=np.int64),
        archive=np.empty((0, 2)),
        n_differences=1,
        rng=rng,
        problem=_sphere(),
    )
    assert donor.shape == (2, 2)
    assert rng.choice_calls == 2


def test_de_tell_with_empty_offspring_returns_parent_copy() -> None:
    class RejectEmptyLearning(JDEControl):
        def learn(
            self,
            population,
            offspring,
            *,
            parent_indices,
            F,  # noqa: N803
            CR,  # noqa: N803
            accepted,
            comparator,
        ) -> None:
            del population, offspring, parent_indices, F, CR, accepted, comparator
            raise AssertionError("empty offspring must return before learning")

    problem = _sphere()
    de = DE(RandomBase(), 1, Binomial(), control=RejectEmptyLearning())
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        [[0.0], [1.0], [1.0], [2.0]],
        template=de,
    )
    empty = population.extract(np.empty(0, dtype=np.int64))
    comparator = SingleObjective()
    with (
        standalone(de, problem=problem, rng=np.random.default_rng(1)),
        standalone(comparator, problem=problem),
    ):
        updated = de.tell(population, empty, None, comparator=comparator)
    np.testing.assert_array_equal(updated.get_array("x"), population.get_array("x"))
    assert updated is not population


def test_de_control_infers_acceptance_when_replacement_child_has_no_id() -> None:
    problem = _sphere()
    control = SHADEControl(memory_size=2)
    de = DE(RandomBase(), 1, Binomial(), control=control)
    attrs = [attr for attr in _attrs(problem, de) if attr.name != "id"]

    def idless_population(xs, fs, **columns) -> Population:
        population = Population(attrs, init_capacity=len(xs))
        values = {
            "x": np.asarray(xs, dtype=float),
            "f": np.asarray(fs, dtype=float),
            "g": np.zeros((len(xs), problem.n_constraints)),
            "cv": np.zeros(len(xs)),
            **columns,
        }
        population._extend_internal(values, preserve_ids=True)
        return population

    population = idless_population(
        [[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        [[1.0], [4.0], [1.0], [2.0]],
    )
    offspring = idless_population(
        [[0.0, 0.0]],
        [[0.0]],
        target_idx=np.array([0]),
        F=np.array([0.5]),
        CR=np.array([0.25]),
    )
    comparator = SingleObjective()
    with (
        standalone(de, problem=problem, rng=np.random.default_rng(0)),
        standalone(comparator, problem=problem),
    ):
        updated = de.tell(population, offspring, None, comparator=comparator)
    assert "id" not in updated.schema
    assert control.memory_index == 1
    assert updated.get_array("f")[0, 0] == 0.0


@pytest.mark.parametrize(
    ("factory", "error", "field"),
    [
        (lambda: DE(RandomBase(), 0, Binomial()), ValidationError, "n_differences"),
        (
            lambda: DE(RandomBase(), 1, Binomial(), population_size=0),
            ValidationError,
            "population_size",
        ),
    ],
)
def test_de_constructor_refusals_report_argument(factory, error, field) -> None:
    with pytest.raises(error, match=field):
        factory()


@pytest.mark.parametrize(
    ("factory", "error", "field"),
    [
        (lambda: EnsembleDE([], CoDEAllocation()), ValidationError, "variant"),
        (
            lambda: EnsembleDE(
                [Variant(RandomBase(), 1, Binomial(), F=0.5)],
                OneToOneReplacement(),
            ),
            ConfigurationError,
            "allocation",
        ),
    ],
)
def test_ensemble_de_constructor_refusals_report_argument(
    factory, error, field
) -> None:
    with pytest.raises(error, match=field):
        factory()


@pytest.mark.parametrize(
    ("factory", "error", "field"),
    [
        (lambda: CurrentToPBestBase(p=0.0), ValidationError, "p"),
        (
            lambda: RandomBase(first_scale_random=1),
            ValidationError,
            "first_scale_random",
        ),
    ],
)
def test_de_base_refusals_report_argument(factory, error, field) -> None:
    with pytest.raises(error, match=field):
        factory()


@pytest.mark.parametrize(
    ("factory", "error", "field"),
    [
        (lambda: JDEControl(tau_f=1.1), ValidationError, "tau_f"),
        (lambda: JADEControl(c=0.0), ValidationError, "c"),
        (lambda: SHADEControl(memory_size=0), ValidationError, "memory_size"),
        (lambda: SaDEControl(learning_period=0), ValidationError, "learning_period"),
    ],
)
def test_de_control_refusals_report_argument(factory, error, field) -> None:
    with pytest.raises(error, match=field):
        factory()


@pytest.mark.parametrize(
    ("factory", "error", "field"),
    [(lambda: SaDEAllocation(learning_period=0), ValidationError, "learning_period")],
)
def test_de_allocation_refusals_report_argument(factory, error, field) -> None:
    with pytest.raises(error, match=field):
        factory()


@pytest.mark.parametrize("replacement", [OneToOneReplacement, DominanceReplacement])
def test_de_replacement_refusals_report_parent_indices(replacement) -> None:
    problem = _sphere()
    de = DE(RandomBase(), 1, Binomial())
    population = _population(problem, [[1.0, 0.0]], [[1.0]], template=de)
    offspring = _population(problem, [[0.0, 0.0]], [[0.0]], template=de)
    component = replacement()
    comparator = SingleObjective()
    with (
        standalone(component, problem=problem),
        standalone(comparator, problem=problem),
        pytest.raises(ValidationError, match="parent_indices"),
    ):
        component.replace(
            population,
            offspring,
            parent_indices=np.array([0.5]),
            comparator=comparator,
        )


def test_de_custom_replacement_records_strict_archive_with_object_key_cache() -> None:
    class RecordingReplacement(OneToOneReplacement):
        def __init__(self) -> None:
            self.calls = 0
            self.result: Population | None = None

        def replace(
            self,
            population,
            offspring,
            *,
            parent_indices,
            comparator,
        ) -> Population:
            self.calls += 1
            self.result = super().replace(
                population,
                offspring,
                parent_indices=parent_indices,
                comparator=comparator,
            )
            return self.result

    class CountingComparator(SingleObjective):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def compare_population(
            self, population, idx_a, idx_b, *, direction=None
        ) -> int:
            self.calls += 1
            return super().compare_population(
                population, idx_a, idx_b, direction=direction
            )

    problem = _sphere()
    replacement = RecordingReplacement()
    de = DE(
        RandomBase(),
        1,
        Binomial(),
        control=SHADEControl(memory_size=2),
        replacement=replacement,
        replaced_archive=1.0,
    )
    attrs = [attr for attr in _attrs(problem, de) if attr.name != "id"]

    def idless_population(xs, fs, **columns) -> Population:
        population = Population(attrs, init_capacity=len(xs))
        values = {
            "x": np.asarray(xs, dtype=float),
            "f": np.asarray(fs, dtype=float),
            "g": np.zeros((len(xs), problem.n_constraints)),
            "cv": np.zeros(len(xs)),
            **columns,
        }
        population._extend_internal(values, preserve_ids=True)
        return population

    population = idless_population(
        [[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        [[1.0], [4.0], [1.0], [2.0]],
    )
    offspring = idless_population(
        [[0.0, 0.0]],
        [[0.0]],
        target_idx=np.array([0]),
        F=np.array([0.5]),
        CR=np.array([0.25]),
    )
    comparator = CountingComparator()
    with (
        standalone(de, problem=problem, rng=np.random.default_rng(0)),
        standalone(comparator, problem=problem),
    ):
        de.tell(population, offspring, None, comparator=comparator)
    assert replacement.calls == 1
    assert replacement.result is not None
    assert "id" not in replacement.result.schema
    assert comparator.calls == 1
    np.testing.assert_array_equal(de._archive_x, [[1.0, 0.0]])
