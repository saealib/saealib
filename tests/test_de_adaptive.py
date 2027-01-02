"""Adaptive DE controls, ensemble DE, and paper-semantics checks."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from _support.de_fixtures import population_attrs as _attrs
from _support.de_fixtures import sphere_problem as _sphere
from _support.problems import sphere_problem_bounded_by_five

import saealib as sl
from saealib import (
    Optimizer,
    Problem,
    ReplaceComponent,
    SetParameter,
    max_fe,
    max_gen,
    standalone,
)
from saealib.algorithm import DE, EnsembleDE
from saealib.algorithm.de import (
    Base,
    CoDEAllocation,
    CoDEControl,
    Control,
    CurrentToBestBase,
    CurrentToPBestBase,
    CurrentToRandomBase,
    DominanceReplacement,
    JADEControl,
    JDEControl,
    MidpointToParentMutantRepair,
    RandomBase,
    RandomToBestBase,
    SaDEAllocation,
    SaDEControl,
    SHADEControl,
    Variant,
)
from saealib.comparator import SingleObjective
from saealib.controller import ParameterSchedule
from saealib.crossover import Binomial, Exponential, NoCrossover
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, Population, PopulationAttribute
from saealib.registry import build, get, to_spec
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation


def _population(
    problem: Problem,
    xs: Any,
    fs: Any,
    *,
    template: DE | EnsembleDE | None = None,
    ids: Any = None,
    target_idx: Any = None,
    variant_idx: Any = None,
    f_scale: Any = None,
    cr: Any = None,
) -> Population:
    attrs = _attrs(problem, template)
    values = {
        "x": np.asarray(xs, dtype=float),
        "f": np.asarray(fs, dtype=float),
        "g": np.zeros((len(xs), problem.n_constraints)),
        "cv": np.zeros(len(xs)),
        "id": np.arange(len(xs), dtype=np.int64)
        if ids is None
        else np.asarray(ids, dtype=np.int64),
    }
    if target_idx is not None:
        values["target_idx"] = np.asarray(target_idx, dtype=np.int64)
    if variant_idx is not None:
        values["variant_idx"] = np.asarray(variant_idx, dtype=np.int64)
    if f_scale is not None:
        values["F"] = np.asarray(f_scale, dtype=float)
    if cr is not None:
        values["CR"] = np.asarray(cr, dtype=float)
    population = Population(attrs, init_capacity=len(xs) + 2)
    population._extend_internal(values, preserve_ids=True)
    return population


class _UniformRNG:
    def __init__(self, values: np.ndarray) -> None:
        self.values = np.asarray(values, dtype=float)

    def random(self, size: tuple[int, ...] | None = None) -> np.ndarray:
        del size
        return self.values.copy()


class _SamplingRNG:
    def __init__(
        self,
        *,
        normal: list[list[float]] | None = None,
        cauchy: list[list[float]] | None = None,
        integers: list[list[int]] | None = None,
    ) -> None:
        self._normal = [list(batch) for batch in (normal or [])]
        self._cauchy = [list(batch) for batch in (cauchy or [])]
        self._integers = [list(batch) for batch in (integers or [])]

    def standard_normal(self, size: int | None = None) -> np.ndarray:
        batch = self._normal.pop(0)
        if size is not None:
            assert len(batch) == size
        return np.asarray(batch, dtype=float)

    def standard_cauchy(self, size: int | None = None) -> np.ndarray:
        batch = self._cauchy.pop(0)
        if size is not None:
            assert len(batch) == size
        return np.asarray(batch, dtype=float)

    def integers(
        self, low: int, high: int | None = None, size: int | None = None
    ) -> np.ndarray:
        del low, high
        batch = self._integers.pop(0)
        if size is not None:
            assert len(batch) == size
        return np.asarray(batch, dtype=np.int64)


class _RecordingChoiceRNG:
    def __init__(
        self,
        choices: list[list[int]] | None = None,
        *,
        pointer: float = 0.1,
        keys: list[float] | None = None,
    ) -> None:
        self.probabilities: list[np.ndarray] = []
        self.pointer = float(pointer)
        self.pointer_calls = 0
        self._choices = [list(batch) for batch in (choices or [])]
        self._keys = keys

    def random(self, size: int | None = None) -> Any:
        if size is None:
            self.pointer_calls += 1
            return self.pointer
        if self._keys is None:
            return np.linspace(0.0, 1.0, int(size), endpoint=False)
        return np.asarray(self._keys[: int(size)], dtype=float)

    def choice(self, a: int, size: int | None = None, p: Any = None) -> np.ndarray:
        assert size is not None
        assert p is not None
        probabilities = np.asarray(p, dtype=float)
        self.probabilities.append(probabilities.copy())
        if self._choices:
            batch = self._choices.pop(0)
            return np.asarray(batch, dtype=np.intp)
        return np.zeros(size, dtype=np.intp)


class _TapeRNG:
    def __init__(
        self,
        *,
        uniforms: list[Any] | None = None,
        choices: list[list[int]] | None = None,
        integers: list[list[int]] | None = None,
        normals: list[list[float]] | None = None,
    ) -> None:
        self._uniforms = list(uniforms or [])
        self._choices = [list(batch) for batch in (choices or [])]
        self._integers = [list(batch) for batch in (integers or [])]
        self._normals = [list(batch) for batch in (normals or [])]
        self._normal_index = 0

    def random(self, size: tuple[int, ...] | int | None = None) -> Any:
        value = self._uniforms.pop(0)
        if size is None:
            return np.asarray(value, dtype=float).reshape(())
        return np.asarray(value, dtype=float).reshape(size)

    def choice(
        self, a: int, size: int | None = None, replace: bool = True
    ) -> np.ndarray:
        del a
        assert not replace
        batch = self._choices.pop(0)
        if size is not None:
            assert len(batch) == size
        return np.asarray(batch, dtype=np.int64)

    def integers(
        self, low: int, high: int | None = None, size: int | None = None
    ) -> Any:
        del low, high
        batch = self._integers.pop(0)
        values = np.asarray(batch, dtype=np.int64)
        if size is None:
            return values.reshape(-1)[0]
        return values.reshape(size)

    def standard_normal(self, size: int | None = None) -> np.ndarray:
        batch = self._normals[self._normal_index]
        self._normal_index += 1
        return np.asarray(batch, dtype=float)


class _RecordingControl(Control):
    def __init__(self, *, f: float = 0.5, cr: float = 0.9) -> None:
        self.f = f
        self.cr = cr
        self.samples: list[np.ndarray] = []
        self.learned: list[tuple[np.ndarray, np.ndarray]] = []

    def sample(self, population, parent_indices, *, rng):
        del population, rng
        targets = np.asarray(parent_indices, dtype=np.int64)
        self.samples.append(targets.copy())
        return (
            np.full(len(targets), self.f),
            np.full(len(targets), self.cr),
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
        del population, F, CR, comparator
        if len(offspring) != len(parent_indices):
            raise ValidationError("control received the wrong number of children")
        self.learned.append(
            (
                np.asarray(parent_indices, dtype=np.int64).copy(),
                np.asarray(accepted, dtype=bool).copy(),
            )
        )


def _candidate_population(
    problem: Problem,
    template: DE | EnsembleDE,
    *,
    xs: Any,
    fs: Any,
    targets: Any,
    variants: Any = None,
    f_scale: Any = None,
    cr: Any = None,
    ids: Any = None,
) -> Population:
    return _population(
        problem,
        xs,
        fs,
        template=template,
        ids=ids,
        target_idx=targets,
        variant_idx=variants,
        f_scale=f_scale,
        cr=cr,
    )


def _donor(
    base: Base,
    x: np.ndarray,
    targets: np.ndarray,
    f_values: np.ndarray,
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
                f_values,
                ranking=ranking,
                archive=archive,
                n_differences=n_differences,
                rng=rng,
            )
        )


def test_jde_control_samples_thresholds_and_inherits_row_values() -> None:
    problem = _sphere()
    template = DE(RandomBase(), 1, Binomial(), control=JDEControl())
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]],
        [[0.0], [1.0], [2.0]],
        template=template,
        f_scale=[0.7, np.nan, 0.4],
        cr=[0.3, np.nan, 0.6],
    )
    draws = np.array(
        [
            [0.05, 0.5, 0.09],
            [0.5, 0.0, 0.5],
            [0.5, 0.05, 0.0],
            [0.0, 0.25, 0.5],
        ]
    )
    control = JDEControl(tau_f=0.1, tau_cr=0.1)
    f_values, cr_values = control.sample(
        population,
        np.array([0, 1, 2]),
        rng=_UniformRNG(draws),
    )
    np.testing.assert_allclose(f_values, [0.55, 0.5, 0.55])
    np.testing.assert_allclose(cr_values, [0.3, 0.25, 0.5])


def test_jde_control_bounds_and_rejects_invalid_thresholds() -> None:
    control = JDEControl(tau_f=1.0, tau_cr=1.0)
    problem = _sphere()
    population = _population(
        problem,
        [[0.0, 0.0], [0.5, 0.5]],
        [[0.0], [1.0]],
        template=DE(RandomBase(), 1, Binomial(), control=control),
    )
    f_values, cr_values = control.sample(
        population,
        np.array([0, 1]),
        rng=_UniformRNG(
            np.array(
                [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 0.0],
                    [1.0, 0.0],
                ]
            )
        ),
    )
    np.testing.assert_allclose(f_values, [1.0, 0.1])
    np.testing.assert_allclose(cr_values, [1.0, 0.0])
    for bad in (-0.1, 1.1, float("nan"), True):
        with pytest.raises(ValidationError):
            JDEControl(tau_f=bad)
        with pytest.raises(ValidationError):
            JDEControl(tau_cr=bad)


def test_jde_values_follow_accepted_children_and_stay_on_rejected_parents() -> None:
    problem = _sphere()
    control = JDEControl(tau_f=0.0, tau_cr=0.0)
    de = DE(RandomBase(), 1, Binomial(), control=control)
    population = _population(
        problem,
        [[1.5, 0.5], [0.5, 1.5], [1.0, 0.0], [0.0, 1.0]],
        [[2.5], [2.5], [1.0], [1.0]],
        template=de,
        f_scale=[0.2, 0.3, 0.4, 0.5],
        cr=[0.1, 0.2, 0.3, 0.4],
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(4)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidate_f = np.full((4, 1), 100.0)
        candidate_f[0] = 0.0
        candidates.update_array("f", candidate_f)
        updated = de.tell(
            population,
            candidates.extract([0, 1]),
            None,
            comparator=SingleObjective(),
        )
        result = control.sample(
            updated, np.array([0, 1]), rng=_UniformRNG(np.zeros((4, 2)))
        )
    np.testing.assert_allclose(result[0], [0.2, 0.3])
    np.testing.assert_allclose(result[1], [0.1, 0.2])


def test_jade_control_samples_distributions_and_updates_means() -> None:
    control = JADEControl(c=0.2)
    problem = _sphere()
    template = DE(RandomBase(), 1, Binomial(), control=control)
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0]],
        [[10.0], [5.0]],
        template=template,
    )
    rng = _SamplingRNG(
        normal=[[-10.0, 10.0]],
        cauchy=[[-50.0, 40.0], [-100.0], [0.0]],
        integers=[],
    )
    f_values, cr_values = control.sample(population, np.array([0, 1]), rng=rng)
    np.testing.assert_allclose(f_values, [0.5, 1.0])
    np.testing.assert_allclose(cr_values, [0.0, 1.0])

    offspring = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0], [0.1, 0.1]],
        [[0.0], [5.0], [1.0]],
        template=template,
        target_idx=[0, 1, 2],
        ids=[10, 11, 12],
    )
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            population,
            offspring,
            parent_indices=np.array([0, 1, 1]),
            F=np.array([0.2, 0.4, 0.8]),
            CR=np.array([0.1, 0.3, 0.7]),
            accepted=np.array([True, True, True]),
            comparator=SingleObjective(),
        )
    assert control.mu_f == pytest.approx(0.8 * 0.5 + 0.2 * 0.68)
    assert control.mu_cr == pytest.approx(0.8 * 0.5 + 0.2 * 0.4)
    assert JADEControl(c=1.0).c == 1.0
    for bad in (0.0, -0.1, 1.1, float("nan"), True):
        with pytest.raises(ValidationError):
            JADEControl(c=bad)


def test_shade_control_samples_memory_and_updates_weighted_means() -> None:
    control = SHADEControl(memory_size=2)
    control.memory_f = np.array([0.4, 0.6])
    control.memory_cr = np.array([0.2, 0.8])
    problem = _sphere()
    template = DE(RandomBase(), 1, Binomial(), control=control)
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0]],
        [[10.0], [20.0]],
        template=template,
    )
    rng = _SamplingRNG(
        integers=[[1, 0]],
        normal=[[0.0, 0.0]],
        cauchy=[[0.0, 0.0]],
    )
    f_values, cr_values = control.sample(population, np.array([0, 1]), rng=rng)
    np.testing.assert_allclose(f_values, [0.6, 0.4])
    np.testing.assert_allclose(cr_values, [0.8, 0.2])

    offspring = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0]],
        [[4.0], [16.0]],
        template=template,
        target_idx=[0, 1],
        ids=[10, 11],
    )
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            population,
            offspring,
            parent_indices=np.array([0, 1]),
            F=np.array([0.5, 0.75]),
            CR=np.array([0.2, 0.8]),
            accepted=np.array([True, True]),
            comparator=SingleObjective(),
        )
    assert control.memory_index == 1
    assert control.memory_cr[0] == pytest.approx(0.44)
    assert control.memory_f[0] == pytest.approx(0.625)

    unchanged_f = control.memory_f.copy()
    unchanged_cr = control.memory_cr.copy()
    tied_offspring = _population(
        problem,
        [[0.5, 0.5]],
        [[10.0]],
        template=template,
        target_idx=[0],
        ids=[12],
    )
    single_parent = population.extract([0])
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            single_parent,
            tied_offspring,
            parent_indices=np.array([0]),
            F=np.array([0.3]),
            CR=np.array([0.9]),
            accepted=np.array([True]),
            comparator=SingleObjective(),
        )
        control.learn(
            single_parent,
            _population(
                problem,
                [[0.25, 0.25]],
                [[0.0]],
                template=template,
                target_idx=[0],
                ids=[13],
            ),
            parent_indices=np.array([0]),
            F=np.array([0.4]),
            CR=np.array([0.6]),
            accepted=np.array([True]),
            comparator=SingleObjective(),
        )
    assert control.memory_index == 0
    assert control.memory_cr[0] == pytest.approx(unchanged_cr[0])
    assert control.memory_f[0] == pytest.approx(unchanged_f[0])
    assert control.memory_cr[1] == pytest.approx(0.6)
    assert control.memory_f[1] == pytest.approx(0.4)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValidationError):
            SHADEControl(memory_size=bad)


def test_shade_control_redraws_nonpositive_scale_from_same_slot() -> None:
    control = SHADEControl(memory_size=2)
    control.memory_f = np.array([0.4, 0.9])
    control.memory_cr = np.array([0.2, 0.8])
    problem = _sphere()
    population = _population(
        problem,
        [[0.0, 0.0]],
        [[0.0]],
        template=DE(RandomBase(), 1, Binomial(), control=control),
    )
    rng = _SamplingRNG(
        integers=[[1]],
        normal=[[0.0]],
        cauchy=[[-20.0], [0.0]],
    )
    f_values, cr_values = control.sample(population, np.array([0]), rng=rng)
    np.testing.assert_allclose(f_values, [0.9])
    np.testing.assert_allclose(cr_values, [0.8])


def test_shade_control_terminal_crossover_option_samples_and_learns() -> None:
    control = SHADEControl(memory_size=2, terminal_cr=True)
    control.memory_f = np.array([0.4, 0.6])
    control.memory_cr = np.array([np.nan, 0.8])
    problem = _sphere()
    template = DE(RandomBase(), 1, Binomial(), control=control)
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0]],
        [[10.0], [20.0]],
        template=template,
    )
    rng = _SamplingRNG(
        integers=[[0, 1]],
        normal=[[0.0]],
        cauchy=[[0.0, 0.0]],
    )
    f_values, cr_values = control.sample(population, np.array([0, 1]), rng=rng)
    np.testing.assert_allclose(f_values, [0.4, 0.6])
    np.testing.assert_allclose(cr_values, [0.0, 0.8])

    for bad in (1, 0, "yes", None):
        with pytest.raises(ValidationError):
            SHADEControl(terminal_cr=bad)
    assert SHADEControl().terminal_cr is False

    offspring = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0]],
        [[4.0], [16.0]],
        template=template,
        target_idx=[0, 1],
        ids=[10, 11],
    )
    control.memory_f = np.array([0.4, 0.6])
    control.memory_cr = np.array([0.2, 0.8])
    control.memory_index = 0
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            population,
            offspring,
            parent_indices=np.array([0, 1]),
            F=np.array([0.5, 0.75]),
            CR=np.array([0.2, 0.8]),
            accepted=np.array([True, True]),
            comparator=SingleObjective(),
        )
    assert control.memory_index == 1
    assert control.memory_f[0] == pytest.approx(0.625)
    assert control.memory_cr[0] == pytest.approx(0.28 / 0.44)

    zero_cr = _population(
        problem,
        [[0.0, 0.0]],
        [[0.0]],
        template=template,
        target_idx=[0],
        ids=[12],
    )
    single = population.extract([0])
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            single,
            zero_cr,
            parent_indices=np.array([0]),
            F=np.array([0.4]),
            CR=np.array([0.0]),
            accepted=np.array([True]),
            comparator=SingleObjective(),
        )
    assert control.memory_index == 0
    assert np.isnan(control.memory_cr[1])
    assert control.memory_f[1] == pytest.approx(0.4)
    assert not np.isnan(control.memory_cr[0])
    control.memory_cr[0] = np.nan
    control.memory_index = 0
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            single,
            zero_cr,
            parent_indices=np.array([0]),
            F=np.array([0.4]),
            CR=np.array([0.5]),
            accepted=np.array([True]),
            comparator=SingleObjective(),
        )
    assert np.isnan(control.memory_cr[0])
    assert control.memory_f[0] == pytest.approx(0.4)
    assert control.memory_index == 1


def test_shade_terminal_crossover_still_updates_scale_memory() -> None:
    problem = _sphere()
    control = SHADEControl(memory_size=2, terminal_cr=True)
    template = DE(RandomBase(), 1, Binomial(), control=control)
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0]],
        [[2.0], [8.0]],
        template=template,
    )
    offspring = _population(
        problem,
        [[0.0, 0.0], [1.0, 1.0]],
        [[1.0], [5.0]],
        template=template,
        target_idx=[0, 1],
        ids=[10, 11],
    )
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            population,
            offspring,
            parent_indices=np.array([0, 1]),
            F=np.array([0.9, 0.3]),
            CR=np.zeros(2),
            accepted=np.array([True, True]),
            comparator=SingleObjective(),
        )
    assert np.isnan(control.memory_cr[0])
    assert control.memory_f[0] == pytest.approx(0.6)
    assert control.memory_index == 1


def test_control_learning_uses_direction_and_partial_feedback() -> None:
    control = _RecordingControl()
    problem = _sphere(direction=1.0)
    de = DE(RandomBase(), 1, Binomial(), control=control)
    population = _population(
        problem,
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.25, 0.25]],
        [[-4.0], [-6.0], [-8.0], [-10.0]],
        template=de,
    )
    jade = JADEControl(c=0.5)
    with standalone(jade, problem=problem, rng=np.random.default_rng(0)):
        offspring = _population(
            problem,
            [[0.5, 0.5], [0.25, 0.25]],
            [[-2.0], [-1.0]],
            template=de,
            target_idx=[0, 1],
            ids=[10, 11],
        )
        jade.learn(
            population,
            offspring,
            parent_indices=np.array([0, 1]),
            F=np.array([0.4, 0.6]),
            CR=np.array([0.3, 0.7]),
            accepted=np.array([True, True]),
            comparator=SingleObjective(),
        )
    assert jade.mu_cr == pytest.approx(0.5 * 0.5 + 0.5 * 0.5)
    assert jade.mu_f == pytest.approx(0.5 * 0.5 + 0.5 * ((0.4**2 + 0.6**2) / 1.0))

    with standalone(de, problem=problem, rng=np.random.default_rng(3)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidates.update_array("f", np.array([[5.0], [-7.0], [-9.0], [-11.0]]))
        subset = candidates.extract([1])
        de.tell(population, subset, None, comparator=SingleObjective())
    np.testing.assert_array_equal(control.learned[-1][0], [1])
    np.testing.assert_array_equal(control.learned[-1][1], [False])


def test_de_archive_keeps_only_strict_improvements_and_resizes_on_shrink() -> None:
    seen: list[np.ndarray] = []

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
            seen.append(np.asarray(archive, dtype=float).copy())
            return np.asarray(x[target_indices], dtype=float).copy()

    problem = _sphere()
    de = DE(
        RecordingBase(),
        1,
        Binomial(rate=1.0),
        F=0.0,
        replaced_archive=1.0,
    )
    population = _population(
        problem,
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        [[1.0], [2.0], [3.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(5)):
        candidates = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidates.update_array("f", np.array([[1.0], [1.5], [4.0]]))
        updated = de.tell(population, candidates, None, comparator=SingleObjective())
        de.ask(
            updated,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
    assert len(seen[-1]) == 1
    np.testing.assert_allclose(seen[-1], np.array([[0.0, 1.0]]))

    resize_de = DE(
        RecordingBase(),
        1,
        Binomial(rate=1.0),
        F=0.0,
        replaced_archive=1.0,
    )
    resize_population = _population(
        problem,
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        [[10.0], [10.0], [10.0]],
        template=resize_de,
    )
    with standalone(resize_de, problem=problem, rng=np.random.default_rng(6)):
        candidates = resize_de.ask(
            resize_population,
            Archive(_attrs(problem, resize_de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidates.update_array("f", np.zeros((3, 1)))
        updated_resize = resize_de.tell(
            resize_population,
            candidates,
            None,
            comparator=SingleObjective(),
        )
    assert len(resize_de._archive_x) == 3
    resize_de.set_params(population_size=2)
    with standalone(resize_de, problem=problem, rng=np.random.default_rng(6)):
        candidates = resize_de.ask(
            updated_resize,
            Archive(_attrs(problem, resize_de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidates.update_array("f", np.full((2, 1), 100.0))
        shrunk = resize_de.tell(
            updated_resize, candidates, None, comparator=SingleObjective()
        )
    assert len(shrunk) == 2
    assert len(resize_de._archive_x) == 2


def test_ensemble_cde_allocates_every_variant_and_keeps_best_child() -> None:
    problem = _sphere()
    controls = [_RecordingControl(f=0.2, cr=0.8), _RecordingControl(f=0.4, cr=0.6)]
    variants = [
        Variant(RandomBase(), 1, Binomial(), control=controls[0]),
        Variant(RandomBase(), 1, Exponential(), control=controls[1]),
    ]
    de = EnsembleDE(variants, CoDEAllocation())
    population = _population(
        problem,
        [[1.5, 0.0], [0.0, 1.5], [0.5, 0.5], [0.25, 0.25]],
        [[10.0], [10.0], [10.0], [10.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(7)):
        candidate = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        assert len(candidate) == 8
        np.testing.assert_array_equal(
            candidate.get_array("target_idx"), [0, 1, 2, 3, 0, 1, 2, 3]
        )
        np.testing.assert_array_equal(
            candidate.get_array("variant_idx"), [0, 0, 0, 0, 1, 1, 1, 1]
        )
        np.testing.assert_allclose(candidate.get_array("F"), [0.2] * 4 + [0.4] * 4)
        np.testing.assert_allclose(candidate.get_array("CR"), [0.8] * 4 + [0.6] * 4)
        np.testing.assert_array_equal(controls[0].samples[-1], [0, 1, 2, 3])
        np.testing.assert_array_equal(controls[1].samples[-1], [0, 1, 2, 3])
        candidate.update_array(
            "f", np.array([[4.0], [2.0], [3.0], [4.0], [1.0], [0.0], [5.0], [6.0]])
        )
        updated = de.tell(
            population,
            candidate.extract([4, 0, 5, 2]),
            None,
            comparator=SingleObjective(),
        )
    np.testing.assert_array_equal(
        updated.get_array("id"),
        [
            candidate.get_array("id")[4],
            candidate.get_array("id")[5],
            candidate.get_array("id")[2],
            population.get_array("id")[3],
        ],
    )
    np.testing.assert_allclose(updated.get_array("f")[:, 0], [1.0, 0.0, 3.0, 10.0])
    np.testing.assert_array_equal(controls[0].learned[-1][0], [0, 2])
    np.testing.assert_array_equal(controls[0].learned[-1][1], [False, True])
    np.testing.assert_array_equal(controls[1].learned[-1][0], [0, 1])
    np.testing.assert_array_equal(controls[1].learned[-1][1], [True, True])


def test_ensemble_partial_feedback_without_metadata_matches_pending_rows() -> None:
    problem = _sphere()
    variants = [
        Variant(RandomBase(), 1, Binomial(rate=0.5), F=0.5),
        Variant(RandomBase(), 1, Binomial(rate=1.0), F=1.0),
    ]
    de = EnsembleDE(variants, CoDEAllocation())
    population = _population(
        problem,
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.25, 0.25]],
        [[10.0], [10.0], [10.0], [10.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(8)):
        candidate = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidate.update_array(
            "f",
            np.array([[2.0], [3.0], [4.0], [5.0], [0.5], [1.0], [2.5], [3.5]]),
        )
        plain = _population(
            problem,
            candidate.get_array("x")[[4, 0]],
            [[0.5], [2.0]],
            template=de,
            ids=[
                int(candidate.get_array("id")[4]),
                int(candidate.get_array("id")[0]),
            ],
        )
        updated = de.tell(population, plain, None, comparator=SingleObjective())
    assert len(updated) == 4
    np.testing.assert_allclose(updated.get_array("f")[:, 0], [0.5, 10.0, 10.0, 10.0])


def test_ensemble_uses_variant_specific_fixed_parameters_and_roundtrips() -> None:
    jde = JDEControl(tau_f=0.2, tau_cr=0.3)
    jade = JADEControl(c=0.2)
    shade = SHADEControl(memory_size=4)
    variants = [
        Variant(RandomBase(), 1, Binomial(), F=0.3),
        Variant(CurrentToPBestBase(p=0.2), 2, Exponential(), control=jde),
        Variant(RandomBase(), 1, Binomial(), control=jade),
        Variant(CurrentToPBestBase(p=0.1), 1, Binomial(), control=shade),
    ]
    de = EnsembleDE(
        variants,
        SaDEAllocation(learning_period=3),
        replaced_archive=1.5,
        population_size=5,
    )
    assert get("algorithm.EnsembleDE") is EnsembleDE
    assert get("algorithm.de.Variant") is Variant
    assert get("algorithm.de.JDEControl") is JDEControl
    assert get("algorithm.de.JADEControl") is JADEControl
    assert get("algorithm.de.SHADEControl") is SHADEControl
    assert get("algorithm.de.CoDEAllocation") is CoDEAllocation
    assert get("algorithm.de.SaDEAllocation") is SaDEAllocation
    spec = to_spec(de)
    assert spec["type"] == "algorithm.EnsembleDE"
    rebuilt = build(spec)
    assert type(rebuilt) is EnsembleDE
    assert len(rebuilt.variants) == 4
    assert isinstance(rebuilt.allocation, SaDEAllocation)
    assert rebuilt.allocation.learning_period == 3
    assert isinstance(rebuilt.variants[1].control, JDEControl)
    assert rebuilt.variants[1].control.tau_f == pytest.approx(0.2)
    assert isinstance(rebuilt.variants[2].control, JADEControl)
    assert rebuilt.variants[2].control.c == pytest.approx(0.2)
    assert isinstance(rebuilt.variants[3].control, SHADEControl)
    assert rebuilt.variants[3].control.memory_size == 4
    assert pytest.approx(0.3) == rebuilt.variants[0].F
    assert rebuilt.variants[1].n_differences == 2
    assert rebuilt.replaced_archive == pytest.approx(1.5)
    assert rebuilt.population_size == 5


def test_sade_allocation_learns_probabilities_after_learning_period() -> None:
    allocation = SaDEAllocation(learning_period=2)
    rng = _RecordingChoiceRNG(pointer=0.1)
    parents, variants = allocation.pairs(2, 3, rng=rng)
    np.testing.assert_array_equal(parents, [0, 1])
    np.testing.assert_array_equal(variants, [0, 1])
    np.testing.assert_allclose(allocation._probabilities, [1 / 3, 1 / 3, 1 / 3])

    problem = _sphere()
    template = DE(RandomBase(), 1, Binomial())
    parent_pop = _population(problem, [[0.0, 0.0]], [[1.0]], template=template)
    offspring = _population(
        problem,
        [[0.0, 0.0], [0.1, 0.1], [0.2, 0.2], [0.3, 0.3]],
        [[0.0], [0.0], [0.5], [0.5]],
        template=template,
    )
    with standalone(allocation, problem=problem, rng=np.random.default_rng(0)):
        allocation.learn(
            parent_pop,
            offspring.extract([0, 1, 2, 3]),
            parent_indices=np.array([0, 0, 0, 0]),
            variant_indices=np.array([0, 0, 1, 2]),
            F=np.full(4, 0.5),
            CR=np.full(4, 0.9),
            accepted=np.array([True, True, False, False]),
            comparator=SingleObjective(),
        )
    allocation.pairs(1, 3, rng=rng)
    np.testing.assert_allclose(allocation._probabilities, [1 / 3, 1 / 3, 1 / 3])

    with standalone(allocation, problem=problem, rng=np.random.default_rng(0)):
        allocation.learn(
            parent_pop,
            offspring.extract([0, 1, 2, 3]),
            parent_indices=np.array([0, 0, 0, 0]),
            variant_indices=np.array([0, 0, 1, 2]),
            F=np.full(4, 0.5),
            CR=np.full(4, 0.9),
            accepted=np.array([True, True, True, False]),
            comparator=SingleObjective(),
        )
    rng = _RecordingChoiceRNG(pointer=0.99)
    _, variants = allocation.pairs(2, 3, rng=rng)
    np.testing.assert_array_equal(variants, [0, 2])
    rates = np.array([1.0, 0.5, 0.0])
    adjusted = rates + 0.01
    expected = adjusted / adjusted.sum()
    np.testing.assert_allclose(allocation._probabilities, expected)

    with standalone(allocation, problem=problem, rng=np.random.default_rng(0)):
        allocation.learn(
            parent_pop,
            offspring.extract([0, 1, 2, 3]),
            parent_indices=np.array([0, 0, 0, 0]),
            variant_indices=np.array([0, 1, 2, 2]),
            F=np.full(4, 0.5),
            CR=np.full(4, 0.9),
            accepted=np.array([False, False, True, True]),
            comparator=SingleObjective(),
        )
    rates = np.array([2.0 / 3.0, 0.5, 2.0 / 3.0])
    adjusted = rates + 0.01
    np.testing.assert_allclose(allocation._probabilities, adjusted / adjusted.sum())
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValidationError):
            SaDEAllocation(learning_period=bad)


def test_code_control_samples_fixed_parameter_pairs() -> None:
    problem = _sphere()
    population = _population(problem, [[0.0, 0.0]], [[1.0]])
    control = CoDEControl()
    rng = _TapeRNG(integers=[[0, 2, 1]])
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        f_values, cr_values = control.sample(population, np.array([0, 0, 0]), rng=rng)
    np.testing.assert_allclose(f_values, [1.0, 0.8, 1.0])
    np.testing.assert_allclose(cr_values, [0.1, 0.2, 0.9])
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        empty_f, empty_cr = control.sample(
            population, np.empty(0, dtype=np.int64), rng=_TapeRNG()
        )
    assert empty_f.shape == (0,) and empty_cr.shape == (0,)
    bad = _TapeRNG(integers=[[0, 3]])
    with (
        standalone(control, problem=problem, rng=np.random.default_rng(0)),
        pytest.raises(ValidationError),
    ):
        control.sample(population, np.array([0, 0]), rng=bad)


def test_random_base_first_scale_random_uses_uniform_first_pair() -> None:
    problem = _sphere()
    x = np.arange(12, dtype=float).reshape(6, 2)
    targets = np.array([2], dtype=np.int64)
    F = np.array([0.4])
    ranking = np.arange(6, dtype=np.int64)
    rng = _TapeRNG(uniforms=[np.array([0.25])], choices=[[0, 1, 2, 3, 4]])
    donor = _donor(
        RandomBase(first_scale_random=True),
        x,
        targets,
        F,
        ranking=ranking,
        archive=np.empty((0, 2)),
        n_differences=2,
        rng=rng,
        problem=problem,
    )
    expected = x[0] + 0.25 * (x[1] - x[3]) + 0.4 * (x[4] - x[5])
    np.testing.assert_allclose(donor[0], expected)
    default_rng = _TapeRNG(choices=[[0, 1, 2, 3, 4]])
    default_donor = _donor(
        RandomBase(),
        x,
        targets,
        F,
        ranking=ranking,
        archive=np.empty((0, 2)),
        n_differences=2,
        rng=default_rng,
        problem=problem,
    )
    expected_default = x[0] + 0.4 * (x[1] - x[3] + x[4] - x[5])
    np.testing.assert_allclose(default_donor[0], expected_default)
    with pytest.raises(ValidationError):
        RandomBase(first_scale_random=1)  # type: ignore[arg-type]


def test_random_to_best_base_formula_and_distinct_parents() -> None:
    problem = _sphere()
    x = np.arange(12, dtype=float).reshape(6, 2)
    targets = np.array([2], dtype=np.int64)
    F = np.array([0.5])
    ranking = np.array([4, 1, 2, 0, 3, 5], dtype=np.int64)
    rng = _TapeRNG(choices=[[0, 1, 2, 3, 4]])
    donor = _donor(
        RandomToBestBase(),
        x,
        targets,
        F,
        ranking=ranking,
        archive=np.empty((0, 2)),
        n_differences=2,
        rng=rng,
        problem=problem,
    )
    expected = x[0] + 0.5 * (x[4] - x[0] + (x[1] - x[3]) + (x[4] - x[5]))
    np.testing.assert_allclose(donor[0], expected)
    small = x[:5]
    with pytest.raises(ValidationError):
        _donor(
            RandomToBestBase(),
            small,
            targets,
            F,
            ranking=np.arange(5, dtype=np.int64),
            archive=np.empty((0, 2)),
            n_differences=2,
            rng=_TapeRNG(),
            problem=problem,
        )


def test_current_to_rand_base_formula_and_no_crossover_passthrough() -> None:
    problem = _sphere()
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    targets = np.array([1], dtype=np.int64)
    F = np.array([0.5])
    rng = _TapeRNG(uniforms=[np.array([0.25])], choices=[[0, 1, 2]])
    donor = _donor(
        CurrentToRandomBase(),
        x,
        targets,
        F,
        ranking=np.arange(4, dtype=np.int64),
        archive=np.empty((0, 2)),
        n_differences=1,
        rng=rng,
        problem=problem,
    )
    expected = x[1] + 0.25 * (x[0] - x[1]) + 0.5 * (x[2] - x[3])
    np.testing.assert_allclose(donor[0], expected)
    with pytest.raises(ValidationError):
        _donor(
            CurrentToRandomBase(),
            x,
            targets,
            F,
            ranking=np.arange(4, dtype=np.int64),
            archive=np.empty((0, 2)),
            n_differences=2,
            rng=_TapeRNG(),
            problem=problem,
        )
    crossover = NoCrossover()
    parents = np.stack([x[:2], np.array([[9.0, 9.0], [8.0, 8.0]])], axis=1)
    with standalone(crossover, problem=problem, rng=np.random.default_rng(0)):
        out = crossover.crossover_batch(parents, rng=_TapeRNG())
        out_rate = crossover.crossover_batch_with_rate(
            parents, np.array([0.1, 0.9]), rng=_TapeRNG()
        )
    np.testing.assert_allclose(out[:, 0, :], parents[:, 1, :])
    np.testing.assert_allclose(out_rate[:, 0, :], parents[:, 1, :])
    assert isinstance(crossover, NoCrossover)
    assert get("crossover.NoCrossover") is NoCrossover


def test_sade_control_samples_and_learns_median_cr_per_window() -> None:
    problem = _sphere()
    control = SaDEControl(learning_period=2)
    population = _population(problem, [[0.0, 0.0]], [[1.0]])
    sample_rng = _TapeRNG(normals=[[0.0, 1.0], [0.0, -1.0]])
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        f_values, cr_values = control.sample(
            population, np.array([0, 0]), rng=sample_rng
        )
    np.testing.assert_allclose(f_values, [0.5, 0.8])
    np.testing.assert_allclose(cr_values, [0.5, 0.4])
    clipped = _TapeRNG(normals=[[100.0, -100.0], [100.0, -100.0]])
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        f_values, cr_values = control.sample(population, np.array([0, 0]), rng=clipped)
    np.testing.assert_allclose(f_values, [1.0, 0.0])
    np.testing.assert_allclose(cr_values, [1.0, 0.0])

    template = DE(RandomBase(), 1, Binomial())
    offspring = _population(
        problem,
        [[0.0, 0.0], [0.1, 0.1]],
        [[0.5], [0.5]],
        template=template,
    )
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            population,
            offspring,
            parent_indices=np.array([0, 0]),
            F=np.array([0.5, 0.5]),
            CR=np.array([0.2, 0.8]),
            accepted=np.array([True, False]),
            comparator=SingleObjective(),
        )
    assert control.median_cr == pytest.approx(0.5)
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            population,
            offspring,
            parent_indices=np.array([0, 0]),
            F=np.array([0.5, 0.5]),
            CR=np.array([0.4, 0.6]),
            accepted=np.array([True, True]),
            comparator=SingleObjective(),
        )
    assert control.median_cr == pytest.approx(0.4)
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            population,
            offspring.extract([0]),
            parent_indices=np.array([0]),
            F=np.array([0.5]),
            CR=np.array([0.9]),
            accepted=np.array([False]),
            comparator=SingleObjective(),
        )
    assert control.median_cr == pytest.approx(0.5)
    for bad_rng in (
        _TapeRNG(normals=[[0.0, 0.0], [0.0]]),
        _TapeRNG(normals=[[float("nan"), 0.0], [0.0, 0.0]]),
    ):
        with (
            standalone(control, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError),
        ):
            control.sample(population, np.array([0, 0]), rng=bad_rng)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValidationError):
            SaDEControl(learning_period=bad)


def test_ensemble_cde_and_sade_paper_recipes_preserve_user_variants() -> None:
    problem = _sphere()
    code_variants = [
        Variant(RandomBase(), 1, Binomial(), control=CoDEControl()),
        Variant(
            RandomBase(first_scale_random=True),
            2,
            Binomial(),
            control=CoDEControl(),
        ),
        Variant(CurrentToRandomBase(), 1, NoCrossover(), control=CoDEControl()),
    ]
    code = EnsembleDE(code_variants, CoDEAllocation())
    population = _population(
        problem,
        [
            [1.5, 0.0],
            [0.0, 1.5],
            [0.5, 0.5],
            [0.25, 0.25],
            [-1.5, 0.5],
            [0.75, -1.25],
        ],
        [[10.0]] * 6,
        template=code,
    )
    with standalone(code, problem=problem, rng=np.random.default_rng(5)):
        candidate = code.ask(
            population,
            Archive(_attrs(problem, code)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
    assert len(candidate) == 18
    settings = {(1.0, 0.1), (1.0, 0.9), (0.8, 0.2)}
    pairs = zip(candidate.get_array("F"), candidate.get_array("CR"))
    assert all((round(float(f), 6), round(float(cr), 6)) in settings for f, cr in pairs)

    sade_control = SaDEControl(learning_period=2)
    user_variant = Variant(RandomBase(), 1, Binomial(), F=0.3)
    sade_variants = [
        Variant(RandomBase(), 1, Binomial(), control=sade_control),
        Variant(CurrentToBestBase(), 2, Binomial(), control=SaDEControl(2)),
        Variant(RandomBase(), 2, Binomial(), control=SaDEControl(2)),
        Variant(CurrentToRandomBase(), 1, NoCrossover(), control=SaDEControl(2)),
        user_variant,
    ]
    sade = EnsembleDE(
        sade_variants,
        SaDEAllocation(learning_period=2),
        replaced_archive=1.0,
    )
    assert pytest.approx(0.3) == sade.variants[-1].F
    assert isinstance(sade.variants[-1].control, type(None))
    np.testing.assert_allclose(sade.variants[0].control.median_cr, 0.5)
    rebuilt_random = build(to_spec(RandomBase(first_scale_random=True)))
    assert isinstance(rebuilt_random, RandomBase)
    assert rebuilt_random.first_scale_random is True
    assert isinstance(build(to_spec(RandomToBestBase())), RandomToBestBase)
    assert isinstance(build(to_spec(CurrentToRandomBase())), CurrentToRandomBase)
    assert isinstance(build(to_spec(NoCrossover())), NoCrossover)
    assert isinstance(build(to_spec(CoDEControl())), CoDEControl)
    rebuilt_sa_control = build(to_spec(SaDEControl(learning_period=3)))
    assert isinstance(rebuilt_sa_control, SaDEControl)
    assert rebuilt_sa_control.learning_period == 3
    rebuilt_sade = build(to_spec(sade))
    assert isinstance(rebuilt_sade, EnsembleDE)
    assert isinstance(rebuilt_sade.variants[-1].control, type(None))
    assert pytest.approx(0.3) == rebuilt_sade.variants[-1].F
    assert isinstance(rebuilt_sade.variants[1].base, CurrentToBestBase)
    assert isinstance(rebuilt_sade.variants[3].crossover, NoCrossover)
    assert isinstance(rebuilt_sade.variants[0].control, SaDEControl)
    assert rebuilt_sade.variants[0].control.learning_period == 2


def test_code_and_sade_controls_reject_malformed_learning_inputs() -> None:
    problem = _sphere()
    template = DE(RandomBase(), 1, Binomial())
    parent_pop = _population(problem, [[0.0, 0.0]], [[1.0]], template=template)
    offspring = _population(
        problem,
        [[0.0, 0.0], [0.1, 0.1]],
        [[0.0], [0.0]],
        template=template,
    )
    for control in (CoDEControl(), SaDEControl(learning_period=2)):
        with standalone(control, problem=problem, rng=np.random.default_rng(0)):
            for kwargs in (
                {
                    "F": np.array([0.5]),
                    "CR": np.array([0.9, 0.8]),
                    "accepted": [True, False],
                },
                {
                    "F": np.array([0.5, 0.5]),
                    "CR": np.array([1.5, 0.8]),
                    "accepted": [True, False],
                },
                {
                    "F": np.array([0.5, 0.5]),
                    "CR": np.array([0.9, 0.8]),
                    "accepted": [True],
                },
                {
                    "F": np.array([0.5, 0.5]),
                    "CR": np.array([0.9, 0.8]),
                    "accepted": [True, False],
                    "parent_indices": [0, 2],
                },
            ):
                call = {
                    "parent_indices": np.array([0, 0]),
                    **kwargs,
                }
                with pytest.raises(ValidationError):
                    control.learn(
                        parent_pop,
                        offspring,
                        parent_indices=np.asarray(call["parent_indices"], dtype=int),
                        F=call["F"],
                        CR=call["CR"],
                        accepted=np.asarray(call["accepted"]),
                        comparator=SingleObjective(),
                    )
    control = SaDEControl(learning_period=2)
    with (
        standalone(control, problem=problem, rng=np.random.default_rng(0)),
        pytest.raises(ValidationError),
    ):
        control.learn(
            parent_pop,
            offspring,
            parent_indices=np.array([0, 0]),
            F=np.array([np.nan, 0.5]),
            CR=np.array([0.5, 0.5]),
            accepted=np.array([True, False]),
            comparator=SingleObjective(),
        )
    assert control.median_cr == pytest.approx(0.5)
    assert len(control._cr_history) == 0


def test_ensemble_runtime_runs_paper_code_and_sade_recipes(checked_runtime) -> None:
    problem = sphere_problem_bounded_by_five()
    code_variants = [
        Variant(RandomBase(), 1, Binomial(), control=CoDEControl()),
        Variant(
            RandomBase(first_scale_random=True),
            2,
            Binomial(),
            control=CoDEControl(),
        ),
        Variant(CurrentToRandomBase(), 1, NoCrossover(), control=CoDEControl()),
    ]
    sade_variants = [
        Variant(
            RandomBase(),
            1,
            Binomial(),
            control=SaDEControl(learning_period=2),
        ),
        Variant(
            CurrentToBestBase(),
            2,
            Binomial(),
            control=SaDEControl(learning_period=2),
        ),
        Variant(
            RandomBase(),
            2,
            Binomial(),
            control=SaDEControl(learning_period=2),
        ),
        Variant(
            CurrentToRandomBase(),
            1,
            NoCrossover(),
            control=SaDEControl(learning_period=2),
        ),
    ]
    for algorithm in (
        EnsembleDE(code_variants, CoDEAllocation()),
        EnsembleDE(sade_variants, SaDEAllocation(learning_period=2)),
    ):
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=sl.initializer.LHS(6, 6),
            termination=max_gen(2),
        )
        with checked_runtime(optimizer, seed=24) as runtime:
            runtime.run()
            observation = runtime.optimizer.observation
            population = observation.population
            assert len(population) == 6
            ids = population.get_array("id")
            assert len(set(ids.tolist())) == len(ids)
            assert np.isfinite(population.get_array("f")).all()


def test_ensemble_rejects_wrong_parts_and_handles_categorical_problem() -> None:
    variant = Variant(RandomBase(), 1, Binomial(), F=0.5)
    with pytest.raises(ValidationError):
        EnsembleDE([], CoDEAllocation())
    with pytest.raises(ConfigurationError):
        EnsembleDE([variant, "not a variant"], CoDEAllocation())
    with pytest.raises(ConfigurationError):
        EnsembleDE([variant], "allocation")
    with pytest.raises(ConfigurationError):
        EnsembleDE([variant], CoDEAllocation(), replacement=RandomBase())
    with pytest.raises(ConfigurationError):
        Variant("rand", 1, Binomial())
    with pytest.raises(ConfigurationError):
        Variant(RandomBase(), 1, "bin")
    with pytest.raises(ConfigurationError):
        Variant(RandomBase(), 1, Binomial(rate=0.9), control=JADEControl())
    with pytest.raises(ConfigurationError):
        Variant(RandomBase(), 1, Binomial(), F=0.5, control=JADEControl())
    with pytest.raises(ConfigurationError):
        Variant(RandomBase(), 1, sl.crossover.SBX(prob=0.9, eta=2.0))
    with pytest.raises(ValidationError):
        Variant(RandomBase(), 0, Binomial())
    with pytest.raises(ValidationError):
        Variant(RandomBase(), 1, Binomial(), F=-0.1)
    de = EnsembleDE([variant], CoDEAllocation())
    categorical = Problem(
        lambda x: np.array([0.0]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        variables=[
            sl.ContinuousVariable(0.0, 1.0),
            sl.CategoricalVariable(["a", "b", "c"]),
        ],
    )
    from saealib.core import ProblemView

    diagnostics = de.check_problem(ProblemView(categorical), None)
    assert diagnostics and "categorical" in diagnostics[0].message


def test_ensemble_tell_rejects_malformed_metadata_and_missing_feedback() -> None:
    problem = _sphere()
    variants = [
        Variant(RandomBase(), 1, Binomial(rate=0.5), F=0.5),
        Variant(RandomBase(), 1, Binomial(rate=1.0), F=1.0),
    ]
    de = EnsembleDE(variants, CoDEAllocation())
    population = _population(
        problem,
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.25, 0.25]],
        [[10.0], [10.0], [10.0], [10.0]],
        template=de,
    )
    with standalone(de, problem=problem, rng=np.random.default_rng(9)):
        candidate = de.ask(
            population,
            Archive(_attrs(problem, de)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        candidate.update_array("f", np.zeros((len(candidate), 1)))
        for column, value in (
            ("target_idx", np.full(len(candidate), 9, dtype=np.int64)),
            ("variant_idx", np.full(len(candidate), 9, dtype=np.int64)),
            ("F", np.full(len(candidate), np.nan)),
            ("CR", np.full(len(candidate), 2.0)),
        ):
            broken = candidate.extract(np.arange(len(candidate)))
            broken.update_array(column, value)
            with pytest.raises(ValidationError):
                de.tell(population, broken, None, comparator=SingleObjective())

    fresh = EnsembleDE(variants, CoDEAllocation())
    plain = _population(
        problem,
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.25, 0.25]],
        [[10.0], [10.0], [10.0], [10.0]],
    )
    with (
        standalone(fresh, problem=problem, rng=np.random.default_rng(9)),
        pytest.raises(ValidationError, match="columns"),
    ):
        fresh.tell(plain, plain, None, comparator=SingleObjective())


def _lpsr_after_generation(state, n_init: int, n_min: int, max_fe: int) -> int:
    if state.fe <= n_init:
        return n_init
    ratio = min(1.0, max(0.0, float(state.fe) / float(max_fe)))
    return max(n_min, round(n_init + (n_min - n_init) * ratio))


def test_lshade_generation_timed_schedule_recipe_keeps_first_generation_full(
    checked_runtime,
) -> None:
    problem = sphere_problem_bounded_by_five()
    de = DE(
        CurrentToPBestBase(p=0.2),
        1,
        Binomial(),
        control=SHADEControl(memory_size=4, terminal_cr=True),
        mutant_repair=MidpointToParentMutantRepair(),
        replaced_archive=2.0,
        population_size=8,
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=de),
        initializer=sl.initializer.LHS(8, 8),
        termination=max_fe(56),
    )
    sizes: list[int] = []
    fes: list[int] = []
    with checked_runtime(optimizer, seed=21) as runtime:
        runtime.add_controller(
            ParameterSchedule(
                "strategy.algorithm",
                "population_size",
                lambda state: _lpsr_after_generation(state, 8, 4, 56),
            )
        )
        runtime.step()
        for _ in range(12):
            if runtime.optimizer.observation.fe >= 56:
                break
            runtime.step()
            observation = runtime.optimizer.observation
            sizes.append(len(observation.population))
            fes.append(int(observation.fe))
    assert fes[0] == 16
    assert sizes[0] == 8
    assert fes[-1] == 59
    assert sizes[-1] == 4
    assert all(later <= earlier for earlier, later in pairwise(sizes))


def test_real_jade_shade_and_lshade_use_archived_parents_in_trials() -> None:
    problem = _sphere()
    algorithms = [
        (
            "JADE",
            DE(
                CurrentToPBestBase(p=0.5),
                1,
                Binomial(),
                control=JADEControl(c=0.1),
                replaced_archive=1.0,
            ),
        ),
        (
            "SHADE",
            DE(
                CurrentToPBestBase(p=0.5, random_p=True),
                1,
                Binomial(),
                control=SHADEControl(memory_size=4),
                mutant_repair=MidpointToParentMutantRepair(),
                replaced_archive=1.0,
            ),
        ),
        (
            "L-SHADE",
            DE(
                CurrentToPBestBase(p=0.5),
                1,
                Binomial(),
                control=SHADEControl(memory_size=4, terminal_cr=True),
                mutant_repair=MidpointToParentMutantRepair(),
                replaced_archive=2.0,
                population_size=6,
            ),
        ),
    ]
    xs = np.array(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [-1.0, -1.0]]
    )
    fs = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])
    for _, algorithm in algorithms:
        population = _population(problem, xs, fs, template=algorithm)
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(12)):
            candidates = algorithm.ask(
                population,
                Archive(_attrs(problem, algorithm)),
                n_offspring=None,
                comparator=SingleObjective(),
            )
            candidates.update_array("f", np.zeros((len(candidates), 1)))
            updated = algorithm.tell(
                population, candidates, None, comparator=SingleObjective()
            )
        archived = algorithm._archive_x.copy()
        assert len(archived) > 0
        altered = archived + 0.5
        with standalone(algorithm, problem=problem, rng=np.random.default_rng(99)):
            algorithm._archive_x = archived
            first = algorithm.ask(
                updated,
                Archive(_attrs(problem, algorithm)),
                n_offspring=None,
                comparator=SingleObjective(),
            ).get_array("x")
            algorithm._archive_x = altered
            second = algorithm.ask(
                updated,
                Archive(_attrs(problem, algorithm)),
                n_offspring=None,
                comparator=SingleObjective(),
            ).get_array("x")
        assert not np.array_equal(first, second)


def test_de_archive_and_terminal_control_options_serialize_and_rebuild() -> None:
    base = CurrentToPBestBase(p=0.25, random_p=True)
    assert get("algorithm.de.CurrentToPBestBase") is CurrentToPBestBase
    rebuilt_base = build(to_spec(base))
    assert type(rebuilt_base) is CurrentToPBestBase
    assert rebuilt_base.p == pytest.approx(0.25)
    assert rebuilt_base.random_p is True

    control = SHADEControl(memory_size=7, terminal_cr=True)
    assert get("algorithm.de.SHADEControl") is SHADEControl
    rebuilt_control = build(to_spec(control))
    assert type(rebuilt_control) is SHADEControl
    assert rebuilt_control.memory_size == 7
    assert rebuilt_control.terminal_cr is True


def test_adaptive_de_runtime_runs_and_lshade_shrinks_with_schedule(
    checked_runtime,
) -> None:
    problem = sphere_problem_bounded_by_five()

    def lpsr(ratio: float) -> int:
        return max(4, round(8 + (4 - 8) * ratio))

    de = DE(
        CurrentToPBestBase(p=0.2),
        1,
        Binomial(),
        control=SHADEControl(memory_size=4),
        mutant_repair=MidpointToParentMutantRepair(),
        replaced_archive=2.0,
        population_size=8,
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=de),
        initializer=sl.initializer.LHS(8, 8),
        termination=max_fe(64),
    )
    lengths: list[int] = []
    with checked_runtime(optimizer, seed=21) as runtime:
        runtime.add_controller(
            ParameterSchedule(
                "strategy.algorithm",
                "population_size",
                lpsr,
                max_fe=64,
            )
        )
        for _ in range(8):
            if runtime.optimizer.observation.fe >= 64:
                break
            runtime.step()
            lengths.append(len(runtime.optimizer.observation.population))
        observation = runtime.optimizer.observation
        population = observation.population
        ids = population.get_array("id")
        assert len(set(ids.tolist())) == len(ids)
        assert len(population) <= 8
        assert len(population) >= 4
        archive = runtime.optimizer.strategy.algorithm._archive_x
        assert len(archive) <= int(np.floor(2.0 * len(population)))
    assert all(later <= earlier for earlier, later in pairwise(lengths))

    for control in (JDEControl(), JADEControl(), SHADEControl(memory_size=3)):
        algorithm = DE(
            RandomBase(),
            1,
            Binomial(),
            control=control,
            replaced_archive=1.0,
        )
        run_optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=sl.initializer.LHS(5, 5),
            termination=max_gen(2),
        )
        with checked_runtime(run_optimizer, seed=22) as runtime:
            runtime.run()
            assert len(runtime.optimizer.observation.population) == 5


def test_ensemble_runtime_runs_cde_and_sade_ensembles(checked_runtime) -> None:
    problem = sphere_problem_bounded_by_five()
    cde_variants = [
        Variant(RandomBase(), 1, Binomial(), F=0.5),
        Variant(CurrentToPBestBase(p=0.2), 1, Exponential(), F=0.8),
    ]
    sade_variants = [
        Variant(RandomBase(), 1, Binomial(), control=JADEControl(c=0.1)),
        Variant(CurrentToPBestBase(p=0.2), 2, Binomial(), control=SHADEControl(3)),
    ]
    for algorithm in (
        EnsembleDE(cde_variants, CoDEAllocation()),
        EnsembleDE(sade_variants, SaDEAllocation(learning_period=2)),
    ):
        optimizer = Optimizer(
            problem,
            strategy=Direct(algorithm=algorithm),
            initializer=sl.initializer.LHS(5, 5),
            termination=max_gen(3),
        )
        with checked_runtime(optimizer, seed=23) as runtime:
            runtime.run()
            observation = runtime.optimizer.observation
            population = observation.population
            assert len(population) == 5
            ids = population.get_array("id")
            assert len(set(ids.tolist())) == len(ids)
            assert np.isfinite(population.get_array("f")).all()


def _reject_runtime_step(runtime, mode: str) -> None:
    if mode == "stop":
        with pytest.raises(sl.ReplacementRejectedError):
            runtime.step()
    else:
        with pytest.warns(RuntimeWarning, match="refused a change"):
            runtime.step()


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_ensemble_live_swaps_validate_variants_atomically(
    mode: str, checked_runtime
) -> None:
    problem = sphere_problem_bounded_by_five()
    variants = [
        Variant(RandomBase(), 1, Binomial(), control=JDEControl()),
        Variant(CurrentToPBestBase(p=0.2), 2, Binomial(), F=0.5),
    ]
    ensemble = EnsembleDE(variants, CoDEAllocation())
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=ensemble),
        initializer=sl.initializer.LHS(6, 6),
        termination=max_gen(6),
    )
    with checked_runtime(optimizer, seed=41, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        algorithm = runtime.optimizer.strategy.algorithm
        original = list(algorithm.variants)
        runtime.request(
            ReplaceComponent(
                "strategy.algorithm.variants",
                [Variant(RandomBase(), 1, Binomial(), F=0.5), "not a variant"],
            )
        )
        _reject_runtime_step(runtime, mode)
        assert list(runtime.optimizer.strategy.algorithm.variants) == original
        runtime.request(
            ReplaceComponent(
                "strategy.algorithm.variants[1].base", CurrentToRandomBase()
            )
        )
        _reject_runtime_step(runtime, mode)
        assert isinstance(
            runtime.optimizer.strategy.algorithm.variants[1].base,
            CurrentToPBestBase,
        )
        runtime.request(
            ReplaceComponent(
                "strategy.algorithm.variants[0].crossover", Binomial(rate=0.3)
            )
        )
        _reject_runtime_step(runtime, mode)
        assert isinstance(
            runtime.optimizer.strategy.algorithm.variants[0].crossover, Binomial
        )
        assert runtime.optimizer.strategy.algorithm.variants[0].crossover.rate is None
        runtime.request(
            ReplaceComponent("strategy.algorithm.mutant_repair", Binomial())
        )
        _reject_runtime_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.mutant_repair is None
        runtime.step()
        assert runtime.optimizer.observation.fe > 12


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_ensemble_refuses_variant_count_change_after_allocation_learned(
    mode: str, checked_runtime
) -> None:
    def make_variants(count: int) -> list[Variant]:
        return [
            Variant(RandomBase(), 1, Binomial(rate=0.9), F=0.5) for _ in range(count)
        ]

    optimizer = Optimizer(
        sl.benchmarks.sphere(n_var=4),
        strategy=Direct(
            algorithm=EnsembleDE(make_variants(2), SaDEAllocation(learning_period=2))
        ),
        initializer=sl.initializer.LHS(12, 12),
        termination=sl.max_fe(120),
    )
    with checked_runtime(optimizer, seed=0, on_rejection=mode) as runtime:
        for _ in range(4):
            runtime.step()
        algorithm = runtime.optimizer.strategy.algorithm
        assert algorithm.allocation._learned_variant_count() == 2
        original = list(algorithm.variants)
        runtime.request(
            ReplaceComponent("strategy.algorithm.variants", make_variants(3))
        )
        _reject_runtime_step(runtime, mode)
        current = runtime.optimizer.strategy.algorithm.variants
        assert len(current) == 2
        assert all(left is right for left, right in zip(current, original, strict=True))
        learned = runtime.optimizer.strategy.algorithm.allocation
        assert learned._learned_variant_count() == 2
        runtime.step()
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 12


def test_ensemble_also_refuses_partial_allowed_completion() -> None:
    problem = _sphere()
    ensemble = EnsembleDE(
        [Variant(RandomBase(), 1, Binomial(), F=0.5)], CoDEAllocation()
    )
    strategy = Direct(algorithm=ensemble)
    strategy.completion = "partial_allowed"
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=sl.initializer.LHS(4, 4),
        termination=max_gen(1),
    )
    with pytest.raises(ConfigurationError, match=r"complete-batch|partial"):
        optimizer.create_runtime(seed=0)


def test_ensemble_accepts_variant_replacement_with_same_count_after_learning(
    checked_runtime,
) -> None:
    def make_variants(count: int, *, f: float = 0.5) -> list[Variant]:
        return [Variant(RandomBase(), 1, Binomial(rate=0.9), F=f) for _ in range(count)]

    optimizer = Optimizer(
        sl.benchmarks.sphere(n_var=4),
        strategy=Direct(
            algorithm=EnsembleDE(make_variants(2), SaDEAllocation(learning_period=2))
        ),
        initializer=sl.initializer.LHS(12, 12),
        termination=sl.max_fe(120),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        for _ in range(4):
            runtime.step()
        allocation = runtime.optimizer.strategy.algorithm.allocation
        assert allocation._learned_variant_count() == 2
        original = list(runtime.optimizer.strategy.algorithm.variants)
        runtime.request(
            ReplaceComponent("strategy.algorithm.variants", make_variants(2, f=0.7))
        )
        runtime.step()
        current = runtime.optimizer.strategy.algorithm.variants
        assert len(current) == 2
        assert all(
            left is not right for left, right in zip(current, original, strict=True)
        )
        assert pytest.approx(0.7) == current[0].F
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 12


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_ensemble_refuses_variant_count_reduction_after_allocation_learned(
    mode: str, checked_runtime
) -> None:
    def make_variants(count: int) -> list[Variant]:
        return [
            Variant(RandomBase(), 1, Binomial(rate=0.9), F=0.5) for _ in range(count)
        ]

    optimizer = Optimizer(
        sl.benchmarks.sphere(n_var=4),
        strategy=Direct(
            algorithm=EnsembleDE(make_variants(2), SaDEAllocation(learning_period=2))
        ),
        initializer=sl.initializer.LHS(12, 12),
        termination=sl.max_fe(120),
    )
    with checked_runtime(optimizer, seed=0, on_rejection=mode) as runtime:
        for _ in range(4):
            runtime.step()
        algorithm = runtime.optimizer.strategy.algorithm
        assert algorithm.allocation._learned_variant_count() == 2
        original = list(algorithm.variants)
        runtime.request(
            ReplaceComponent("strategy.algorithm.variants", make_variants(1))
        )
        _reject_runtime_step(runtime, mode)
        current = runtime.optimizer.strategy.algorithm.variants
        assert len(current) == 2
        assert all(left is right for left, right in zip(current, original, strict=True))
        allocation = runtime.optimizer.strategy.algorithm.allocation
        assert allocation._learned_variant_count() == 2
        runtime.step()
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 12


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_ensemble_refuses_top_level_f_change(mode: str, checked_runtime) -> None:
    problem = sphere_problem_bounded_by_five()
    ensemble = EnsembleDE(
        [Variant(RandomBase(), 1, Binomial(), F=0.5)], CoDEAllocation()
    )
    with pytest.raises(ConfigurationError, match="Variant"):
        ensemble.set_params(F=0.7)
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=ensemble),
        initializer=sl.initializer.LHS(5, 5),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=43, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        runtime.request(SetParameter("strategy.algorithm", "F", 0.7))
        _reject_runtime_step(runtime, mode)
        assert pytest.approx(0.5) == runtime.optimizer.strategy.algorithm.variants[0].F
        runtime.step()


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_variant_refuses_invalid_f_update(mode: str, checked_runtime) -> None:
    problem = sphere_problem_bounded_by_five()
    variant = Variant(RandomBase(), 1, Binomial(), F=0.5)
    for bad in (-0.1, float("nan")):
        with pytest.raises(ValidationError):
            variant.set_params(F=bad)
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=EnsembleDE([variant], CoDEAllocation())),
        initializer=sl.initializer.LHS(5, 5),
        termination=max_gen(4),
    )
    with checked_runtime(optimizer, seed=44, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        runtime.request(SetParameter("strategy.algorithm.variants[0]", "F", -0.1))
        _reject_runtime_step(runtime, mode)
        assert pytest.approx(0.5) == runtime.optimizer.strategy.algorithm.variants[0].F
        runtime.step()


def test_ensemble_validates_variant_minimum_and_current_to_rand_counts() -> None:
    with pytest.raises(ConfigurationError):
        Variant(CurrentToRandomBase(), 2, NoCrossover())
    with pytest.raises(ConfigurationError, match="at least 6"):
        EnsembleDE(
            [Variant(RandomBase(), 2, Binomial(), F=0.5)],
            CoDEAllocation(),
            population_size=5,
        )
    accepted = EnsembleDE(
        [Variant(RandomBase(), 2, Binomial(), F=0.5)],
        CoDEAllocation(),
        population_size=6,
    )
    assert accepted.population_size == 6


@pytest.mark.parametrize("mode", ["continue", "stop"])
def test_ensemble_shrink_below_variant_minimum_is_refused(
    mode: str, checked_runtime
) -> None:
    problem = sphere_problem_bounded_by_five()
    ensemble = EnsembleDE(
        [Variant(RandomBase(), 2, Binomial(), F=0.5)],
        CoDEAllocation(),
        population_size=6,
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(algorithm=ensemble),
        initializer=sl.initializer.LHS(8, 8),
        termination=max_gen(6),
    )
    with checked_runtime(optimizer, seed=42, on_rejection=mode) as runtime:
        runtime.step()
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 6
        runtime.request(SetParameter("strategy.algorithm", "population_size", 5))
        _reject_runtime_step(runtime, mode)
        assert runtime.optimizer.strategy.algorithm.population_size == 6
        runtime.step()
        assert len(runtime.optimizer.observation.population) == 6


def test_sade_allocation_randomizes_mapping_and_preserves_counts() -> None:
    allocation = SaDEAllocation(learning_period=2)
    rng = _RecordingChoiceRNG(pointer=0.1, keys=[0.8, 0.1, 0.5])
    parents, variants = allocation.pairs(3, 2, rng=rng)
    np.testing.assert_array_equal(parents, [0, 1, 2])
    np.testing.assert_array_equal(variants, [0, 1, 0])
    assert np.bincount(variants, minlength=2).tolist() == [2, 1]
    other = _RecordingChoiceRNG(pointer=0.1, keys=[0.1, 0.5, 0.9])
    _, reordered = allocation.pairs(3, 2, rng=other)
    np.testing.assert_array_equal(reordered, [0, 0, 1])
    assert np.bincount(reordered, minlength=2).tolist() == [2, 1]

    equal = SaDEAllocation(learning_period=2)
    placements: set[tuple[int, ...]] = set()
    for seed in range(8):
        parents, variants = equal.pairs(8, 4, rng=np.random.default_rng(seed))
        np.testing.assert_array_equal(parents, np.arange(8))
        assert np.all(np.bincount(variants, minlength=4) == 2)
        placements.add(tuple(int(value) for value in variants))
    assert len(placements) > 1
    assert any(tuple(sorted(set(placement[1:4]))) != (1,) for placement in placements)


def test_ensemble_partial_batches_rotate_targets_and_preserve_truth() -> None:
    problem = Problem(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-10.0, -10.0],
        ub=[10.0, 10.0],
    )
    variants = [
        Variant(RandomBase(), 1, Binomial(rate=1.0), F=0.5),
        Variant(RandomBase(), 1, Binomial(rate=1.0), F=0.5),
    ]
    ensemble = EnsembleDE(variants, CoDEAllocation())
    population = _population(
        problem,
        [[float(index), 0.0] for index in range(6)],
        [[float(index)] for index in range(6)],
        template=ensemble,
    )
    seen: set[int] = set()
    with standalone(ensemble, problem=problem, rng=np.random.default_rng(0)):
        for _ in range(3):
            candidates = ensemble.ask(
                population,
                Archive(_attrs(problem, ensemble)),
                n_offspring=2,
                comparator=SingleObjective(),
            )
            targets = candidates.get_array("target_idx")
            assert len(targets) == 4
            per_call = {int(value) for value in targets}
            assert len(per_call) == 2
            for target in per_call:
                rows = np.flatnonzero(targets == target)
                assert len(rows) == 2
                np.testing.assert_array_equal(
                    variants[candidates.get_array("variant_idx")[rows[0]]].F,
                    0.5,
                )
            seen.update(per_call)
    assert seen == set(range(6))


class _ConstantBase(Base):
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
        return np.zeros((len(target_indices), x.shape[1]), dtype=float)


def test_ensemble_partial_feedback_preserves_equal_trial_variant_identity() -> None:
    problem = _sphere()
    controls = [_RecordingControl(), _RecordingControl()]
    variants = [
        Variant(_ConstantBase(), 1, NoCrossover(), control=controls[0]),
        Variant(_ConstantBase(), 1, NoCrossover(), control=controls[1]),
    ]
    ensemble = EnsembleDE(variants, CoDEAllocation())
    population = _population(
        problem,
        [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]],
        [[1.0], [2.0], [3.0], [4.0]],
        template=ensemble,
    )
    with standalone(ensemble, problem=problem, rng=np.random.default_rng(0)):
        candidates = ensemble.ask(
            population,
            Archive(_attrs(problem, ensemble)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        np.testing.assert_allclose(candidates.get_array("x"), 0.0)
        np.testing.assert_array_equal(
            candidates.get_array("target_idx"), [0, 1, 2, 3, 0, 1, 2, 3]
        )
        np.testing.assert_array_equal(
            candidates.get_array("variant_idx"), [0, 0, 0, 0, 1, 1, 1, 1]
        )
        subset = candidates.extract([1, 4, 3])
        subset.update_array("f", np.zeros((3, 1)))
        updated = ensemble.tell(population, subset, None, comparator=SingleObjective())
    f_values = updated.get_array("f")[:, 0]
    assert f_values[0] == 0.0
    assert f_values[1] == 0.0
    assert f_values[3] == 0.0
    np.testing.assert_array_equal(controls[0].learned[-1][0], [1, 3])
    np.testing.assert_array_equal(controls[0].learned[-1][1], [True, True])
    np.testing.assert_array_equal(controls[1].learned[-1][0], [0])
    np.testing.assert_array_equal(controls[1].learned[-1][1], [True])

    fresh = EnsembleDE(
        [Variant(_ConstantBase(), 1, NoCrossover(), F=0.5)],
        CoDEAllocation(),
    )
    plain = _population(
        problem,
        [[0.0, 0.0], [0.0, 0.0]],
        [[0.0], [0.0]],
        template=fresh,
    )
    with standalone(fresh, problem=problem, rng=np.random.default_rng(1)):
        fresh.ask(
            population,
            Archive(_attrs(problem, fresh)),
            n_offspring=None,
            comparator=SingleObjective(),
        )
        with pytest.raises(ValidationError, match=r"unique|same coordinates"):
            fresh.tell(population, plain, None, comparator=SingleObjective())


def test_controls_and_allocations_require_boolean_accepted_masks() -> None:
    problem = _sphere()
    template = DE(RandomBase(), 1, Binomial())
    parent_pop = _population(problem, [[0.0, 0.0]], [[1.0]], template=template)
    offspring = _population(
        problem,
        [[0.0, 0.0]],
        [[0.0]],
        template=template,
        target_idx=[0],
        f_scale=[0.5],
        cr=[0.5],
    )
    for control in (
        JDEControl(),
        JADEControl(),
        SHADEControl(memory_size=2),
        CoDEControl(),
        SaDEControl(learning_period=2),
    ):
        with standalone(control, problem=problem, rng=np.random.default_rng(0)):
            for bad in (
                np.array([1.0]),
                np.array([1]),
                np.array(["true"]),
                np.array([float("nan")]),
            ):
                with pytest.raises(ValidationError, match="accepted"):
                    control.learn(
                        parent_pop,
                        offspring,
                        parent_indices=np.array([0]),
                        F=np.array([0.5]),
                        CR=np.array([0.5]),
                        accepted=bad,
                        comparator=SingleObjective(),
                    )
    for allocation in (CoDEAllocation(), SaDEAllocation(learning_period=2)):
        with standalone(allocation, problem=problem, rng=np.random.default_rng(0)):
            for bad in (np.array([1.0]), np.array(["true"])):
                with pytest.raises(ValidationError, match="accepted"):
                    allocation.learn(
                        parent_pop,
                        offspring,
                        parent_indices=np.array([0]),
                        variant_indices=np.array([0]),
                        F=np.array([0.5]),
                        CR=np.array([0.5]),
                        accepted=bad,
                        comparator=SingleObjective(),
                    )


def test_ensemble_survivor_indices_are_checked_before_extraction() -> None:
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
    modes = ("scalar", "float", "negative", "out_of_bounds", "bool", "duplicate")
    for mode in modes:
        ensemble = EnsembleDE(
            [Variant(RandomBase(), 1, Binomial(rate=1.0), F=0.5)],
            CoDEAllocation(),
            replacement=DominanceReplacement(),
            survivor_selection=BadSelection(mode),
            population_size=4,
        )
        population = _population(
            problem,
            [[float(index), 0.0] for index in range(5)],
            [[float(index + 1)] for index in range(5)],
            template=ensemble,
        )
        with standalone(ensemble, problem=problem, rng=np.random.default_rng(0)):
            candidates = ensemble.ask(
                population,
                Archive(_attrs(problem, ensemble)),
                n_offspring=None,
                comparator=SingleObjective(),
            )
            targets = candidates.get_array("target_idx")
            candidates.update_array("f", population.get_array("f")[targets])
            with pytest.raises(ValidationError, match="survivor"):
                ensemble.tell(
                    population, candidates, None, comparator=SingleObjective()
                )


def test_ensemble_ranking_permutations_are_checked_before_indexing() -> None:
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
    ensemble = EnsembleDE(
        [Variant(RandomBase(), 1, Binomial(), F=0.5)],
        CoDEAllocation(),
    )
    population = _population(
        problem,
        [[float(index), 0.0] for index in range(4)],
        [[float(index)] for index in range(4)],
        template=ensemble,
    )
    modes = ("scalar", "float", "negative", "out_of_bounds", "bool", "duplicate")
    for mode in modes:
        with (
            standalone(ensemble, problem=problem, rng=np.random.default_rng(0)),
            pytest.raises(ValidationError, match="rank_population"),
        ):
            ensemble.ask(
                population,
                Archive(_attrs(problem, ensemble)),
                n_offspring=None,
                comparator=BrokenRanking(mode),
            )


def test_jde_first_sample_without_population_parameter_columns() -> None:
    problem = _sphere()
    population = Population(
        [
            PopulationAttribute("x", np.float64, (problem.dim,)),
            PopulationAttribute("f", np.float64, (problem.n_obj,)),
            PopulationAttribute("g", np.float64, (problem.n_constraints,)),
            PopulationAttribute("cv", np.float64, ()),
            PopulationAttribute("id", np.int64, (), -1),
        ],
        init_capacity=2,
    )
    population._extend_internal(
        {
            "x": np.array([[0.0, 0.0], [1.0, 1.0]]),
            "f": np.array([[0.0], [1.0]]),
            "g": np.zeros((2, problem.n_constraints)),
            "cv": np.zeros(2),
            "id": np.array([0, 1], dtype=np.int64),
        },
        preserve_ids=True,
    )
    control = JDEControl(tau_f=0.0, tau_cr=0.0)
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        f_values, cr_values = control.sample(
            population, np.array([0, 1]), rng=np.random.default_rng(0)
        )
    np.testing.assert_array_equal(f_values, [0.5, 0.5])
    np.testing.assert_array_equal(cr_values, [0.9, 0.9])
    assert "F" not in population.schema and "CR" not in population.schema


def test_shade_zero_fallback_and_empty_learning_leave_memory_unchanged() -> None:
    problem = _sphere()
    template = DE(RandomBase(), 1, Binomial(), control=SHADEControl(memory_size=2))
    population = _population(
        problem,
        [[1.0, 0.0], [2.0, 0.0]],
        [[1.0], [4.0]],
        template=template,
    )
    offspring = _population(
        problem,
        [[0.0, 0.0]],
        [[0.0]],
        template=template,
        ids=[10],
        target_idx=[0],
        f_scale=[0.0],
        cr=[0.0],
    )
    control = SHADEControl(memory_size=2)
    with standalone(control, problem=problem, rng=np.random.default_rng(0)):
        control.learn(
            population,
            offspring,
            parent_indices=np.array([0]),
            F=np.array([0.0]),
            CR=np.array([0.0]),
            accepted=np.array([True]),
            comparator=SingleObjective(),
        )
        before_f = control.memory_f.copy()
        before_cr = control.memory_cr.copy()
        control.learn(
            population,
            offspring.extract(np.empty(0, dtype=np.int64)),
            parent_indices=np.empty(0, dtype=np.int64),
            F=np.empty(0),
            CR=np.empty(0),
            accepted=np.empty(0, dtype=bool),
            comparator=SingleObjective(),
        )
    assert control.memory_index == 1
    assert control.memory_f[0] == 0.0
    np.testing.assert_array_equal(control.memory_f[1:], before_f[1:])
    np.testing.assert_array_equal(control.memory_cr[1:], before_cr[1:])


def test_ensemble_empty_offspring_returns_before_allocation_learning() -> None:
    class RejectEmptyLearning(SaDEAllocation):
        def learn(
            self,
            population,
            offspring,
            *,
            parent_indices,
            variant_indices,
            F,  # noqa: N803
            CR,  # noqa: N803
            accepted,
            comparator,
        ) -> None:
            del (
                population,
                offspring,
                parent_indices,
                variant_indices,
                F,
                CR,
                accepted,
                comparator,
            )
            raise AssertionError(
                "empty offspring must return before allocation learning"
            )

    problem = _sphere()
    ensemble = EnsembleDE(
        [Variant(RandomBase(), 1, Binomial(), F=0.5)], RejectEmptyLearning()
    )
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        [[0.0], [1.0], [1.0]],
        template=ensemble,
    )
    empty = population.extract(np.empty(0, dtype=np.int64))
    comparator = SingleObjective()
    with (
        standalone(ensemble, problem=problem, rng=np.random.default_rng(0)),
        standalone(comparator, problem=problem),
    ):
        updated = ensemble.tell(population, empty, None, comparator=comparator)
    np.testing.assert_array_equal(updated.get_array("x"), population.get_array("x"))


def test_sade_empty_learning_preserves_initial_and_zero_trial_probabilities() -> None:
    problem = _sphere()
    allocation = SaDEAllocation(learning_period=1)
    population = _population(
        problem,
        [[0.0, 0.0], [1.0, 0.0]],
        [[0.0], [1.0]],
    )
    empty = population.extract(np.empty(0, dtype=np.int64))
    comparator = SingleObjective()
    with standalone(allocation, problem=problem, rng=np.random.default_rng(0)):
        allocation.learn(
            population,
            empty,
            parent_indices=np.empty(0, dtype=np.int64),
            variant_indices=np.empty(0, dtype=np.int64),
            F=np.empty(0),
            CR=np.empty(0),
            accepted=np.empty(0, dtype=bool),
            comparator=comparator,
        )
        assert allocation._probabilities is None
        assert allocation._history == []
        allocation.pairs(2, 2, rng=np.random.default_rng(1))
        # First move probabilities away from the initial [0.5, 0.5] state.
        allocation.learn(
            population,
            population,
            parent_indices=np.array([0, 1], dtype=np.int64),
            variant_indices=np.array([0, 1], dtype=np.int64),
            F=np.array([0.5, 0.5]),
            CR=np.array([0.5, 0.5]),
            accepted=np.array([True, False]),
            comparator=comparator,
        )
        learned_probs = allocation._probabilities.copy()
        assert not np.allclose(learned_probs, [0.5, 0.5])
        # A zero-trial window resets probabilities back to uniform [0.5, 0.5]
        # while recording the empty history entry.
        allocation.learn(
            population,
            empty,
            parent_indices=np.empty(0, dtype=np.int64),
            variant_indices=np.empty(0, dtype=np.int64),
            F=np.empty(0),
            CR=np.empty(0),
            accepted=np.empty(0, dtype=bool),
            comparator=comparator,
        )
    np.testing.assert_allclose(allocation._probabilities, [0.5, 0.5])
    assert len(allocation._history) == 1
