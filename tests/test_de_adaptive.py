"""Adaptive DE controls, ensemble DE, and paper-semantics checks."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from _support.problems import sphere_problem_bounded_by_five

import saealib as sl
from saealib import Optimizer, Problem, max_fe, max_gen, standalone
from saealib.algorithm import DE, EnsembleDE
from saealib.algorithm.de import (
    Base,
    CoDEAllocation,
    Control,
    CurrentToPBestBase,
    JADEControl,
    JDEControl,
    MidpointToParentMutantRepair,
    RandomBase,
    SaDEAllocation,
    SHADEControl,
    Variant,
)
from saealib.comparator import SingleObjective
from saealib.controller import ParameterSchedule
from saealib.crossover import Binomial, Exponential
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population import Archive, Population, PopulationAttribute
from saealib.registry import build, get, to_spec
from saealib.strategy import Direct


def _sphere(*, direction: float = -1.0) -> Problem:
    return Problem(
        lambda x: np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([direction]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )


def _attrs(
    problem: Problem, template: DE | EnsembleDE | None = None
) -> list[PopulationAttribute]:
    attrs = [
        PopulationAttribute("x", np.float64, (problem.dim,)),
        PopulationAttribute("f", np.float64, (problem.n_obj,)),
        PopulationAttribute("g", np.float64, (problem.n_constraints,)),
        PopulationAttribute("cv", np.float64, ()),
        PopulationAttribute("id", np.int64, (), -1),
    ]
    algorithm = DE(RandomBase(), 1, Binomial()) if template is None else template
    return attrs + algorithm.get_required_attrs(problem)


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
    def __init__(self, choices: list[list[int]] | None = None) -> None:
        self.probabilities: list[np.ndarray] = []
        self._choices = [list(batch) for batch in (choices or [])]

    def choice(self, a: int, size: int | None = None, p: Any = None) -> np.ndarray:
        assert size is not None
        assert p is not None
        probabilities = np.asarray(p, dtype=float)
        self.probabilities.append(probabilities.copy())
        if self._choices:
            batch = self._choices.pop(0)
            return np.asarray(batch, dtype=np.intp)
        return np.zeros(size, dtype=np.intp)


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
    assert control.memory_f[1] == pytest.approx(0.6)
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
    assert control.memory_f[0] == pytest.approx(0.625)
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
        population_size=4,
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
    assert rebuilt.population_size == 4


def test_sade_allocation_learns_probabilities_after_learning_period() -> None:
    allocation = SaDEAllocation(learning_period=2)
    rng = _RecordingChoiceRNG()
    parents, variants = allocation.pairs(2, 3, rng=rng)
    np.testing.assert_array_equal(parents, [0, 1])
    np.testing.assert_array_equal(variants, [0, 0])
    np.testing.assert_allclose(rng.probabilities[-1], [1 / 3, 1 / 3, 1 / 3])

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
    np.testing.assert_allclose(rng.probabilities[-1], [1 / 3, 1 / 3, 1 / 3])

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
    allocation.pairs(1, 3, rng=rng)
    rates = np.array([1.0, 0.5, 0.0])
    adjusted = rates + 0.01
    expected = adjusted / adjusted.sum()
    np.testing.assert_allclose(rng.probabilities[-1], expected)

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
    allocation.pairs(1, 3, rng=rng)
    rates = np.array([2.0 / 3.0, 0.5, 2.0 / 3.0])
    adjusted = rates + 0.01
    np.testing.assert_allclose(rng.probabilities[-1], adjusted / adjusted.sum())
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValidationError):
            SaDEAllocation(learning_period=bad)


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
