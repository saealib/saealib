import csv
import json

import numpy as np
import pytest
from _support.builders import sphere_optimizer
from _support.component_fixtures import FixedRows

from saealib import Initializer, Optimizer, Problem
from saealib.algorithm import GenomeGA
from saealib.crossover import OrderCrossover
from saealib.exceptions import ValidationError
from saealib.experiment import RunResult, run_trial
from saealib.initializer import GenomeInitializer
from saealib.mutation import SwapMutation
from saealib.parent_selection import SequentialSelection
from saealib.space import PermutationSpace
from saealib.strategy import DirectStrategy
from saealib.survivor_selection import TruncationSelection
from saealib.termination import Termination, max_gen


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def test_run_trial_writes_archive_history_and_meta(tmp_path):
    out = tmp_path / "run_seed3"

    result = run_trial(sphere_optimizer(), seed=3, output_dir=out)

    assert isinstance(result, RunResult)
    assert result.output_dir == out
    assert result.seed == 3
    assert result.wall_time > 0.0

    archive = _read_csv(out / "archive.csv")
    assert archive[0] == ["id", "x0", "x1", "x2", "f0", "cv", "in_bounds"]

    header, *rows = _read_csv(out / "history.csv")
    assert "best_f" in header and "fe" in header
    assert len(rows) == result.gen + 1

    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 3
    assert meta["fe"] == result.fe
    assert meta["gen"] == result.gen
    assert meta["history_channels"] == ["summary"]
    assert len(archive) - 1 == meta["archive_size"]


def test_run_trial_carries_labels_onto_the_result_and_meta(tmp_path):
    out = tmp_path / "run"

    result = run_trial(
        sphere_optimizer(),
        seed=1,
        output_dir=out,
        labels={"problem": "sphere", "algorithm": "ga"},
    )

    assert result.labels == {"problem": "sphere", "algorithm": "ga"}
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["labels"] == {"problem": "sphere", "algorithm": "ga"}


def test_run_trial_defaults_to_empty_labels():
    assert run_trial(sphere_optimizer(), seed=1).labels == {}


def test_run_trial_without_output_dir_writes_nothing(tmp_path):
    result = run_trial(sphere_optimizer(), seed=1)

    assert result.output_dir is None
    assert list(tmp_path.iterdir()) == []


def test_run_trial_omits_history_file_when_the_channel_is_off(tmp_path):
    out = tmp_path / "run"

    run_trial(sphere_optimizer(), seed=1, output_dir=out, history_channels=())

    assert (out / "archive.csv").exists()
    assert (out / "meta.json").exists()
    assert not (out / "history.csv").exists()
    assert (
        json.loads((out / "meta.json").read_text(encoding="utf-8"))["history_channels"]
        == []
    )


def test_run_trial_records_the_requested_history_channels(tmp_path):
    out = tmp_path / "run"

    run_trial(
        sphere_optimizer(),
        seed=1,
        output_dir=out,
        history_channels=("summary", "front"),
    )

    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["history_channels"] == ["front", "summary"]


def test_run_trial_counts_a_repeated_point_once_in_pareto_size(tmp_path):
    problem = Problem(
        func=lambda x: np.asarray([float(np.sum(np.asarray(x, dtype=float) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=FixedRows([[1.0, 0.0], [1.0, 0.0]]),
        termination=max_gen(0),
    )
    out = tmp_path / "repeated"
    run_trial(
        optimizer,
        seed=3,
        output_dir=out,
        history_channels=("summary", "front"),
    )
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["archive_size"] == 1
    assert meta["pareto_size"] == 1
    header, *rows = _read_csv(out / "archive.csv")
    assert header[:2] == ["id", "x0"]
    assert len(rows) == 1


def test_run_trial_seed_argument_drives_reproducibility(tmp_path):
    first = run_trial(sphere_optimizer(), seed=7)
    same = run_trial(sphere_optimizer(), seed=7)
    other = run_trial(sphere_optimizer(), seed=8)

    assert first.best_f is not None
    assert same.best_f is not None
    assert other.best_f is not None
    np.testing.assert_allclose(first.best_f, same.best_f)
    assert not np.allclose(first.best_f, other.best_f)


def test_run_trial_same_seed_writes_identical_files_apart_from_wall_time(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"

    run_trial(sphere_optimizer(), seed=3, output_dir=first)
    run_trial(sphere_optimizer(), seed=3, output_dir=second)

    assert (first / "archive.csv").read_text(encoding="utf-8") == (
        second / "archive.csv"
    ).read_text(encoding="utf-8")
    assert (first / "history.csv").read_text(encoding="utf-8") == (
        second / "history.csv"
    ).read_text(encoding="utf-8")
    first_meta = json.loads((first / "meta.json").read_text(encoding="utf-8"))
    second_meta = json.loads((second / "meta.json").read_text(encoding="utf-8"))
    for meta in (first_meta, second_meta):
        meta.pop("wall_time")
        meta.pop("finished_at")
    assert first_meta == second_meta


def test_run_trial_requires_a_seed():
    with pytest.raises(ValidationError, match="seed"):
        run_trial(sphere_optimizer())
    with pytest.raises(ValidationError, match="seed"):
        run_trial(sphere_optimizer(), seed=None)


def test_run_trial_leaves_the_given_optimizer_unchanged():
    optimizer = sphere_optimizer()
    termination = optimizer.termination

    result = run_trial(optimizer, seed=3)

    assert result.fe == 60
    assert optimizer.termination is termination
    assert optimizer.strategy is None


def test_run_trial_without_a_true_answer_reports_no_best_value(tmp_path):
    class OutsideStoredRows(Initializer):
        def initial_candidates(self, population, archive, *, limit):
            del archive, limit
            candidates = population.empty_like(capacity=1)
            candidates.extend({"x": np.array([[2.0]]), "f": np.array([[1.0]])})
            return candidates

    problem = Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0],
        ub=[1.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(),
        initializer=OutsideStoredRows(),
        termination=max_gen(1),
    )
    out = tmp_path / "no_answer"
    with pytest.warns(RuntimeWarning) as recorded:
        result = run_trial(optimizer, seed=1, output_dir=out)

    assert result.best_f is None
    assert result.best_x is None
    assert any("no true answer" in str(item.message) for item in recorded)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["archive_size"] == 1
    assert (out / "archive.csv").exists()


def test_run_trial_on_a_non_dense_space_writes_an_archive_without_x(tmp_path):
    space = PermutationSpace(8)
    problem = Problem(
        func=lambda x: np.asarray([float(sum(i * v for i, v in enumerate(x)))]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )
    optimizer = Optimizer(
        problem,
        strategy=DirectStrategy(
            algorithm=GenomeGA(
                OrderCrossover(),
                SwapMutation(),
                SequentialSelection(),
                TruncationSelection(),
            )
        ),
        initializer=GenomeInitializer(24, 24),
        termination=Termination(max_gen(3)),
    )
    out = tmp_path / "permutation"

    result = run_trial(optimizer, seed=1, output_dir=out)

    assert result.best_x is None
    header = _read_csv(out / "archive.csv")[0]
    assert not any(name.startswith("x") for name in header)
    assert "f0" in header
