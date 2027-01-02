import builtins
import importlib.util
import json
import sys

import numpy as np
import pytest
from _support.builders import sphere_optimizer

from saealib import Optimizer, Problem
from saealib.exceptions import ValidationError
from saealib.experiment import (
    AlgorithmEntry,
    ExperimentConfig,
    ExperimentRunner,
    read_hdf5_trial,
    run_trial,
)
from saealib.experiment._hdf5 import write_trial
from saealib.space import PermutationSpace
from saealib.termination import Termination, max_fe

_H5PY_MISSING_REASON = (
    "h5py has no Python 3.15 wheel yet"
    if sys.version_info >= (3, 15)
    else "h5py is not installed"
)
requires_h5py = pytest.mark.skipif(
    importlib.util.find_spec("h5py") is None, reason=_H5PY_MISSING_REASON
)


def test_experiment_exports_only_stable_public_api():
    import saealib.experiment as experiment

    assert set(experiment.__all__) == {
        "AlgorithmEntry",
        "ExperimentConfig",
        "ExperimentRunner",
        "build_termination",
        "execute_trial",
        "latest_checkpoint",
        "ProgressReporter",
        "read_hdf5_trial",
        "RichProgress",
        "RunResult",
        "SilentProgress",
        "TqdmProgress",
        "TrialSpec",
        "resume_trial",
        "run_trial",
        "write_aggregate",
        "write_summary",
    }
    assert not hasattr(experiment, "read_trial")


@requires_h5py
def test_hdf5_trial_writes_hdf5_and_meta_only(tmp_path):
    out = tmp_path / "run"

    run_trial(sphere_optimizer(), seed=3, output_dir=out, result_format="hdf5")

    assert (out / "trial.h5").exists()
    assert (out / "meta.json").exists()
    assert not (out / "archive.csv").exists()
    assert not (out / "history.csv").exists()


@requires_h5py
def test_hdf5_trial_records_the_seed_passed_to_run_trial(tmp_path):
    out = tmp_path / "run"

    result = run_trial(sphere_optimizer(), seed=5, output_dir=out, result_format="hdf5")

    assert result.seed == 5
    assert read_hdf5_trial(out / "trial.h5")["meta"]["seed"] == 5


@requires_h5py
def test_config_record_reach_hdf5_history_and_meta(tmp_path):
    problem_path = tmp_path / "sphere.py"
    problem_path.write_text(
        "import numpy as np\n"
        "from saealib import Problem\n"
        "problem = Problem(func=lambda x: float(np.sum(x**2)), dim=2, "
        "n_obj=1, direction=np.array([-1.0]), lb=[-1.0, -1.0], "
        "ub=[1.0, 1.0])\n",
        encoding="utf-8",
    )
    config = ExperimentConfig(
        problems=(problem_path,),
        algorithms=(AlgorithmEntry("default"),),
        seeds=(0,),
        output_dir=tmp_path / "results",
        termination={"max_fe": 20},
        record=("summary", "front"),
        result_format="hdf5",
    )

    ExperimentRunner(config).run()

    trial_dir = config.output_dir / config.trials()[0].relative_dir
    meta = json.loads((trial_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["record"] == ["front", "summary"]
    loaded = read_hdf5_trial(trial_dir / "trial.h5")
    assert set(loaded["history"]) == {"summary", "front"}
    assert list(loaded["meta"]["record"]) == ["front", "summary"]


@requires_h5py
def test_hdf5_preserves_variable_length_history_blocks(tmp_path):
    out = tmp_path / "run"
    optimizer = sphere_optimizer()
    with optimizer.create_runtime(
        seed=3, record=("summary", "front", "population")
    ) as runtime:
        runtime.run()
        result = runtime.result()
    write_trial(out / "trial.h5", result, seed=3, wall_time=0.0, labels={})
    loaded = read_hdf5_trial(out / "trial.h5")
    for table, column in (("front", "f"), ("population", "x")):
        expected_blocks = result.history.blocks(table, column)
        actual_blocks = loaded["history"][table][column]
        assert len(actual_blocks) == len(expected_blocks)
        for expected, actual in zip(
            expected_blocks,
            actual_blocks,
        ):
            np.testing.assert_array_equal(expected, actual)


@requires_h5py
def test_hdf5_omits_x_for_non_dense_space(tmp_path):
    space = PermutationSpace(8)
    from saealib.algorithm import GenomeGA
    from saealib.crossover import Order
    from saealib.initializer import Genome
    from saealib.mutation import Swap
    from saealib.parent_selection import Sequential
    from saealib.strategy import Direct
    from saealib.survivor_selection import Truncation
    from saealib.termination import max_gen

    problem = Problem(
        func=lambda x: np.asarray([float(sum(i * v for i, v in enumerate(x)))]),
        dim=space.dim,
        n_obj=1,
        direction=np.array([-1.0]),
        space=space,
    )
    optimizer = Optimizer(
        problem,
        strategy=Direct(
            algorithm=GenomeGA(
                Order(),
                Swap(),
                Sequential(),
                Truncation(),
            )
        ),
        initializer=Genome(24, 24),
        termination=Termination(max_gen(3)),
    )
    run_trial(optimizer, seed=1, output_dir=tmp_path / "run", result_format="hdf5")
    assert "x" not in read_hdf5_trial(tmp_path / "run" / "trial.h5")["archive"]


def test_hdf5_missing_dependency_message(monkeypatch, tmp_path):
    original_import = builtins.__import__

    def fail_h5py(name, *args, **kwargs):
        if name == "h5py":
            raise ModuleNotFoundError("h5py")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_h5py)
    with pytest.raises(ImportError, match=r"pip install saealib\[hdf5\]") as raised:
        read_hdf5_trial(tmp_path / "missing.h5")
    if sys.version_info >= (3, 15):
        assert "no h5py wheel is available for Python 3.15 yet" in str(raised.value)


def test_invalid_result_format_is_rejected(tmp_path):
    with pytest.raises(ValidationError, match="result_format"):
        ExperimentConfig(
            problems=(tmp_path / "a.py",),
            algorithms=(AlgorithmEntry("ga"),),
            seeds=(0,),
            output_dir=tmp_path / "out",
            result_format="json",
        )


@requires_h5py
def test_hdf5_metadata_round_trips_as_json_types(tmp_path):
    import json

    out = tmp_path / "run"
    run_trial(
        sphere_optimizer(),
        seed=3,
        output_dir=out,
        labels={"problem": "sphere", "algorithm": "ga"},
        result_format="hdf5",
    )

    attributes = read_hdf5_trial(out / "trial.h5")["meta"]
    sidecar = json.loads((out / "meta.json").read_text(encoding="utf-8"))

    assert attributes["labels"] == {"problem": "sphere", "algorithm": "ga"}
    assert list(attributes["direction"]) == [-1.0]
    assert list(attributes["record"]) == ["summary"]
    for name in set(sidecar) - {"finished_at"}:
        value = attributes[name]
        assert (list(value) if isinstance(value, (list, tuple)) else value) == sidecar[
            name
        ], name


@requires_h5py
def test_read_hdf5_trial_converts_saved_history_channels_metadata(tmp_path):
    import h5py

    path = tmp_path / "old_trial.h5"
    with h5py.File(path, "w") as handle:
        handle.create_group("archive")
        handle.create_group("history")
        handle.attrs["history_channels"] = json.dumps(["front", "summary"])
        handle.attrs["_json_attrs"] = json.dumps(["history_channels"])

    loaded = read_hdf5_trial(path)

    assert loaded["meta"]["record"] == ["front", "summary"]
    assert "history_channels" not in loaded["meta"]


@requires_h5py
def test_read_hdf5_trial_refuses_both_history_channels_and_record(tmp_path):
    import h5py

    path = tmp_path / "both.h5"
    with h5py.File(path, "w") as handle:
        handle.create_group("archive")
        handle.create_group("history")
        handle.attrs["history_channels"] = json.dumps(["front"])
        handle.attrs["record"] = json.dumps(["summary"])
        handle.attrs["_json_attrs"] = json.dumps(["history_channels", "record"])

    with pytest.raises(ValidationError) as raised:
        read_hdf5_trial(path)

    message = str(raised.value)
    assert "history_channels" in message
    assert "record" in message


def test_run_trial_rejects_an_unknown_result_format_before_running(tmp_path):
    calls = []

    def counted(x):
        calls.append(1)
        return float(np.sum(x**2))

    problem = Problem(
        func=counted,
        dim=3,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0] * 3,
        ub=[2.0] * 3,
    )
    optimizer = Optimizer(problem, termination=Termination(max_fe(20)))

    with pytest.raises(ValidationError, match="result_format"):
        run_trial(optimizer, seed=0, output_dir=tmp_path, result_format="parquet")

    assert calls == []
