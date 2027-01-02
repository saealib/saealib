import subprocess
import sys

import numpy as np
import pytest

from saealib import CheckpointCallback, Optimizer, Problem
from saealib.exceptions import ConfigurationError
from saealib.experiment import (
    AlgorithmEntry,
    ExperimentConfig,
    latest_checkpoint,
    resume_trial,
    run_trial,
)
from saealib.termination import Termination, max_fe

MESSAGE = "saving and resuming a run is not supported by the runtime in this version"


def _optimizer():
    problem = Problem(
        func=lambda x: float(np.sum(x**2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-2.0, -2.0],
        ub=[2.0, 2.0],
    )
    return Optimizer(problem, termination=Termination(max_fe(20)))


def _config(tmp_path):
    return ExperimentConfig(
        problems=(tmp_path / "sphere.py",),
        algorithms=(AlgorithmEntry("default"),),
        seeds=(0,),
        output_dir=tmp_path / "results",
        termination={"max_fe": 20},
    )


def test_checkpoint_callback_refuses_at_construction(tmp_path):
    target = tmp_path / "checkpoints"

    with pytest.raises(ConfigurationError) as error:
        CheckpointCallback(target, interval=1, format="npz")

    message = str(error.value)
    assert "CheckpointCallback" in message
    assert MESSAGE in message
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_run_trial_refuses_checkpoint_interval(tmp_path):
    out = tmp_path / "run"

    with pytest.raises(ConfigurationError) as error:
        run_trial(
            _optimizer(),
            seed=1,
            output_dir=out,
            checkpoint_interval=2,
        )

    message = str(error.value)
    assert "run_trial" in message
    assert "checkpoint_interval" in message
    assert MESSAGE in message
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_resume_trial_refuses(tmp_path):
    config = _config(tmp_path)

    with pytest.raises(ConfigurationError) as error:
        resume_trial(config, config.trials()[0])

    message = str(error.value)
    assert "resume_trial" in message
    assert MESSAGE in message
    assert not config.output_dir.exists()
    assert list(tmp_path.iterdir()) == []


def test_latest_checkpoint_refuses(tmp_path):
    target = tmp_path / "checkpoints"

    with pytest.raises(ConfigurationError) as error:
        latest_checkpoint(target)

    message = str(error.value)
    assert "latest_checkpoint" in message
    assert MESSAGE in message
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_resume_cli_exits_nonzero_with_message_on_stderr(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "saealib.experiment._cli",
            "resume",
            "--run",
            str(tmp_path / "run"),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )

    assert completed.returncode != 0
    assert completed.stdout == ""
    assert "saealib resume" in completed.stderr
    assert MESSAGE in completed.stderr
    assert list(tmp_path.iterdir()) == []


def test_cli_help_hides_resume(tmp_path):
    completed = subprocess.run(
        [sys.executable, "-m", "saealib.experiment._cli", "--help"],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert "run" in completed.stdout
    assert "resume" not in completed.stdout
    assert completed.stderr == ""
