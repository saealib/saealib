import subprocess
import sys

from saealib.experiment import ExperimentConfig
from saealib.experiment._cli import main
from saealib.experiment._runner import ExperimentRunner

PROBLEM = """
import numpy as np
from saealib import Problem
problem = Problem(func=lambda x: float(np.sum(x**2)), dim=2, n_obj=1,
                  direction=np.array([-1.0]), lb=[-2.0, -2.0], ub=[2.0, 2.0])
"""


def _write_config(tmp_path, max_fe=60, workers=1):
    problem = tmp_path / "sphere.py"
    problem.write_text(PROBLEM, encoding="utf-8")
    config = tmp_path / "experiment.yaml"
    config.write_text(
        f"problems: [sphere.py]\nalgorithms: [{{name: default}}]\nseeds: [3]\n"
        f"output_dir: results\ntermination: {{max_fe: {max_fe}}}\n"
        f"n_workers: {workers}\n",
        encoding="utf-8",
    )
    return config


def test_run_cli_writes_summary_and_trial_files(tmp_path):
    config = _write_config(tmp_path)

    assert main(["run", "--config", str(config)]) == 0
    root = tmp_path / "results"
    assert (root / "summary.csv").exists()
    assert (root / "sphere" / "default" / "seed3" / "meta.json").exists()


def test_run_cli_workers_override(tmp_path):
    config = _write_config(tmp_path, workers=1)

    assert main(["run", "--config", str(config), "--workers", "2"]) == 0
    assert (
        ExperimentConfig.from_yaml(tmp_path / "results" / "config.yaml").n_workers == 2
    )


def test_run_cli_overwrite_allows_explicit_rerun(tmp_path):
    config = _write_config(tmp_path)

    assert main(["run", "--config", str(config)]) == 0
    assert main(["run", "--config", str(config)]) == 2
    assert main(["run", "--config", str(config), "--overwrite"]) == 0


def test_run_cli_configuration_errors_return_two(tmp_path, capsys):
    assert main(["run", "--config", str(tmp_path / "missing.yaml")]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "configuration error:" in captured.err

    config = _write_config(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8") + "unknown: true\n", encoding="utf-8"
    )
    assert main(["run", "--config", str(config)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "configuration error:" in captured.err
    assert not (tmp_path / "results").exists()


def test_run_cli_reports_checkpoint_interval_on_stderr(tmp_path, capsys):
    config = _write_config(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8") + "checkpoint_interval: 1\n",
        encoding="utf-8",
    )

    assert main(["run", "--config", str(config)]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "checkpoint_interval" in captured.err
    assert "saving and resuming a run is not supported" in captured.err
    assert not (tmp_path / "results").exists()


def test_run_cli_trial_errors_return_one(tmp_path, monkeypatch, capsys):
    config = _write_config(tmp_path)

    def fail_run(self):
        raise ValueError("trial failed")

    monkeypatch.setattr(ExperimentRunner, "run", fail_run)

    assert main(["run", "--config", str(config)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "trial execution failed: trial failed" in captured.err


def test_run_cli_runner_validation_error_is_reported_on_stderr(tmp_path, capsys):
    config = _write_config(tmp_path)
    trial_dir = tmp_path / "results" / "sphere" / "default" / "seed3"
    trial_dir.mkdir(parents=True)
    stale = trial_dir / "stale.txt"
    stale.write_text("stale", encoding="utf-8")

    assert main(["run", "--config", str(config)]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "configuration error:" in captured.err
    assert "--overwrite" in captured.err
    assert stale.read_text(encoding="utf-8") == "stale"


def test_run_cli_works_in_a_subprocess(tmp_path):
    config = _write_config(tmp_path)
    trial_dir = tmp_path / "results" / "sphere" / "default" / "seed3"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "saealib.experiment._cli",
            "run",
            "--config",
            str(config),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert (trial_dir / "archive.csv").exists()
