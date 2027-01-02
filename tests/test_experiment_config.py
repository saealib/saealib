from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from _support.invariants import checked_public_entry

from saealib import max_fe
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.experiment import (
    AlgorithmEntry,
    ExperimentConfig,
    ExperimentRunner,
    TrialSpec,
    build_termination,
)
from saealib.registry import _REGISTRY, register

PROBLEM_SOURCE = """
import numpy as np
from saealib import Problem

problem = Problem(
    func=lambda x: float(np.sum(x**2)),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-2.0] * 3,
    ub=[2.0] * 3,
)
"""

CONFIG_SOURCE = """
problems:
  - ./problems/sphere.py
algorithms:
  - {name: default}
seeds: [0, 1]
termination: {max_fe: 60}
output_dir: ./results
record: [summary]
"""


@pytest.fixture
def experiment_dir(tmp_path):
    (tmp_path / "problems").mkdir()
    (tmp_path / "problems" / "sphere.py").write_text(PROBLEM_SOURCE, encoding="utf-8")
    (tmp_path / "experiment.yaml").write_text(CONFIG_SOURCE, encoding="utf-8")
    return tmp_path


def test_from_yaml_resolves_paths_against_the_config_file(experiment_dir):
    config = ExperimentConfig.from_yaml(experiment_dir / "experiment.yaml")

    assert config.problems == (experiment_dir / "problems" / "sphere.py",)
    assert config.output_dir == experiment_dir / "results"
    assert config.algorithms == (AlgorithmEntry(name="default", preset=None),)
    assert config.seeds == (0, 1)
    assert config.termination == {"max_fe": 60}
    assert config.n_workers == 1


def test_to_yaml_round_trips(experiment_dir):
    config = ExperimentConfig.from_yaml(experiment_dir / "experiment.yaml")

    written = config.to_yaml(experiment_dir / "copy.yaml")

    assert ExperimentConfig.from_yaml(written) == config
    text = written.read_text(encoding="utf-8")
    assert "record:" in text
    assert "history_channels:" not in text


def test_saved_config_with_history_channels_key_loads_the_record(tmp_path):
    (tmp_path / "problems").mkdir()
    (tmp_path / "problems" / "sphere.py").write_text(PROBLEM_SOURCE, encoding="utf-8")
    path = tmp_path / "old.yaml"
    path.write_text(
        CONFIG_SOURCE.replace(
            "record: [summary]", "history_channels: [front, summary]"
        ),
        encoding="utf-8",
    )

    config = ExperimentConfig.from_yaml(path)

    assert config.record == ("front", "summary")


_SAVED_PRESETS = Path(__file__).parent / "fixtures" / "saved_presets"


def test_saved_experiment_config_loads_preset_and_runs(tmp_path, monkeypatch):
    config = ExperimentConfig.from_yaml(_SAVED_PRESETS / "experiment_config.yaml")

    assert config.problems == ((_SAVED_PRESETS / "sphere_problem.py").resolve(),)
    assert config.algorithms[0].name == "ga_typed"
    assert (
        config.algorithms[0].preset
        == (_SAVED_PRESETS / "ga_typed_operators.yaml").resolve()
    )
    assert config.seeds == (0,)
    assert config.output_dir == (_SAVED_PRESETS / "experiment_output").resolve()
    assert config.n_workers == 1
    assert config.record == ("summary", "evaluation")
    assert config.result_format == "csv"
    assert config.termination == {"max_fe": 8}
    with checked_public_entry(monkeypatch):
        results = ExperimentRunner(replace(config, output_dir=tmp_path / "out")).run()
        generated = ExperimentRunner(
            replace(
                config,
                output_dir=tmp_path / "generated",
                termination={"max_fe": 40},
            )
        ).run()

    assert len(results) == 1
    assert results[0].fe >= 8
    assert results[0].output_dir is not None
    assert (results[0].output_dir / "archive.csv").exists()
    assert len(generated) == 1
    assert generated[0].gen > 0
    assert generated[0].fe > results[0].fe
    assert generated[0].output_dir is not None
    assert (generated[0].output_dir / "archive.csv").exists()


def test_config_with_history_channels_and_record_is_refused(tmp_path):
    (tmp_path / "problems").mkdir()
    (tmp_path / "problems" / "sphere.py").write_text(PROBLEM_SOURCE, encoding="utf-8")
    path = tmp_path / "both.yaml"
    path.write_text(
        CONFIG_SOURCE.replace(
            "record: [summary]",
            "record: [summary]\nhistory_channels: [front]",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError) as raised:
        ExperimentConfig.from_yaml(path)

    message = str(raised.value)
    assert "history_channels" in message
    assert "record" in message


def test_to_yaml_adds_the_suffix_and_writes_relative_paths(experiment_dir):
    config = ExperimentConfig.from_yaml(experiment_dir / "experiment.yaml")

    written = config.to_yaml(experiment_dir / "copy")

    assert written.name == "copy.yaml"
    assert "problems/sphere.py" in written.read_text(encoding="utf-8")


def test_relative_paths_are_absolute_and_round_trip_from_a_snapshot(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    config = ExperimentConfig(
        problems=[Path("problems/sphere.py")],
        algorithms=[AlgorithmEntry(name="default")],
        seeds=[0],
        output_dir=Path("results"),
        termination={"max_fe": 40},
    )

    assert config.problems == ((tmp_path / "problems/sphere.py").resolve(),)
    assert config.output_dir == (tmp_path / "results").resolve()

    loaded = ExperimentConfig.from_yaml(config.to_yaml(Path("results/config.yaml")))

    assert loaded.problems == config.problems
    assert loaded.output_dir == config.output_dir


def test_relative_path_preset_is_absolute_and_round_trips(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = ExperimentConfig(
        problems=[Path("problems/sphere.py")],
        algorithms=[
            AlgorithmEntry(
                name="custom",
                preset=Path("presets/custom.yaml"),
            )
        ],
        seeds=[0],
        output_dir=Path("results"),
    )

    expected_preset = (tmp_path / "presets/custom.yaml").resolve()
    assert config.algorithms[0].preset == expected_preset

    loaded = ExperimentConfig.from_yaml(config.to_yaml(tmp_path / "config.yaml"))

    assert loaded.algorithms[0].preset == expected_preset
    assert loaded.algorithms == config.algorithms


def test_checkpoint_interval_in_yaml_is_refused(experiment_dir):
    source = experiment_dir / "experiment.yaml"
    source.write_text(
        source.read_text(encoding="utf-8") + "checkpoint_interval: 7\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError) as error:
        ExperimentConfig.from_yaml(source)

    message = str(error.value)
    assert "checkpoint_interval" in message
    assert "saving and resuming a run is not supported" in message
    assert not (experiment_dir / "results").exists()


def test_checkpoint_interval_argument_is_refused(tmp_path):
    with pytest.raises(ConfigurationError) as error:
        ExperimentConfig(
            problems=(tmp_path / "a.py",),
            algorithms=(AlgorithmEntry("ga"),),
            seeds=(0,),
            output_dir=tmp_path / "out",
            checkpoint_interval=7,
        )

    message = str(error.value)
    assert "checkpoint_interval" in message
    assert "saving and resuming a run is not supported" in message
    assert not (tmp_path / "out").exists()
    assert list(tmp_path.iterdir()) == []


def test_a_bare_string_algorithm_names_itself_after_its_preset(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(
        "problems: [a.py]\nalgorithms: [ga_rbf_ib]\nseeds: [0]\noutput_dir: ./o\n",
        encoding="utf-8",
    )

    config = ExperimentConfig.from_yaml(path)

    assert config.algorithms == (AlgorithmEntry(name="ga_rbf_ib", preset="ga_rbf_ib"),)


def test_sequences_are_normalized_to_tuples(tmp_path):
    config = ExperimentConfig(
        problems=[tmp_path / "a.py"],
        algorithms=[AlgorithmEntry("ga")],
        seeds=[0],
        output_dir=tmp_path / "out",
    )

    assert config.problems == (tmp_path / "a.py",)
    assert config.seeds == (0,)


@pytest.mark.parametrize(
    "text, message",
    [
        ("algorithms: []\nseeds: [0]\noutput_dir: ./o\n", "problems"),
        ("problems: [a.py]\nseeds: [0]\noutput_dir: ./o\n", "algorithms"),
        ("problems: [a.py]\nalgorithms: [x]\noutput_dir: ./o\n", "seeds"),
        ("problems: [a.py]\nalgorithms: [x]\nseeds: [0]\n", "output_dir"),
    ],
)
def test_missing_required_keys_are_reported(tmp_path, text, message):
    path = tmp_path / "c.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValidationError, match=message):
        ExperimentConfig.from_yaml(path)


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(
        "problems: [a.py]\nalgorithms: [x]\nseeds: [0]\noutput_dir: ./o\nworkers: 4\n",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="workers"):
        ExperimentConfig.from_yaml(path)


def test_duplicate_algorithm_names_and_problem_stems_are_rejected(tmp_path):
    with pytest.raises(ValidationError, match="unique"):
        ExperimentConfig(
            problems=(tmp_path / "a.py",),
            algorithms=(AlgorithmEntry("ga"), AlgorithmEntry("ga")),
            seeds=(0,),
            output_dir=tmp_path / "out",
        )
    with pytest.raises(ValidationError, match="unique"):
        ExperimentConfig(
            problems=(tmp_path / "x" / "a.py", tmp_path / "y" / "a.py"),
            algorithms=(AlgorithmEntry("ga"),),
            seeds=(0,),
            output_dir=tmp_path / "out",
        )


def test_resolved_trial_directory_collisions_are_rejected(tmp_path):
    output_dir = tmp_path / "results"

    with pytest.raises(ValidationError, match="collision"):
        ExperimentConfig(
            problems=(tmp_path / "problem.py",),
            algorithms=(AlgorithmEntry("a/../b"), AlgorithmEntry("b")),
            seeds=(0,),
            output_dir=output_dir,
        )

    assert not output_dir.exists()


def test_algorithm_path_cannot_escape_its_problem_directory(tmp_path):
    with pytest.raises(ValidationError, match="algorithm"):
        ExperimentConfig(
            problems=(tmp_path / "problem.py",),
            algorithms=(AlgorithmEntry("../escape"),),
            seeds=(0,),
            output_dir=tmp_path / "results",
        )


def test_invalid_table_and_worker_count_are_rejected(tmp_path):
    with pytest.raises(ValidationError, match="table") as table_error:
        ExperimentConfig(
            problems=(tmp_path / "a.py",),
            algorithms=(AlgorithmEntry("ga"),),
            seeds=(0,),
            output_dir=tmp_path / "out",
            record=("nope",),
        )
    assert (
        "Accepted history tables: decision_candidates, evaluation, front, "
        "population, summary, surrogate_accuracy"
    ) in str(table_error.value)
    with pytest.raises(ValidationError, match="n_workers"):
        ExperimentConfig(
            problems=(tmp_path / "a.py",),
            algorithms=(AlgorithmEntry("ga"),),
            seeds=(0,),
            output_dir=tmp_path / "out",
            n_workers=0,
        )


@pytest.mark.parametrize(
    "indicator",
    [
        "invalid",
        {"type": "not_an_indicator"},
        {"type": "hypervolume", "params": {}},
        {"type": "gd", "params": {}},
    ],
)
def test_invalid_indicator_specs_are_rejected_during_config_validation(
    tmp_path, indicator
):
    with pytest.raises(ValidationError, match=r"indicator|requires"):
        ExperimentConfig(
            problems=(tmp_path / "a.py",),
            algorithms=(AlgorithmEntry("ga"),),
            seeds=(0,),
            output_dir=tmp_path / "out",
            indicator=indicator,
        )


def test_build_termination_combines_conditions_with_or():
    termination = build_termination({"max_fe": 10, "max_gen": 100})

    assert len(termination.conditions) == 2
    with pytest.raises(ValidationError, match="at least one"):
        build_termination({})


def test_build_termination_keeps_registered_and_dotted_condition_names():
    name = "ExperimentConfiguredBudget"
    try:
        register(name)(max_fe)
        terminations = (
            build_termination({name: 12}),
            build_termination({"saealib.max_fe": 12}),
            build_termination({"termination.max_fe": 12}),
        )
    finally:
        _REGISTRY.pop(name, None)

    for termination in terminations:
        assert len(termination.conditions) == 1
        assert getattr(termination.conditions[0], "value") == 12


def test_build_optimizer_applies_the_configured_termination(experiment_dir):
    config = ExperimentConfig.from_yaml(experiment_dir / "experiment.yaml")
    trial = TrialSpec(config.problems[0], config.algorithms[0], 4)

    optimizer = config.build_optimizer(trial)

    with optimizer.create_runtime(seed=4) as runtime:
        runtime.run()
        result = runtime.result()
    assert result.fe == 60


def test_trial_labels_and_directory_describe_the_sweep_point(tmp_path):
    trial = TrialSpec(tmp_path / "zdt1.py", AlgorithmEntry("nsga2"), 7)

    assert trial.labels == {
        "problem": "zdt1",
        "algorithm": "nsga2",
        "seed": "7",
    }
    assert trial.relative_dir.as_posix() == "zdt1/nsga2/seed7"


def test_config_without_termination_leaves_the_problem_files_budget(tmp_path):
    problem_path = tmp_path / "budgeted.py"
    problem_path.write_text(
        PROBLEM_SOURCE
        + "\nfrom saealib.termination import Termination, max_fe\n"
        + "termination = Termination(max_fe(20))\n",
        encoding="utf-8",
    )
    config = ExperimentConfig(
        problems=(problem_path,),
        algorithms=(AlgorithmEntry("default"),),
        seeds=(0,),
        output_dir=tmp_path / "results",
    )

    optimizer = config.build_optimizer(
        TrialSpec(config.problems[0], config.algorithms[0], 0)
    )

    with optimizer.create_runtime(seed=0) as runtime:
        runtime.run()
        result = runtime.result()
    assert result.fe == 20
    assert np.asarray(result.problem.direction).tolist() == [-1.0]
