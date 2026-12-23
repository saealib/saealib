"""Tests for the runtime randomness creation guard."""

from __future__ import annotations

import ast
import inspect
import json
import os
import pickle
import random
import subprocess
import sys
from types import SimpleNamespace

import _randomness_guard as guard
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not guard._installed, reason="guard disabled")


def _frame(filename, qualname, line=5, locals_=None, back=None):
    return SimpleNamespace(
        f_code=SimpleNamespace(
            co_filename=filename,
            co_name=qualname.rsplit(".", 1)[-1],
            co_qualname=qualname,
        ),
        f_lineno=line,
        f_locals={} if locals_ is None else locals_,
        f_back=back,
    )


def _records_scope():
    before = dict(guard._records)
    guard._records.clear()
    return before


def _restore_records(before):
    guard._records.clear()
    guard._records.update(before)


def test_frame_filter_walks_past_dependency_and_stdlib_frames():
    library = _frame(f"{guard.ROOT}/crossover/crossover.py", "Crossover.crossover")
    dependency = _frame(
        "/venv/lib/python3.12/site-packages/scipy/stats/_qmc.py",
        "random",
        back=library,
    )
    stdlib = _frame(f"{guard._STDLIB_PREFIX}random.py", "seed", back=dependency)
    assert guard._site_for_frame(stdlib) == (
        "crossover/crossover.py",
        "Crossover.crossover",
    )

    test = _frame(str(guard.ROOT.parent.parent / "tests" / "test_x.py"), "objective")
    assert (
        guard._site_for_frame(
            _frame("/venv/site-packages/deap/tools.py", "mate", back=test)
        )
        is None
    )
    assert (
        guard._site_for_frame(_frame("/venv/site-packages/deap/tools.py", "mate"))
        is None
    )
    assert (
        guard._site_for_frame(_frame("<frozen importlib._bootstrap>", "load")) is None
    )
    assert guard._site_for_frame(test) is None


def test_frame_filter_resolves_class_body_default_arguments(tmp_path, monkeypatch):
    module = tmp_path / "sample.py"
    module.write_text(
        "class Holder:\n"
        "    def method(self, rng=build_default()):\n"
        "        return rng\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(guard, "ROOT", tmp_path)
    monkeypatch.setattr(guard, "_ROOT_PREFIX", str(tmp_path) + os.sep)
    frame = _frame(
        str(module),
        "Holder",
        line=2,
        locals_={"__qualname__": "Holder", "__module__": "sample"},
    )
    assert guard._site_for_frame(frame) == ("sample.py", "Holder.method")


def test_default_owner_names_module_functions_and_methods():
    tree = ast.parse(
        "def module_level(rng=build()):\n"
        "    return rng\n"
        "class Holder:\n"
        "    def method(self, rng=build(0)):\n"
        "        return rng\n"
    )
    assert guard._default_owner(tree, 1) == "module_level"
    assert guard._default_owner(tree, 4) == "Holder.method"
    assert guard._default_owner(tree, 2) is None


def test_enclosing_name_names_nested_definitions():
    tree = ast.parse(
        "class Holder:\n"
        "    def method(self):\n"
        "        def nested():\n"
        "            return 1\n"
        "        return nested\n"
    )
    assert guard._enclosing_name(tree, 4) == "Holder.method.nested"
    assert guard._enclosing_name(tree, 2) == "Holder.method"
    assert guard._enclosing_name(tree, 1) == "Holder"


def test_record_counts_library_frames_and_ignores_dependencies():
    before = _records_scope()
    try:
        dependency = _frame("/venv/site-packages/deap/tools.py", "mate")
        guard._record("unseeded-generator", dependency)
        assert not guard._records
        guard._record(
            "unseeded-generator",
            _frame(f"{guard.ROOT}/crossover/crossover.py", "Crossover.crossover"),
        )
        guard._record(
            "unseeded-generator",
            _frame(f"{guard.ROOT}/crossover/crossover.py", "Crossover.crossover"),
        )
        guard._record(
            "unseeded-generator",
            _frame(
                "/venv/site-packages/scipy/stats/_qmc.py", "random", back=dependency
            ),
        )
        assert guard.recorded() == {
            ("crossover/crossover.py", "Crossover.crossover", "unseeded-generator"): 2
        }
    finally:
        _restore_records(before)


def test_node_payloads_merge_and_judge_without_local_installation(monkeypatch):
    unknown = ("unknown/unknown.py", "Unknown.cross", "unseeded-generator")
    hit = ("probe/sample.py", "build", "runtime-creation")
    unhit = ("probe/sample.py", "seed", "runtime-creation")
    scan_site = ("probe/sample.py", "build", "literal-seed")
    monkeypatch.setattr(
        guard,
        "_allowlist",
        lambda: {
            scan_site: SimpleNamespace(runtime_only=False),
            hit: SimpleNamespace(runtime_only=True),
            unhit: SimpleNamespace(runtime_only=True),
        },
    )
    before = _records_scope()
    try:
        guard._records[unknown] = 1
        guard._records[hit] = 2
        first = guard.export_payload()
        guard._records.clear()
        guard._records[unknown] = 2
        second = guard.export_payload()
        assert json.loads(json.dumps(first)) == first
        assert json.loads(json.dumps(second)) == second
        guard._records.clear()
        monkeypatch.setattr(guard, "_installed", False)
        guard.merge_payload(first)
        guard.merge_payload(second)
        assert guard.recorded() == {unknown: 3, hit: 2}
        assert guard.unexpected() == [
            "unknown/unknown.py::Unknown.cross unseeded-generator (count=3)"
        ]
        assert guard.unhit_runtime_sites() == ["probe/sample.py::seed runtime-creation"]
    finally:
        _restore_records(before)


def test_a_violating_run_under_xdist_reports_the_site_and_fails(tmp_path):
    probe = guard.ROOT / "_probe_unseeded.py"
    plugin = tmp_path / "_inject_randomness.py"
    plugin.write_text(
        "import numpy as np\n"
        "def pytest_runtest_call(item):\n"
        "    exec(\n"
        f"        compile('np.random.default_rng()', {str(probe)!r}, 'exec'),\n"
        "        {'np': np},\n"
        "    )\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{tmp_path}{os.pathsep}{existing}" if existing else str(tmp_path)
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-p",
            "_inject_randomness",
            "-n",
            "2",
            "-q",
            "tests/architecture/test_test_import_policy.py::test_test_files_do_not_import_other_test_files",
        ],
        cwd=guard.ROOT.parents[1],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "_probe_unseeded.py::<module> unseeded-generator (count=1)" in result.stdout


def test_calls_from_test_frames_are_not_recorded():
    before = _records_scope()
    try:
        np.random.default_rng()
        np.random.default_rng(3)
        random.random()
        assert not guard._records
    finally:
        _restore_records(before)


def test_seeded_factory_wrapper_matches_original():
    wrapper = np.random.default_rng
    original = getattr(wrapper, "__wrapped__")
    assert wrapper.__name__ == "default_rng"
    np.testing.assert_array_equal(
        wrapper(2024).integers(0, 1000, 8),
        original(2024).integers(0, 1000, 8),
    )


def test_class_identity_and_pickling_are_untouched():
    assert type(np.random.default_rng(1)) is np.random.Generator
    for cls in (
        np.random.Generator,
        np.random.SeedSequence,
        np.random.RandomState,
    ):
        assert pickle.loads(pickle.dumps(cls)) is cls


def test_wrapped_functions_pickle_as_their_original():
    wrapped = [
        value
        for module in (np.random, random)
        for value in vars(module).values()
        if isinstance(value, guard._Recording)
    ]
    assert len(wrapped) > 20
    for wrapper in wrapped:
        original = getattr(wrapper, "__wrapped__")
        restored = pickle.loads(pickle.dumps(wrapper))
        assert not isinstance(restored, guard._Recording)
        assert callable(restored)
        assert type(restored) is type(original)
        assert restored.__name__ == original.__name__
        assert restored.__qualname__ == original.__qualname__
        assert inspect.signature(restored) == inspect.signature(original)
        if isinstance(original.__reduce_ex__(pickle.DEFAULT_PROTOCOL), str):
            assert restored is original


def test_global_numpy_wrapper_matches_original():
    wrapper = np.random.seed
    original = getattr(wrapper, "__wrapped__")
    get_state = getattr(np.random.get_state, "__wrapped__")
    wrapper(12345)
    first = get_state()
    original(12345)
    second = get_state()
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    assert first[2:] == second[2:]


def test_stdlib_random_wrapper_matches_original():
    wrapper = random.seed
    original = getattr(wrapper, "__wrapped__")
    draw = getattr(random.random, "__wrapped__")
    wrapper(99)
    first = draw()
    original(99)
    second = draw()
    assert first == second


def test_public_numpy_random_functions_are_wrapped():
    calls = {
        "bytes": "value = getattr(np.random, 'bytes')(8)",
        "get_bit_generator": "value = getattr(np.random, 'get_bit_generator')()",
    }
    for name, source in calls.items():
        if not hasattr(np.random, name):
            continue
        before = _records_scope()
        try:
            exec(
                compile(source, str(guard.ROOT / "review_probe.py"), "exec"),
                {"np": np},
            )
            assert guard.recorded() == {
                ("review_probe.py", "<module>", "global-numpy-random"): 1
            }
        finally:
            _restore_records(before)


def test_passing_existing_generator_is_not_a_creation():
    before = _records_scope()
    try:
        rng = np.random.default_rng(7)
        bit_generator = np.random.PCG64(7)
        for source in (
            "np.random.default_rng(rng)",
            "np.random.default_rng(seed=rng)",
            "np.random.default_rng(bit_generator)",
            "np.random.default_rng(seed=bit_generator)",
        ):
            exec(
                compile(source, str(guard.ROOT / "review_probe.py"), "exec"),
                {"np": np, "rng": rng, "bit_generator": bit_generator},
            )
        assert guard.recorded() == {}
    finally:
        _restore_records(before)


def test_dependency_module_body_is_not_recorded_but_its_functions_are(
    tmp_path, monkeypatch
):
    dependency = tmp_path / "site-packages" / "review_dep.py"
    dependency.parent.mkdir(parents=True)
    dependency.write_text(
        "import numpy as np\n"
        "\n"
        "\n"
        "def make():\n"
        "    np.random.default_rng()\n"
        "\n"
        "\n"
        "np.random.default_rng()\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(dependency.parent))
    before = _records_scope()
    try:
        exec(
            compile("import review_dep", str(guard.ROOT / "review_probe.py"), "exec"),
            {},
        )
        assert guard.recorded() == {}
        module = sys.modules["review_dep"]
        exec(
            compile("review_dep.make()", str(guard.ROOT / "review_probe.py"), "exec"),
            {"review_dep": module},
        )
        assert guard.recorded() == {
            ("review_probe.py", "<module>", "unseeded-generator"): 1
        }
    finally:
        monkeypatch.delitem(sys.modules, "review_dep", raising=False)
        _restore_records(before)


def test_dependency_helper_creation_is_attributed_to_the_library():
    qmc = pytest.importorskip("scipy.stats.qmc")
    before = _records_scope()
    try:
        exec(
            compile(
                "qmc.LatinHypercube(d=2, seed=None).random(1)",
                str(guard.ROOT / "review_probe.py"),
                "exec",
            ),
            {"qmc": qmc},
        )
        assert guard.recorded() == {
            ("review_probe.py", "<module>", "unseeded-generator"): 1
        }
        assert guard.unexpected() == [
            "review_probe.py::<module> unseeded-generator (count=1)"
        ]
    finally:
        _restore_records(before)


def test_sklearn_random_state_construction_is_not_wrapped():
    check_random_state = pytest.importorskip("sklearn.utils").check_random_state
    before = _records_scope()
    try:
        exec(
            compile(
                "check_random_state(7).rand(1)",
                str(guard.ROOT / "review_probe.py"),
                "exec",
            ),
            {"check_random_state": check_random_state},
        )
        assert guard.recorded() == {}
    finally:
        _restore_records(before)


def test_seeded_creation_is_allowed_at_a_scan_seed_site(monkeypatch):
    before = _records_scope()
    scan_site = ("probe/sample.py", "build", "literal-seed")
    monkeypatch.setattr(
        guard, "_allowlist", lambda: {scan_site: SimpleNamespace(count=1)}
    )
    try:
        guard._records[("probe/sample.py", "build", "runtime-creation")] = 1
        assert guard.unexpected() == []
    finally:
        _restore_records(before)


def test_unrelated_rule_at_an_allowlisted_site_is_reported():
    source = (
        "def seeded_global_random():\n"
        '    return getattr(np.random, "default_rng")()\n'
        "seeded_global_random()\n"
    )
    before = _records_scope()
    try:
        exec(
            compile(source, str(guard.ROOT / "_rng.py"), "exec"),
            {"np": np},
        )
        assert guard.unexpected() == [
            "_rng.py::seeded_global_random unseeded-generator (count=1)"
        ]
    finally:
        _restore_records(before)


def test_recorded_sites_in_the_stream_module_are_allowed():
    before = _records_scope()
    try:
        guard._records[
            ("execution/_random_streams.py", "SeedStream.generator", "runtime-creation")
        ] = 1
        assert guard.unexpected() == []
    finally:
        _restore_records(before)


def test_unexpected_reports_sites_outside_the_allowlist():
    before = _records_scope()
    try:
        guard._records[
            ("unknown/unknown.py", "Unknown.cross", "unseeded-generator")
        ] = 1
        assert guard.unexpected() == [
            "unknown/unknown.py::Unknown.cross unseeded-generator (count=1)"
        ]
    finally:
        _restore_records(before)


def test_stdlib_public_functions_are_wrapped():
    from importlib import import_module

    if not hasattr(random, "binomialvariate"):
        pytest.skip("binomialvariate is unavailable")
    before = _records_scope()
    try:
        exec(
            compile(
                'value = import_module("random").binomialvariate(2, 0.5)',
                str(guard.ROOT / "review_probe.py"),
                "exec",
            ),
            {"import_module": import_module},
        )
        assert guard.recorded() == {("review_probe.py", "<module>", "stdlib-random"): 1}
    finally:
        _restore_records(before)


def test_stdlib_bridge_suppresses_draws_inside_its_block():
    from saealib._rng import seeded_global_random

    path = str(guard.ROOT / "review_probe.py")
    source = "import random\nrandom.random()"
    before = _records_scope()
    try:
        exec(compile(source, path, "exec"), {})
        assert guard.recorded() == {("review_probe.py", "<module>", "stdlib-random"): 1}
        guard._records.clear()
        with seeded_global_random(np.random.default_rng(7)):
            exec(compile(source, path, "exec"), {})
            assert guard._depth("stdlib") == 1
        assert ("review_probe.py", "<module>", "stdlib-random") not in guard._records
        assert guard._depth("stdlib") == 0
        guard._records.clear()
        with (
            pytest.raises(RuntimeError, match="boom"),
            seeded_global_random(np.random.default_rng(7)),
        ):
            exec(compile(source, path, "exec"), {})
            raise RuntimeError("boom")
        assert ("review_probe.py", "<module>", "stdlib-random") not in guard._records
        assert guard._depth("stdlib") == 0
    finally:
        guard._set_depth("stdlib", 0)
        _restore_records(before)


def test_numpy_bridge_suppresses_draws_inside_its_block():
    from saealib._rng import seeded_global_numpy_random

    path = str(guard.ROOT / "review_probe.py")
    source = "import numpy as np\nnp.random.standard_normal()"
    before = _records_scope()
    try:
        exec(compile(source, path, "exec"), {})
        assert guard.recorded() == {
            ("review_probe.py", "<module>", "global-numpy-random"): 1
        }
        guard._records.clear()
        with seeded_global_numpy_random(np.random.default_rng(7)):
            exec(compile(source, path, "exec"), {})
            assert guard._depth("numpy") == 1
        assert (
            "review_probe.py",
            "<module>",
            "global-numpy-random",
        ) not in guard._records
        assert guard._depth("numpy") == 0
        guard._records.clear()
        with (
            pytest.raises(RuntimeError, match="boom"),
            seeded_global_numpy_random(np.random.default_rng(7)),
        ):
            exec(compile(source, path, "exec"), {})
            raise RuntimeError("boom")
        assert (
            "review_probe.py",
            "<module>",
            "global-numpy-random",
        ) not in guard._records
        assert guard._depth("numpy") == 0
    finally:
        guard._set_depth("numpy", 0)
        _restore_records(before)
