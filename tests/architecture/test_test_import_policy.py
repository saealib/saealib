"""Tests keep their imports to the public library and shared support modules."""

from __future__ import annotations

import ast
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parents[1]
MAX_PRIVATE_SAEALIB_IMPORTS = 402


def test_test_files_do_not_import_other_test_files() -> None:
    test_stems = {path.stem for path in TESTS_ROOT.rglob("test_*.py")}
    violations: list[str] = []
    for path in sorted(TESTS_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                parts = (node.module or "").split(".")
                imported: list[str] = []
                if parts and parts[-1] in test_stems:
                    imported.append(parts[-1])
                imported.extend(
                    alias.name for alias in node.names if alias.name in test_stems
                )
            elif isinstance(node, ast.Import):
                imported = [
                    alias.name.split(".")[-1]
                    for alias in node.names
                    if alias.name.split(".")[-1] in test_stems
                ]
            else:
                continue
            for name in imported:
                violations.append(
                    f"  {path.relative_to(TESTS_ROOT)}:{node.lineno} imports {name}"
                )
    assert not violations, (
        "A test file must not import another test file; move shared helpers and "
        "fixtures to tests/_support/ and import them from there:\n"
        + "\n".join(violations)
    )


def test_private_saealib_imports_stay_within_the_bound() -> None:
    private_names = 0
    files: set[Path] = set()
    for path in sorted(TESTS_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                count = sum(
                    1
                    for alias in node.names
                    if alias.name.split(".")[0] == "saealib"
                    and any(part.startswith("_") for part in alias.name.split("."))
                )
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                parts = (node.module or "").split(".")
                if parts[0] != "saealib":
                    continue
                if any(part.startswith("_") for part in parts):
                    count = len(node.names)
                else:
                    count = sum(alias.name.startswith("_") for alias in node.names)
            else:
                continue
            if count:
                private_names += count
                files.add(path)
    assert private_names <= MAX_PRIVATE_SAEALIB_IMPORTS, (
        f"Tests import {private_names} private names from saealib across "
        f"{len(files)} files, above the bound of {MAX_PRIVATE_SAEALIB_IMPORTS}. "
        "Use the public surface instead of private saealib imports; after reducing "
        "the count, lower MAX_PRIVATE_SAEALIB_IMPORTS to the new count."
    )
