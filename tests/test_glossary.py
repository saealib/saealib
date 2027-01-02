"""Glossary pages stay paired and every referenced name and file exists."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

import saealib as sl

ROOT = Path(__file__).resolve().parents[1]
GLOSSARIES = {
    language: ROOT / "docs" / language / "glossary.md" for language in ("en", "ja")
}
SL_NAME = re.compile(
    r"(?<![A-Za-z0-9_])sl\.[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)
FILE_PATH = re.compile(r"\b(?:src/|docs/|tests/|scripts/)[A-Za-z0-9_./-]+\.(?:py|md)\b")


def _entries(path: Path) -> dict[str, str]:
    terms: list[str] = []
    bodies: dict[str, list[str]] = {}
    current: str | None = None
    in_glossary = False
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped == "```{glossary}":
            in_glossary = True
            current = None
            continue
        if in_glossary and stripped == "```":
            in_glossary = False
            current = None
            continue
        if not in_glossary:
            continue
        if line and not line[0].isspace():
            current = stripped
            terms.append(current)
            bodies[current] = []
        elif current is not None:
            bodies[current].append(line)
    duplicates = [term for term, count in Counter(terms).items() if count > 1]
    assert not duplicates, f"Duplicate glossary terms in {path}: {duplicates}"
    entries = {term: "\n".join(bodies[term]).strip() for term in terms}
    assert entries, f"No glossary entries in {path}"
    assert all(entries.values()), f"Empty glossary entry in {path}"
    return entries


def test_glossaries_define_the_same_words() -> None:
    english = _entries(GLOSSARIES["en"])
    japanese = _entries(GLOSSARIES["ja"])
    assert set(english) == set(japanese)


@pytest.mark.parametrize("language", ["en", "ja"])
def test_glossary_public_names_and_files_exist(language: str) -> None:
    entries = _entries(GLOSSARIES[language])
    text = "\n".join(entries.values())
    for name in SL_NAME.findall(text):
        target: object = sl
        for part in name.removeprefix("sl.").split("."):
            assert hasattr(target, part), f"{name}: {part!r} is missing"
            target = getattr(target, part)
    for relative in FILE_PATH.findall(text):
        assert (ROOT / relative).is_file(), f"{relative} does not exist"
