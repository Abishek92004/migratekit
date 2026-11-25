"""Generates long-horizon migration repos for the compaction experiments.

A repo with N groups holds N copies of the shop app, each in its own package
(app/g1/ ... app/gN/) with its own tests. One agent migrating all of it builds a
long context: about 4 file reads, 4 writes and several test runs per group.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from .shop_reference import REFERENCE_V2

SHOP = Path(__file__).resolve().parents[2] / "samples" / "pydantic_v1_shop"


def generate(out: str | Path, groups: int, src: str | Path = SHOP) -> Path:
    """Write the v1 repo to out (replacing it). Returns the repo path."""
    out, src = Path(out), Path(src)
    if out.exists():
        shutil.rmtree(out)
    (out / "app").mkdir(parents=True)
    (out / "tests").mkdir()
    (out / "app" / "__init__.py").write_text("", encoding="utf-8")
    (out / "tests" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy(src / "pytest.ini", out / "pytest.ini")
    for i in range(1, groups + 1):
        app_dir, test_dir = out / "app" / f"g{i}", out / "tests" / f"g{i}"
        app_dir.mkdir()
        test_dir.mkdir()
        for f in sorted((src / "app").glob("*.py")):
            shutil.copy(f, app_dir / f.name)
        (test_dir / "__init__.py").write_text("", encoding="utf-8")
        for f in sorted((src / "tests").glob("test_*.py")):
            text = re.sub(r"\bfrom app\.", f"from app.g{i}.", f.read_text(encoding="utf-8"))
            (test_dir / f.name).write_text(text, encoding="utf-8")
    return out


def reference(groups: int) -> dict[str, str]:
    """The scripted v2 migration of a generated repo: path -> file content."""
    return {
        rel.replace("app/", f"app/g{i}/", 1): text
        for i in range(1, groups + 1)
        for rel, text in REFERENCE_V2.items()
    }


LONG_TASK = (
    "Migrate this whole repository from Pydantic v1 to Pydantic v2 so that all tests pass. "
    "It has several packages under app/, each with tests under tests/. Work through them "
    "one package at a time: read its files and tests, rewrite the files, run that package's "
    "tests (run_tests with target tests/gN), then move on. Run the full suite at the end."
)
