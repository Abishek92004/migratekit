"""Checks the shop demo repo with no LLM: v1 code fails, the scripted v2 migration passes.

Run from the project root (Docker engine running):
    python -m scripts.check_shop
"""
import shutil
import tempfile
from pathlib import Path

from migratekit.repo_tools import RepoTools
from migratekit.workloads.shop_reference import REFERENCE_V2

SAMPLE = Path("samples/pydantic_v1_shop")


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="migratekit_shop_")) / "repo"
    shutil.copytree(SAMPLE, work)
    rt = RepoTools(work)

    print("1. v1 code under Pydantic v2 (expect FAILED):")
    out = rt.run_tests("")
    print("  ", out.splitlines()[0])
    assert out.startswith("FAILED"), "the v1 baseline should fail"

    print("2. Scripted v2 migration (expect PASSED):")
    for rel, text in REFERENCE_V2.items():
        rt.write_file(rel, text)
    out = rt.run_tests("")
    print("  ", out.splitlines()[0], "|", out.strip().splitlines()[-1])
    assert out.startswith("PASSED"), out

    print("Shop demo repo check complete.")
    shutil.rmtree(work.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
