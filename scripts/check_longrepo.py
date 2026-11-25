"""Checks the long-repo generator with no LLM: v1 fails, the v2 reference passes.

    python -m scripts.check_longrepo --groups 3
(Tests run in a local subprocess, so Docker is not needed.)
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from migratekit.repo_map import analyze_repo
from migratekit.repo_tools import LocalRunner, RepoTools
from migratekit.workloads.longrepo import generate, reference


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--modules", type=int, default=4)
    ap.add_argument("--models", type=int, default=3)
    args = ap.parse_args()

    root = generate(Path(tempfile.mkdtemp(prefix="migratekit_long_")) / "repo",
                    args.groups, args.modules, args.models)
    mods = analyze_repo(root).modules
    sizes = [len((root / m).read_text(encoding="utf-8")) for m in mods]
    code = sum(len(p.read_text(encoding="utf-8")) for p in root.rglob("*.py"))
    print(f"{len(mods)} modules, {min(sizes)}-{max(sizes)} chars each, "
          f"~{code // 4} tokens of code in total")
    assert max(sizes) < 6000, "a module would be truncated by read_file"

    rt = RepoTools(root, runner=LocalRunner())
    out = rt.run_tests("")
    print("v1 code:", out.splitlines()[0])
    assert out.startswith("FAILED")
    for rel, text in reference(args.groups, args.modules, args.models).items():
        rt.write_file(rel, text)
    out = rt.run_tests("")
    print("v2 reference:", out.splitlines()[0], "|", out.strip().splitlines()[-1])
    assert out.startswith("PASSED")
    print("Long-repo generator check complete.")
    shutil.rmtree(root.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
