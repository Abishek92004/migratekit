"""Builds kaggle/migratekit_src.zip, the code to upload as a private Kaggle dataset.

    python -m scripts.make_kaggle_bundle
It holds what git would publish (tracked files plus new files git does not ignore),
so .env, traces/ and results/ never leave the laptop. The notebook is regenerated too.
"""
import subprocess
import zipfile
from pathlib import Path

from scripts.make_kaggle_notebook import main as write_notebook

EXCLUDE = {"CLAUDE_CODE_CONTEXT.txt"}          # personal working notes
EXCLUDE_PREFIXES = ("kaggle/", "notes/.obsidian/", "paper/", ".claude/")   # the GPU needs no paper
OUT = Path("kaggle/migratekit_src.zip")


def main() -> None:
    write_notebook()
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    files = sorted(
        f for f in listed
        if f not in EXCLUDE and not f.startswith(EXCLUDE_PREFIXES) and Path(f).is_file()
    )
    assert not any(Path(f).name == ".env" for f in files), ".env must never be bundled"
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f)
    print(f"{len(files)} files -> {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
