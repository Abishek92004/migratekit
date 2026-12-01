"""Writes kaggle/migratekit_session.ipynb, the notebook for every Kaggle GPU session.

    python -m scripts.make_kaggle_notebook
Edit the cells here, not in the .ipynb, so the notebook stays reproducible. What each
session runs is defined in scripts/kaggle_run.py (PRESETS); the notebook only picks one.
"""
import json
from pathlib import Path

CELLS = [
    ("markdown", """# MigrateKit experiments on a free Kaggle GPU

**Before Save & Run All:**
1. **Settings → Accelerator → GPU T4 x2** (both GPUs are used: one experiment queue each).
2. **Settings → Internet → On.** Kaggle asks for phone verification once.
3. **+ Add Input → Upload → Dataset**: upload `migratekit_src.zip` (made with
   `python -m scripts.make_kaggle_bundle` on your laptop). Kaggle unpacks it.
4. Set `PRESET` in the last cell: `pilot`, then `s2`, `s3`, `s4` (see docs/KAGGLE_PLAN.md).
5. **Save Version → Save & Run All (Commit)**. An interactive session is lost when you close it.

The session stops itself after 11 hours at most. Download `results.zip` from the Output tab."""),

    ("code", """import glob, os, shutil
# Find the uploaded code (Kaggle unpacks zips; a zip that stayed packed also works).
src = next((os.path.dirname(os.path.dirname(p)) for p in
            glob.glob('/kaggle/input/**/migratekit/__init__.py', recursive=True)), None)
WORK = '/kaggle/working/migratekit'
if os.path.exists(WORK):
    shutil.rmtree(WORK)
if src:
    shutil.copytree(src, WORK)
else:
    zips = glob.glob('/kaggle/input/**/migratekit_src.zip', recursive=True)
    assert zips, 'Upload migratekit_src.zip as a dataset first (see the top cell).'
    shutil.unpack_archive(zips[0], WORK)
os.chdir(WORK)
print('code in', WORK); print(sorted(os.listdir('.')))"""),

    ("code", "!nvidia-smi"),

    ("code", """# vLLM plus the project requirements. Takes several minutes. The version is pinned:
# every result in the paper must come from the same vLLM (0.34.0 since the first pilot).
!pip install -q vllm==0.34.0 2>&1 | tail -3
!pip install -q -r requirements.txt 2>&1 | tail -3
import vllm; print('vllm', vllm.__version__)"""),

    ("code", """# The project's own tests (no Docker on Kaggle, so tests run in plain subprocesses).
os.environ['MIGRATEKIT_RUNNER'] = 'local'
!python -m pytest -q -x 2>&1 | tail -5"""),

    ("markdown", """**If a vLLM server fails to start:** the error is printed from `vllm_<gpu>.log`.
Look for "attention backend" or "compute capability", or out-of-memory. On a T4, try
`os.environ['VLLM_ATTENTION_BACKEND'] = 'TRITON_ATTN'` before the last cell, or pin an
older vLLM (`pip install vllm==<version>`)."""),

    ("code", """# The session: one vLLM server per GPU, one queue of experiments per server.
# See the plan without running it: !python -m scripts.kaggle_run --preset pilot --dry-run
PRESET = 'pilot'
!python -u -m scripts.kaggle_run --preset $PRESET 2>&1 | tee /kaggle/working/session.log"""),
]


def main() -> None:
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}},
        "cells": [
            {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True),
             **({"outputs": [], "execution_count": None} if kind == "code" else {})}
            for kind, text in CELLS
        ],
    }
    out = Path("kaggle/migratekit_session.ipynb")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
