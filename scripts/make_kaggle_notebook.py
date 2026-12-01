"""Writes kaggle/migratekit_pilot.ipynb, the notebook for the free Kaggle GPU pilot.

    python -m scripts.make_kaggle_notebook
Edit the cells here, not in the .ipynb, so the notebook stays reproducible.
"""
import json
from pathlib import Path

MODEL = "Qwen/Qwen3-8B-AWQ"   # 4-bit, about 6 GB: leaves about 8 GB of a T4 for the KV cache
# Qwen/Qwen3-14B-AWQ (about 10 GB) uses tools more reliably but leaves only ~3 GB of KV
# cache on one T4; lower --max-model-len to 16384 if you try it there.

CELLS = [
    ("markdown", """# MigrateKit pilot on a free Kaggle GPU

**Before Run All:**
1. **Settings → Accelerator → GPU T4 x2** (only one GPU is used).
2. **Settings → Internet → On.** Kaggle asks for phone verification once.
3. **+ Add Input → Upload → Dataset**: upload `migratekit_src.zip` (made with
   `python -m scripts.make_kaggle_bundle` on your laptop). Kaggle unpacks it.

It takes about 1–2 hours: install (~10 min), model download (~5 min), Gate 1 (~10 min),
pilot (~1 h). Download `results.zip` from the Output panel at the end."""),

    ("code", """import glob, os, shutil, signal, subprocess, sys, time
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

    ("code", """# vLLM plus the project requirements. Takes several minutes.
!pip install -q vllm 2>&1 | tail -3
!pip install -q -r requirements.txt 2>&1 | tail -3
import vllm; print('vllm', vllm.__version__)"""),

    ("code", """# The project's own tests (no Docker on Kaggle, so tests run in plain subprocesses).
os.environ['MIGRATEKIT_RUNNER'] = 'local'
!python -m pytest -q -x 2>&1 | tail -5"""),

    ("code", f"""MODEL = '{MODEL}'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
cmd = ('vllm serve ' + MODEL + ' --port 8000 --dtype half --max-model-len 32768 '
       '--gpu-memory-utilization 0.90 --enable-prefix-caching --enable-prompt-tokens-details '
       '--enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3')
# Own process group, so the end of the notebook can stop vLLM and its engine processes;
# stopping only the shell left vLLM running and the Kaggle version ran on to its 12 h limit.
server = subprocess.Popen(cmd + ' > /kaggle/working/vllm.log 2>&1', shell=True,
                          start_new_session=True)
import urllib.request
for i in range(180):                      # up to 15 minutes (first run downloads the model)
    try:
        urllib.request.urlopen('http://localhost:8000/v1/models', timeout=5); print('server ready'); break
    except Exception:
        if server.poll() is not None:
            print(open('/kaggle/working/vllm.log').read()[-3000:]); raise SystemExit('vLLM exited')
        time.sleep(5)
else:
    print(open('/kaggle/working/vllm.log').read()[-3000:]); raise SystemExit('vLLM did not start')
!grep -iE "KV cache|maximum concurrency" /kaggle/working/vllm.log | tail -3
!curl -s localhost:8000/metrics | grep -E "^vllm:(kv_cache_usage|gpu_cache_usage|prefix_cache|num_requests)" | head"""),

    ("markdown", """**If vLLM fails to start on the T4:**
- Look for "attention backend" or "compute capability" in the log above. Restart the
  server cell after `os.environ['VLLM_ATTENTION_BACKEND'] = 'TRITON_ATTN'`, or pin an
  older vLLM (`pip install vllm==<version>`).
- Out of memory: lower `--max-model-len` to 16384, or switch MODEL to `Qwen/Qwen3-4B-AWQ`.
- Write down the metric names printed above; `migratekit/serving/vllm_metrics.py` must know them."""),

    ("code", """# Gate 1: is a pre-warmed compacted context faster to resume than a cold one?
!python -u -m scripts.bench_warmup --model $MODEL --lengths 2000,4000,8000 --full-ratio 3 --repeats 3 \\
    | tee /kaggle/working/gate1.txt"""),

    ("markdown", """**Gate 1 passes** if `cold/warm` is clearly above 1 (aim for 3x or more at 8000) and
`warm cached` is close to L. If it fails, stop here and look at the log; the pilot below
would not show anything useful."""),

    ("code", """# Pilot: 2 jobs per policy, 2 at a time, on a 1-group generated repo.
os.environ.update(
    MIGRATEKIT_BACKEND='vllm', MIGRATEKIT_VLLM_MODEL=MODEL,
    MIGRATEKIT_VLLM_URL='http://localhost:8000/v1', MIGRATEKIT_RUNNER='local',
)   # sampling and thinking-off come from DEFAULT_VLLM_BODY in openai_compat.py
!python -u -m scripts.run_load --groups 1 --jobs 2 --concurrency 2 --runner local --metrics \\
    --policies none,blocking,shadow,shadow_nowarm --budget 16000 --max-steps 60 --test-latency 10 \\
    --retries 3 --retry-delay 2 --name pilot_kaggle 2>&1 | tee /kaggle/working/pilot.log"""),

    ("code", """!python -m scripts.summarize_results results/pilot_kaggle
!python -m scripts.replay_traces extract "results/pilot_kaggle/*/trace.jsonl" --out results/pilot_kaggle/traj.jsonl"""),

    ("code", """# Pack everything to download (Output panel → results.zip).
for f in ['vllm.log', 'gate1.txt', 'pilot.log']:
    if os.path.exists('/kaggle/working/' + f):
        shutil.copy('/kaggle/working/' + f, 'results/')
shutil.make_archive('/kaggle/working/results', 'zip', 'results')
os.killpg(server.pid, signal.SIGTERM)     # the shell, vLLM and its engine processes
time.sleep(20)
try:
    os.killpg(server.pid, signal.SIGKILL)  # anything still running
except ProcessLookupError:
    pass
print('done: /kaggle/working/results.zip')"""),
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
    out = Path("kaggle/migratekit_pilot.ipynb")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
