"""Runs a GPU session on Modal with scripts/kaggle_run.py, unchanged.

The main study runs on NVIDIA T4s, so its presets rent a machine with two T4s, like
Kaggle's: one vLLM 0.34.0 server per GPU, one queue of experiments per server. The a10g_*
presets rent one A10G and serve Qwen3-14B instead, a separate check on a stronger GPU and
model that is never pooled with the T4 results. kaggle_run.setup() picks GPU and model.

One-time setup on the laptop:
    pip install modal
    modal setup                      # opens the browser to log in

Run a session (with --detach it keeps running if the laptop goes offline):
    modal run --detach scripts/modal_app.py --preset smoke --hours 0.5 --wait   # waits, downloads
    modal run --detach scripts/modal_app.py --preset s4 --hours 6               # returns at once
    modal run --detach scripts/modal_app.py --preset a10g_e2 --hours 9

Cost guards. kaggle_run stops every queue at --hours and always writes results.zip, and
Modal stops the container 30 minutes after that at the latest. The workspace has a $30
usage limit and a $0 spend limit, so runs stop when the free credit is used up. Results
are written straight to the "migratekit-results" volume. Modal may preempt a container and
restart it; the cut-short attempt is then kept as <tag>_preempted_<time>. If a run is cut
short, fetch the results:
    modal volume get migratekit-results / results_modal/
Model weights are cached in the "migratekit-cache" volume, so they download once. Volume
storage is billed even after the credit runs out: delete both volumes when the paper's runs
are finished (modal volume delete migratekit-cache; modal volume delete migratekit-results).
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
# Approximate USD per hour, GPUs plus cpu=4 and 32 GB of memory; check modal.com/pricing.
# Used only for the estimate printed before a run, never for limits.
APPROX_USD_PER_HOUR = {"T4:2": 2 * 0.59 + 0.45, "A10G": 1.10 + 0.45}

# Never upload secrets, local results, traces or the virtualenv.
SKIP_PARTS = {".venv", ".git", "traces", "results", "results_modal", "results_kaggle", "kaggle",
              "__pycache__", ".pytest_cache", ".obsidian", "paper", ".claude"}
SKIP_NAMES = {".env", "CLAUDE_CODE_CONTEXT.txt"}


def _ignore(path: Path) -> bool:
    return (any(part in SKIP_PARTS for part in path.parts) or path.name in SKIP_NAMES
            or path.name.startswith(".env") or path.suffix == ".log")


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    # Two steps, in the Kaggle notebook's order: vLLM pinned to the version of every Kaggle
    # run, then the project requirements. In one step pip rejects mcp<2 next to vLLM 0.34.0;
    # the experiments never import mcp (only the multi-agent mode does).
    .pip_install("vllm==0.34.0")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT, "/root/migratekit", ignore=_ignore)
)
cache = modal.Volume.from_name("migratekit-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("migratekit-results", create_if_missing=True)
app = modal.App("migratekit", image=image)


@app.function(gpu="T4:2", cpu=4, memory=32768, timeout=4 * 3600,
              volumes={"/cache": cache, "/results": results_vol})
def run_session(preset: str, hours: float, gpu: str, tag: str) -> bytes:
    run_dir = Path("/results") / tag
    if run_dir.exists():
        # Modal restarts a preempted container with the same input; the cut-short attempt
        # is kept beside the new one, which starts from scratch.
        run_dir.rename(run_dir.with_name(f"{tag}_preempted_{time.strftime('%H%M%S')}"))
    (run_dir / "results").mkdir(parents=True)
    os.chdir("/root/migratekit")
    os.symlink(run_dir / "results", "results")    # run_load writes straight into the volume
    env = subprocess.run("nvidia-smi; pip show vllm | head -2; python --version", shell=True,
                         capture_output=True, text=True).stdout
    (run_dir / "env.txt").write_text(env + f"\npreset={preset} gpu={gpu}\n")
    subprocess.run(["python", "-u", "-m", "scripts.kaggle_run", "--preset", preset,
                    "--hours", str(hours), "--out", str(run_dir)])
    results_vol.commit()
    zipped = run_dir / "results.zip"
    return zipped.read_bytes() if zipped.exists() else b""


@app.local_entrypoint()
def main(preset: str = "smoke", hours: float = 0.5, wait: bool = False):
    """Without --wait the session is handed to Modal and this returns at once, so the
    laptop may sleep or lose its network (on 3 Dec a DNS failure on the laptop stopped a
    waiting run). Run it with `modal run --detach` and fetch the results when it ends."""
    import sys

    sys.path.insert(0, str(ROOT))
    from scripts.kaggle_run import PRESETS, setup

    if preset not in PRESETS:
        raise SystemExit(f"unknown preset {preset}; choose from {', '.join(sorted(PRESETS))}")
    if not 0 < hours <= 12:
        raise SystemExit("--hours must be between 0 and 12")
    gpu, model, _ = setup(preset)
    print(f"{preset} on {gpu} with {model}: at most {hours} h of experiments, about "
          f"${(hours + 0.5) * APPROX_USD_PER_HOUR[gpu]:.2f} worst case (approximate rates)")
    fn = run_session.with_options(gpu=gpu, timeout=int(hours * 3600) + 1800)
    tag = f"{preset}_{time.strftime('%m%d_%H%M')}"
    if not wait:
        call = fn.spawn(preset, hours, gpu, tag)
        print(f"started {tag} (call {call.object_id}). When it has ended, fetch the results:")
        print(f"  modal volume get migratekit-results {tag}/results.zip results_modal/{tag}.zip")
        print(f"Progress: modal volume get --force migratekit-results {tag}/lane_0.log -")
        return
    data = fn.remote(preset, hours, gpu, tag)
    if not data:
        raise SystemExit("no results.zip came back; fetch the volume: "
                         "modal volume get migratekit-results / results_modal/")
    out = Path("results_modal") / f"{preset}_{time.strftime('%Y%m%d_%H%M%S')}.zip"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(data)
    print(f"results: {out}")
