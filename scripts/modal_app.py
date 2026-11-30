"""Runs the GPU experiments on Modal (serverless GPUs, $30 free credit a month).

One-time setup on the laptop:
    pip install modal
    modal setup                      # opens the browser to log in

Run a preset (each one starts vLLM, runs its commands and downloads a results zip):
    modal run scripts/modal_app.py --preset gate1 --gpu A10G --max-hours 0.5
    modal run scripts/modal_app.py --preset pilot --gpu A10G --max-hours 1.5
    modal run scripts/modal_app.py --preset pilot --gpu A10G --max-hours 1.5 --model Qwen/Qwen3-14B-AWQ
    modal run scripts/modal_app.py --preset e2    --gpu A10G --max-hours 5

Cost guards: --max-hours is a hard limit (Modal stops the container); before each
step the remaining time is checked, and every finished job is saved to the
"migratekit-results" volume right away. If a run is cut short, fetch what it saved:
    modal volume get migratekit-results / results_modal/
Model weights are cached in the "migratekit-cache" volume, so they download once.
"""
from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-8B-AWQ"
VLLM_PIP = os.getenv("MIGRATEKIT_VLLM_PIP", "vllm")   # pin after the first good run, e.g. vllm==X.Y.Z

# Approximate GPU-only prices in USD per hour; check modal.com/pricing. CPU and
# memory are billed on top (a few tens of cents per hour at cpu=4, memory=16 GB).
APPROX_RATE = {"T4": 0.59, "L4": 0.80, "A10G": 1.10, "L40S": 1.95,
               "A100-40GB": 2.10, "A100-80GB": 2.50, "H100": 3.95}

# Never upload secrets, local results, traces or the virtualenv.
SKIP_PARTS = {".venv", ".git", "traces", "results", "results_modal", "results_kaggle", "kaggle", "__pycache__",
              ".pytest_cache", ".obsidian", "paper", ".claude"}
SKIP_NAMES = {".env", "CLAUDE_CODE_CONTEXT.txt"}


def _ignore(path: Path) -> bool:
    return (any(part in SKIP_PARTS for part in path.parts) or path.name in SKIP_NAMES
            or path.name.startswith(".env") or path.suffix == ".log")


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(VLLM_PIP, "openai>=1.40", "mcp>=1.2,<2", "pydantic>=2.5", "pytest>=8.0",
                 "python-dotenv>=1.0", "rich>=13.0", "typer>=0.12")
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT, "/root/migratekit", ignore=_ignore)
)
cache = modal.Volume.from_name("migratekit-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("migratekit-results", create_if_missing=True)
app = modal.App("migratekit", image=image)

# ---- experiment presets -------------------------------------------------------
LOAD = "python -u -m scripts.run_load --runner local --metrics --retries 3 --retry-delay 2"
WAIT = "--test-latency 10"     # standard emulated test-suite time; the "wait" preset sweeps it
POLICIES = "--policies none,blocking,shadow,shadow_nowarm"
SUMMARY = "python -m scripts.summarize_results results/{name}"
YARN_64K = json.dumps({"rope_scaling": {"rope_type": "yarn", "factor": 2.0,
                                        "original_max_position_embeddings": 32768}})


def _load(name: str, args: str) -> list[str]:
    return [f"{LOAD} {args} --name {name}", SUMMARY.format(name=name)]


PRESETS: dict[str, dict] = {
    # Gate 1: cold vs pre-warmed resume latency. About 15 minutes.
    "gate1": {"max_len": 32768, "gpu_mem": 0.90, "cmds": [
        "python -u -m scripts.bench_warmup --model {model} --lengths 2000,4000,8000,12000 "
        "--full-ratio 2.5 --repeats 5 | tee results/gate1_{tag}.txt"]},
    # Pilot: every policy end to end, 2 jobs each. About 1 hour. Run it once per
    # candidate model (--model) and keep the one whose success rate is usable.
    "pilot": {"max_len": 32768, "gpu_mem": 0.90, "cmds":
              _load("pilot_{tag}", f"--groups 1 --jobs 2 --concurrency 2 {POLICIES} "
                                   f"--budget 16000 --max-steps 60 {WAIT}")},
    # E2: one agent at a time on the long repo (contexts up to ~60K). About 4-5 hours.
    "e2": {"max_len": 65536, "gpu_mem": 0.90, "hf_overrides": YARN_64K, "cmds":
           _load("e2_{tag}", f"--groups 3 --jobs 3 --concurrency 1 --repeats 3 {POLICIES} "
                             f"--budget 16000 --max-steps 100 {WAIT}")},
    # E3: concurrency sweep with a small KV pool (memory pressure). About 4-5 hours.
    "e3": {"max_len": 32768, "gpu_mem": 0.60, "cmds": [
        c for n in (2, 4, 8) for c in _load(
            f"e3_c{n}_{{tag}}", f"--groups 1 --jobs 8 --concurrency {n} {POLICIES} "
                                f"--budget 16000 --max-steps 60 {WAIT}")]},
    # Tool-wait sweep: how the benefit depends on test-suite time. About 2-3 hours.
    "wait": {"max_len": 32768, "gpu_mem": 0.90, "cmds": [
        c for s in (0, 5, 15, 30) for c in _load(
            f"wait_{s}s_{{tag}}", "--groups 1 --jobs 3 --concurrency 3 "
                                  "--policies blocking,shadow --budget 16000 --max-steps 60 "
                                  f"--test-latency {s}")]},
    # E5: ablations of ShadowCompact's knobs against blocking. About 3-4 hours.
    "e5": {"max_len": 32768, "gpu_mem": 0.90, "cmds": [
        c for name, extra in (("b8k", "--budget 8000"), ("b24k", "--budget 24000"),
                              ("llm", "--budget 16000 --strategy llm"),
                              ("keep1", "--budget 16000 --keep-turns 1"),
                              ("keep4", "--budget 16000 --keep-turns 4"))
        for c in _load(f"e5_{name}_{{tag}}", "--groups 2 --jobs 3 --concurrency 1 "
                                             f"--policies blocking,shadow --max-steps 80 "
                                             f"{WAIT} {extra}")]},
}


# ---- inside the container ----------------------------------------------------
def _vllm_cmd(model: str, max_len: int, gpu_mem: float, hf_overrides: str | None) -> str:
    cmd = (f"vllm serve {model} --port 8000 --dtype half --max-model-len {max_len} "
           f"--gpu-memory-utilization {gpu_mem} --enable-prefix-caching "
           "--enable-prompt-tokens-details --enable-auto-tool-choice "
           "--tool-call-parser hermes --reasoning-parser qwen3")
    if hf_overrides:
        cmd += f" --hf-overrides '{hf_overrides}'"
    return cmd


def _start_vllm(cmd: str, log_path: Path, wait_s: int = 1500) -> subprocess.Popen | None:
    log = log_path.open("a")
    log.write(f"\n$ {cmd}\n")
    log.flush()
    proc = subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if proc.poll() is not None:
            return None
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            return proc
        except Exception:  # noqa: BLE001 - still starting
            time.sleep(5)
    os.killpg(proc.pid, signal.SIGTERM)
    return None


def _run_step(cmd: str, timeout_s: float, log_path: Path) -> str:
    print(f"\n>>> {cmd}", flush=True)
    with log_path.open("a") as log:
        log.write(f"\n>>> {cmd}\n")
    proc = subprocess.Popen(f"{cmd} 2>&1 | tee -a {log_path}", shell=True, start_new_session=True)
    try:
        proc.wait(timeout=timeout_s)
        return "ok" if proc.returncode == 0 else f"exit {proc.returncode}"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        return "stopped: time limit"


@app.function(gpu="A10G", cpu=4, memory=16384, timeout=4 * 3600,
              volumes={"/cache": cache, "/results": results_vol})
def run_preset(preset: str, gpu: str, max_hours: float, model: str) -> bytes:
    start = time.time()
    deadline = start + max_hours * 3600 - 300          # keep 5 minutes to save results
    tag = f"{preset}_{gpu.lower().replace('-', '')}_{time.strftime('%m%d_%H%M')}"
    os.chdir("/root/migratekit")
    if not Path("results").exists():
        os.symlink("/results", "results")              # run_load writes into the volume
    logs = Path("/results/logs")
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{tag}.log"
    os.environ.update(
        MIGRATEKIT_BACKEND="vllm", MIGRATEKIT_VLLM_MODEL=model,
        MIGRATEKIT_VLLM_URL="http://localhost:8000/v1", MIGRATEKIT_RUNNER="local",
    )   # sampling and thinking-off come from DEFAULT_VLLM_BODY in openai_compat.py
    p = PRESETS[preset]
    env = subprocess.run("nvidia-smi; pip show vllm | head -2; python --version", shell=True,
                         capture_output=True, text=True).stdout
    (logs / f"{tag}_env.txt").write_text(env + f"\npreset={preset} gpu={gpu} model={model}\n")

    # Start vLLM; if the long-context setting is rejected, fall back to 32K and say so.
    tries = [(p["max_len"], p.get("hf_overrides"))]
    if p.get("hf_overrides"):
        tries.append((32768, None))
    server = None
    for max_len, overrides in tries:
        server = _start_vllm(_vllm_cmd(model, max_len, p["gpu_mem"], overrides),
                             logs / f"{tag}_vllm.log")
        if server:
            if (max_len, overrides) != tries[0]:
                print(f"NOTE: vLLM only started with max_len={max_len}; long contexts may fail.")
            break
    status = []
    if not server:
        status.append("vLLM did not start; see the vllm log in this zip")
    else:
        for cmd in p["cmds"]:
            cmd = cmd.format(tag=tag, model=model)
            left = deadline - time.time()
            if left < 300:
                status.append(f"skipped (no time left): {cmd}")
                continue
            status.append(f"{_run_step(cmd, left, log_path)}: {cmd}")
            results_vol.commit()                     # save progress after every step
        os.killpg(server.pid, signal.SIGTERM)
    hours = (time.time() - start) / 3600
    status.append(f"GPU time used: {hours:.2f} h")
    (logs / f"{tag}_status.txt").write_text("\n".join(status) + "\n")
    results_vol.commit()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in Path("/results").rglob("*"):
            rel = f.relative_to("/results")
            if f.is_file() and tag in str(rel) and "/work/" not in f"/{rel.as_posix()}/":
                z.write(f, rel.as_posix())
    print("\n".join(status))
    return buf.getvalue()


@app.local_entrypoint()
def main(preset: str = "pilot", gpu: str = "A10G", max_hours: float = 2.0, model: str = MODEL):
    if preset not in PRESETS:
        raise SystemExit(f"unknown preset {preset}; choose from {', '.join(PRESETS)}")
    if not 0 < max_hours <= 23:
        raise SystemExit("--max-hours must be between 0 and 23")
    rate = APPROX_RATE.get(gpu)
    if rate:
        print(f"{preset} on {gpu}: at most {max_hours} h, about ${max_hours * (rate + 0.3):.2f} "
              "worst case (approximate rates)")
    fn = run_preset.with_options(gpu=gpu, timeout=int(max_hours * 3600) + 600)
    data = fn.remote(preset, gpu, max_hours, model)
    out = Path("results_modal") / f"{preset}_{gpu}_{time.strftime('%Y%m%d_%H%M%S')}.zip"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(data)
    print(f"results: {out}")
