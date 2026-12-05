"""One Kaggle GPU session: a vLLM server on each T4 and one queue of experiments per server.

On Kaggle (the notebook runs this):
    python -u -m scripts.kaggle_run --preset pilot
On the laptop, to see what a session will run:
    python -m scripts.kaggle_run --preset s2 --dry-run

Kaggle's "GPU T4 x2" gives two GPUs and charges quota for session time, so two lanes
finish two experiments in the time of one. Each lane has its own server, so the two
never share a KV cache. A lane runs its commands one after another. At the deadline
(--hours) any lane still running is stopped, so a session always ends with results.zip
before Kaggle's 12-hour limit; run_load saves jobs.csv after every job, so finished jobs
are kept.

Every lane serves the same model with the same flags. A T4 at 0.90 memory holds a KV
cache of 39,424 tokens (run3 vllm.log), so 4-8 agents with ~10K-token contexts already
put the cache under pressure; E3 needs no smaller pool.
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL = "Qwen/Qwen3-8B-AWQ"   # 4-bit, about 6 GB; the 14B model does not fit next to a KV cache
MODEL_14B = "Qwen/Qwen3-14B-AWQ"   # about 9.6 GB: on a 24 GB A10G it leaves ~60K tokens of KV
# On T4s the KV cache is fixed at 616 blocks of 64 tokens (39,424 tokens). Left to its own
# memory profiling, vLLM gave the server started second 44,032 tokens on Kaggle and on Modal
# alike (it measured less peak activation memory), so the two queues of a session differed.
# A10G sessions run one server, so they keep vLLM's own sizing (recorded in vllm_0.log).
T4_BLOCKS = 616
SERVE = ("vllm serve {model} --port {port} --dtype half --max-model-len 32768 "
         "--gpu-memory-utilization 0.90{blocks} "
         "--enable-prefix-caching --enable-prompt-tokens-details "
         "--enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3")
LOAD = "python -u -m scripts.run_load --runner local --metrics --retries 3 --retry-delay 2"
# "none" runs last: its jobs are the longest, and the deadline should cut them, not the others.
ALL = "--policies blocking,shadow,shadow_nowarm,none"
PAIR = "--policies blocking,shadow"
WAIT = "--test-latency 10"          # emulated test-suite time; the wait sweep varies it
STD = "--budget 16000 --max-steps 100"


def experiment(name: str, args: str) -> list[str]:
    return [
        f"{LOAD} {args} --name {name}",
        f"python -m scripts.summarize_results results/{name}",
        f'python -m scripts.replay_traces extract "results/{name}/*/trace.jsonl" '
        f"--out results/{name}/traj.jsonl",
    ]


def lane(*experiments: list[str]) -> list[str]:
    return [c for e in experiments for c in e]


# Hours are rough guesses from the 1 Dec pilot; the deadline guard covers a bad guess.
PRESETS: dict[str, list[list[str]]] = {
    # S1, about 2-3 h: the pilot, with its four policies split over the two GPUs.
    "pilot": [
        lane(experiment("pilot_a", f"--groups 1 --jobs 2 --concurrency 2 "
                                   f"--policies none,blocking {STD} {WAIT}")),
        lane(experiment("pilot_b", f"--groups 1 --jobs 2 --concurrency 2 "
                                   f"--policies shadow,shadow_nowarm {STD} {WAIT}")),
    ],
    # S2, about 10 h: E2, one agent at a time on a 2-group repo | the tool-wait sweep.
    "s2": [
        lane(experiment("e2", f"--groups 2 --jobs 3 --concurrency 1 {ALL} {STD} {WAIT}")),
        lane(*[experiment(f"wait_{s}s", f"--groups 1 --jobs 3 --concurrency 3 {PAIR} {STD} "
                                        f"--test-latency {s}") for s in (0, 5, 15, 30)]),
    ],
    # S3, about 8 h: E3, more agents per server, so the KV cache comes under pressure.
    "s3": [
        lane(experiment("e3_c2", f"--groups 1 --jobs 4 --concurrency 2 {ALL} {STD} {WAIT}"),
             experiment("e3_c4", f"--groups 1 --jobs 4 --concurrency 4 {ALL} {STD} {WAIT}")),
        lane(experiment("e3_c8", f"--groups 1 --jobs 8 --concurrency 8 {ALL} {STD} {WAIT}")),
    ],
    # Before the first paid session on a new platform, about 15-20 min: both GPUs start,
    # and one short job per lane runs end to end. Not a paper result.
    "smoke": [
        lane(experiment("smoke_a", f"--groups 1 --jobs 1 --concurrency 1 --policies blocking "
                                   f"--budget 16000 --max-steps 8 --test-latency 0")),
        lane(experiment("smoke_b", f"--groups 1 --jobs 1 --concurrency 1 --policies shadow "
                                   f"--budget 16000 --max-steps 8 --test-latency 0")),
    ],
    # E2 replication on a second machine (Modal, about 4-5 h): three more jobs per policy,
    # reported next to E2, not pooled with it.
    "e2rep": [
        lane(experiment("e2rep_a", f"--groups 2 --jobs 3 --concurrency 1 "
                                   f"--policies blocking,shadow {STD} {WAIT}")),
        lane(experiment("e2rep_b", f"--groups 2 --jobs 3 --concurrency 1 "
                                   f"--policies shadow_nowarm,none {STD} {WAIT}")),
    ],
    # A10G + Qwen3-14B (Modal, one GPU), a check on a stronger GPU and model; never pooled
    # with the T4 results. a10g_check: about 15 min, the model loads and one short job runs.
    "a10g_check": [
        lane(experiment("check_14b", f"--groups 1 --jobs 1 --concurrency 1 --policies blocking "
                                     f"--budget 16000 --max-steps 8 --test-latency 0")),
    ],
    # E2 with all four policies. About 5-8 h. Gate 1 with the T4 settings ran on 2 Dec in a
    # first a10g_e2 session, stopped afterwards by a network failure on the laptop
    # (results_modal/a10g_gate1/gate1_a10g_14b.txt); a10g_gate1 repeats it on its own.
    "a10g_e2": [
        lane(experiment("e2_14b", f"--groups 2 --jobs 3 --concurrency 1 {ALL} {STD} {WAIT}")),
    ],
    "a10g_gate1": [
        lane([f"python -u -m scripts.bench_warmup --model {MODEL_14B} --lengths 2000,4000,8000 "
              "--full-ratio 3 --repeats 3 | tee results/gate1_a10g_14b.txt"]),
    ],
    # Task success with the 14B model, about 2.5-3 h. In a10g_e2 every compacting job hit
    # 100 steps with about half of the 2-group repo migrated, so this set uses 1 group and
    # 200 steps, and a token budget that 200 steps cannot reach. Not an E2 repeat.
    "a10g_e2b": [
        lane(experiment("success_14b", f"--groups 1 --jobs 3 --concurrency 1 {ALL} "
                                       f"--budget 16000 --max-steps 200 "
                                       f"--max-total-tokens 3000000 {WAIT}")),
    ],
    # A10G under KV pressure, about 2-2.5 h: E3's strongest setting on a second GPU and model.
    # The A10G holds 52,736 KV tokens, so 4 agents fill it as 2 fill a T4, and 6 overfill it.
    "a10g_e3": [
        lane(*[experiment(f"e3_14b_c{c}", f"--groups 1 --jobs {c} --concurrency {c} "
                                          f"--policies blocking,shadow,shadow_nowarm {STD} {WAIT}")
               for c in (4, 6)]),
    ],
    # Three more task-success jobs per policy, the same settings as a10g_e2b. About 3 h.
    "a10g_e2c": [
        lane(experiment("success_14b_set2", f"--groups 1 --jobs 3 --concurrency 1 {ALL} "
                                            f"--budget 16000 --max-steps 200 "
                                            f"--max-total-tokens 3000000 {WAIT}")),
    ],
    # S5 (Modal, about 4-4.5 h): E3 at concurrency 4, cut off in s3, rerun whole on one
    # platform without "none" (it fails at the context limit already at concurrency 2) |
    # E5's budget sweep.
    "s5": [
        lane(experiment("e3m_c4", f"--groups 1 --jobs 4 --concurrency 4 "
                                  f"--policies blocking,shadow,shadow_nowarm {STD} {WAIT}")),
        lane(*[experiment(f"e5_{n}", f"--groups 1 --jobs 3 --concurrency 3 {PAIR} "
                                     f"--max-steps 100 {WAIT} {x}")
               for n, x in (("b8k", "--budget 8000"), ("b24k", "--budget 24000"))]),
    ],
    # S4, about 4 h: the rest of E5 (the budget sweep runs in s5), one setting changed at a
    # time, blocking against shadow.
    "s4": [
        lane(experiment("e5_llm", f"--groups 1 --jobs 3 --concurrency 3 {PAIR} "
                                  f"--max-steps 100 {WAIT} --budget 16000 --strategy llm")),
        lane(*[experiment(f"e5_{n}", f"--groups 1 --jobs 3 --concurrency 3 {PAIR} "
                                     f"--max-steps 100 {WAIT} {x}")
               for n, x in (("keep1", "--budget 16000 --keep-turns 1"),
                            ("keep4", "--budget 16000 --keep-turns 4"))]),
    ],
}


# Sessions that run on one A10G with the 14B model; every other preset runs on two T4s.
A10G = {"a10g_check", "a10g_gate1", "a10g_e2", "a10g_e2b", "a10g_e2c", "a10g_e3"}


def setup(preset: str) -> tuple[str, str, int | None]:
    """(Modal GPU spec, model, fixed KV blocks or None) for a preset."""
    return ("A10G", MODEL_14B, None) if preset in A10G else ("T4:2", MODEL, T4_BLOCKS)


def lane_env(i: int, model: str) -> dict[str, str]:
    return {**os.environ, "MIGRATEKIT_BACKEND": "vllm", "MIGRATEKIT_VLLM_MODEL": model,
            "MIGRATEKIT_VLLM_URL": f"http://localhost:{8000 + i}/v1",
            "MIGRATEKIT_RUNNER": "local"}


def _stop(proc: subprocess.Popen) -> None:
    """Stops a process started with start_new_session, and everything it started."""
    for sig, wait_s in ((signal.SIGTERM, 20), (signal.SIGKILL, 0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        time.sleep(wait_s)


def start_server(i: int, model: str, out: Path, blocks: int | None) -> subprocess.Popen:
    log = out / f"vllm_{i}.log"
    cmd = SERVE.format(model=model, port=8000 + i,
                       blocks=f" --num-gpu-blocks-override {blocks}" if blocks else "")
    proc = subprocess.Popen(f"{cmd} > {log} 2>&1", shell=True, start_new_session=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)})
    for _ in range(180):                  # up to 15 min (the first server downloads the model)
        try:
            urllib.request.urlopen(f"http://localhost:{8000 + i}/v1/models", timeout=5)
            print(f"server {i} ready on GPU {i}", flush=True)
            return proc
        except Exception:  # noqa: BLE001 - not up yet
            if proc.poll() is not None:
                break
            time.sleep(5)
    print(log.read_text(errors="replace")[-3000:])
    _stop(proc)
    raise SystemExit(f"vLLM server {i} did not start")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--model", default=None, help="default: the preset's model (see setup)")
    ap.add_argument("--hours", type=float, default=11.0,
                    help="stop every lane this long after the start (Kaggle stops at 12 h)")
    ap.add_argument("--out", default="/kaggle/working", help="logs and results.zip go here")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = ap.parse_args()
    lanes = PRESETS[args.preset]
    _, model, blocks = setup(args.preset)
    args.model = args.model or model
    print(f"model {args.model}, KV blocks {blocks or 'sized by vLLM'}")

    for i, cmds in enumerate(lanes):
        print(f"lane {i} (GPU {i}, port {8000 + i}):")
        for c in cmds:
            print("   ", c)
    if args.dry_run:
        return

    t0 = time.time()
    out = Path(args.out)
    servers = [start_server(i, args.model, out, blocks) for i in range(len(lanes))]  # in turn
    runs = []
    for i, cmds in enumerate(lanes):
        log = (out / f"lane_{i}.log").open("w", encoding="utf-8")
        # ";" and not "&&": a failed experiment must not cancel the rest of its lane.
        runs.append(subprocess.Popen("; ".join(cmds), shell=True, start_new_session=True,
                                     env=lane_env(i, args.model), stdout=log,
                                     stderr=subprocess.STDOUT))
    deadline = t0 + args.hours * 3600
    last_report = 0.0
    while any(r.poll() is None for r in runs):
        if time.time() > deadline:
            print("deadline reached: stopping the lanes still running", flush=True)
            for r in runs:
                if r.poll() is None:
                    _stop(r)
            break
        if time.time() - last_report > 600:         # a progress line every 10 minutes
            last_report = time.time()
            for i in range(len(lanes)):
                lines = (out / f"lane_{i}.log").read_text(errors="replace").splitlines()
                print(f"[{(time.time() - t0) / 3600:.1f} h] lane {i}: "
                      f"{lines[-1][:150] if lines else '(starting)'}", flush=True)
        time.sleep(30)

    for s in servers:
        _stop(s)
    results = Path("results")
    results.mkdir(exist_ok=True)
    for f in out.glob("*.log"):
        shutil.copy(f, results / f.name)
    zipped = shutil.make_archive(str(out / "results"), "zip", str(results))
    print(f"done in {(time.time() - t0) / 3600:.1f} h: {zipped}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
