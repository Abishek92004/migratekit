"""Compaction experiment: N concurrent agent jobs per policy against one model server.

Examples (from the project root):
  # pilot on Groq, Docker sandbox, 2 small jobs per policy
  python -m scripts.run_load --groups 2 --jobs 2 --concurrency 2 --policies none,shadow

  # GPU pod: vLLM on localhost, tests in plain subprocesses, KV-pressure from /metrics
  MIGRATEKIT_BACKEND=vllm MIGRATEKIT_VLLM_MODEL=openai/gpt-oss-20b \
  python -m scripts.run_load --groups 6 --jobs 16 --concurrency 16 --runner local \
      --policies none,blocking,shadow,shadow_nowarm --repeats 3 --metrics --budget 16000

Results go to results/<name>/<policy>_r<repeat>/ (jobs.csv, trace.jsonl, server.jsonl).
Summarise them with: python -m scripts.summarize_results results/<name>
"""
import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

from migratekit.agents.worker import WORKER_TASK
from migratekit.config import model_for
from migratekit.harness import client_from_env
from migratekit.repo_tools import DelayedRunner, DockerRunner, LocalRunner
from migratekit.serving.vllm_metrics import MetricsPoller
from migratekit.workloads.load import JobSpec, LoadConfig, run_load
from migratekit.workloads.longrepo import LONG_TASK, generate


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--repo", help="an existing repo to migrate")
    src.add_argument("--groups", type=int, default=2, help="generate a long repo with N groups")
    ap.add_argument("--modules", type=int, default=4, help="modules per group (generated repo)")
    ap.add_argument("--models", type=int, default=3, help="models per module (generated repo)")
    ap.add_argument("--name", default=None, help="experiment name (default: a timestamp)")
    ap.add_argument("--policies", default="none,blocking,shadow")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4, help="jobs per policy and repeat")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--stagger-s", type=float, default=2.0, help="gap between job starts")
    ap.add_argument("--budget", type=int, default=16_000, help="context budget in tokens")
    ap.add_argument("--strategy", choices=["rules", "llm"], default="rules")
    ap.add_argument("--keep-turns", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--max-total-tokens", type=int, default=1_000_000,
                    help="stop a job once its prompt and output tokens reach this")
    ap.add_argument("--runner", choices=["docker", "local"], default="docker")
    ap.add_argument("--test-latency", type=float, default=0.0,
                    help="extra seconds added to every run_tests call (emulates slower suites)")
    ap.add_argument("--metrics", action="store_true", help="poll vLLM /metrics (KV pressure)")
    ap.add_argument("--no-hints", action="store_true")
    ap.add_argument("--finish-checks", type=int, default=5,
                    help="when an agent stops, run the full suite and send it back if it "
                         "fails, at most this many times (0 = off)")
    ap.add_argument("--retries", type=int, default=6, help="LLM call attempts")
    ap.add_argument("--retry-delay", type=float, default=10.0,
                    help="first retry wait in seconds (doubles each time); 10 suits Groq")
    args = ap.parse_args()

    backend = os.getenv("MIGRATEKIT_BACKEND", "groq").lower()
    if backend == "groq" and not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY not found in .env")
    name = args.name or time.strftime("%Y%m%d_%H%M%S")
    root = Path("results") / name
    root.mkdir(parents=True, exist_ok=True)

    if args.repo:
        repo, task = Path(args.repo), WORKER_TASK
    else:
        repo, task = generate(root / "repo_v1", args.groups, args.modules, args.models), LONG_TASK

    model = os.getenv("MIGRATEKIT_VLLM_MODEL", model_for("worker")) if backend == "vllm" \
        else model_for("worker")
    base_url = os.getenv("MIGRATEKIT_VLLM_URL", "http://localhost:8000/v1")
    base_runner = LocalRunner if args.runner == "local" else DockerRunner
    runner_factory = (lambda: DelayedRunner(base_runner(), args.test_latency)) \
        if args.test_latency > 0 else base_runner
    policy_kw = {"budget_tokens": args.budget, "strategy": args.strategy,
                 "keep_last_turns": args.keep_turns}
    (root / "config.json").write_text(json.dumps(
        {**vars(args), "backend": backend, "model": model, "repo": str(repo),
         "base_url": base_url if backend == "vllm" else None, "policy_kw": policy_kw},
        indent=2), encoding="utf-8")
    print(f"experiment {name}: backend={backend} model={model} repo={repo}")

    for policy in args.policies.split(","):
        for rep in range(1, args.repeats + 1):
            out = root / f"{policy}_r{rep}"
            run_id = uuid.uuid4().hex[:8]
            specs = [JobSpec(f"{policy}_r{rep}_j{j}", policy, rep) for j in range(1, args.jobs + 1)]
            poller = MetricsPoller(base_url, out_path=out / "server.jsonl") \
                if args.metrics and backend == "vllm" else None
            cfg = LoadConfig(
                repo=repo, out_dir=out, task=task,
                client_factory=lambda: client_from_env(model),
                runner_factory=runner_factory, max_steps=args.max_steps,
                use_hints=not args.no_hints, policy_kw=policy_kw,
                pressure_fn=poller.kv_pressure if poller else None,
                retries=args.retries, retry_delay_s=args.retry_delay,
                finish_checks=args.finish_checks, max_total_tokens=args.max_total_tokens,
            )
            print(f"\n== {policy} repeat {rep}: {args.jobs} jobs, concurrency {args.concurrency} ==")
            if poller:
                poller.start()
            try:
                results = run_load(specs, cfg, args.concurrency, run_id, args.stagger_s,
                                   log=lambda m: print(m, flush=True))
            finally:
                if poller:
                    poller.stop()
            ok = sum(r.success for r in results)
            print(f"   success {ok}/{len(results)}; results in {out}")


if __name__ == "__main__":
    main()
