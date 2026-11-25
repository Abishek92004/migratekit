"""Replay recorded agent traces against a vLLM server at a chosen concurrency.

  # 1. turn traces into a trajectory file (no server needed)
  python -m scripts.replay_traces extract traces/*.jsonl --out results/traj.jsonl

  # 2. replay on the GPU pod (vLLM with --enable-prefix-caching --enable-prompt-tokens-details)
  python -m scripts.replay_traces run results/traj.jsonl --model openai/gpt-oss-20b \
      --concurrency 16 --copies 4 --out results/replay_c16.jsonl
"""
import argparse
import glob
import os
import sys

from migratekit.workloads.replay import (
    Trajectory, load_trajectories, replay, save_trajectories, trajectories_from_trace,
)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("traces", nargs="+")
    ex.add_argument("--out", required=True)
    ex.add_argument("--min-calls", type=int, default=3)
    rp = sub.add_parser("run")
    rp.add_argument("trajectories")
    rp.add_argument("--model", required=True)
    rp.add_argument("--base-url", default=os.getenv("MIGRATEKIT_VLLM_URL", "http://localhost:8000/v1"))
    rp.add_argument("--concurrency", type=int, default=4)
    rp.add_argument("--copies", type=int, default=1, help="repeat each trajectory N times")
    rp.add_argument("--time-scale", type=float, default=1.0)
    rp.add_argument("--stagger-s", type=float, default=1.0)
    rp.add_argument("--max-prompt-tokens", type=int, default=None)
    rp.add_argument("--seed", type=int, default=0)
    rp.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.cmd == "extract":
        trajs = []
        for pattern in args.traces:
            for path in glob.glob(pattern):
                trajs += [t for t in trajectories_from_trace(path) if len(t.calls) >= args.min_calls]
        save_trajectories(trajs, args.out)
        calls = sum(len(t.calls) for t in trajs)
        print(f"{len(trajs)} trajectories, {calls} calls -> {args.out}")
        return

    from openai import OpenAI

    base = load_trajectories(args.trajectories)
    trajs = [Trajectory(f"{t.agent}#{c}", t.calls) for c in range(args.copies) for t in base]
    client = OpenAI(base_url=args.base_url, api_key=os.getenv("VLLM_API_KEY", "EMPTY"))
    print(f"replaying {len(trajs)} trajectories at concurrency {args.concurrency}...")
    rows = replay(trajs, client, args.model, args.concurrency, args.out, args.time_scale,
                  args.seed, args.max_prompt_tokens, args.stagger_s)
    ok = [r for r in rows if r.get("ok")]
    print(f"{len(ok)} calls ok, {sum(1 for r in rows if r.get('ok') is False)} failed -> {args.out}")


if __name__ == "__main__":
    main()
