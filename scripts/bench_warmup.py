"""Gate 1 microbenchmark: does pre-warming a compacted context cut resume latency?

For each compacted-context length L it measures the time to first token (TTFT) of
the call that resumes an agent after a tool returns (prompt = context + a tool
result of S tokens):

  cold   the compacted context was never sent (blocking compaction: full prefill)
  warm   the context was pre-filled with a 1-token request during the "tool wait"
  full   no compaction: the longer uncompacted context is already cached

Run on the GPU pod against vLLM started with prefix caching on:
    python -m scripts.bench_warmup --model openai/gpt-oss-20b --lengths 4000,16000,32000

Gate 1 passes if warm TTFT is clearly below cold TTFT (for example 3x at 16k).
"""
import argparse
import os
import random
import statistics
import sys
import time

from migratekit.workloads.replay import TOKEN_HIGH, TOKEN_LOW, _send


def tokens(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(TOKEN_LOW, TOKEN_HIGH) for _ in range(n)]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.getenv("MIGRATEKIT_VLLM_URL", "http://localhost:8000/v1"))
    ap.add_argument("--lengths", default="4000,16000,32000", help="compacted context lengths")
    ap.add_argument("--full-ratio", type=float, default=3.0, help="uncompacted / compacted length")
    ap.add_argument("--suffix", type=int, default=400, help="tokens in the tool result")
    ap.add_argument("--wait-s", type=float, default=2.0, help="simulated tool wait")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key=os.getenv("VLLM_API_KEY", "EMPTY"))
    print(f"{'L':>7} {'cold TTFT':>10} {'warm TTFT':>10} {'full TTFT':>10} {'cold/warm':>10} {'warm cached':>12}",
          flush=True)
    for L in [int(x) for x in args.lengths.split(",")]:
        cold, warm, full, cached = [], [], [], []
        for r in range(args.repeats):
            rng = random.Random(f"{L}/{r}")            # fresh tokens: nothing cached yet
            ctx, suffix = tokens(rng, L), tokens(rng, args.suffix)
            long_ctx = tokens(rng, int(L * args.full_ratio))

            cold.append(_send(client, args.model, ctx + suffix, 1)["ttft_s"])

            ctx2 = tokens(rng, L)
            t0 = time.time()
            _send(client, args.model, ctx2, 1)          # the pre-fill during the tool wait
            time.sleep(max(0.0, args.wait_s - (time.time() - t0)))
            w = _send(client, args.model, ctx2 + suffix, 1)
            warm.append(w["ttft_s"])
            cached.append(w["cached_tokens"])

            _send(client, args.model, long_ctx, 1)      # earlier turn cached it
            time.sleep(args.wait_s)
            full.append(_send(client, args.model, long_ctx + suffix, 1)["ttft_s"])
        c, w, f = statistics.median(cold), statistics.median(warm), statistics.median(full)
        cache = statistics.median(x for x in cached if x is not None) if any(
            x is not None for x in cached) else float("nan")
        print(f"{L:>7} {c:>10.3f} {w:>10.3f} {f:>10.3f} {c / w:>10.1f} {cache:>12.0f}", flush=True)


if __name__ == "__main__":
    main()
