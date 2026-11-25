# GPU Runbook (RunPod / Vast.ai / college cluster)

Everything below is ready in code. Only these steps need the GPU. Run them in order, and stop at a gate if it fails.

## 0. Pod setup (about 15 min)
- Pod: an RTX 4090 for the smoke test, an A100 80GB or H100 for the main runs. Use a PyTorch/CUDA template, and add 50 GB of disk for model weights.

```bash
git clone https://github.com/Abishek92004/migratekit && cd migratekit
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt "pydantic>=2,<3" pytest vllm
python -m pytest -q          # expect every test to pass (no Docker needed)
```

## 1. Start vLLM (one model for all runs)

```bash
vllm serve openai/gpt-oss-20b --port 8000 \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --gpu-memory-utilization 0.90 &
curl -s localhost:8000/metrics | grep -E "kv_cache_usage|prefix_cache|num_requests"
```

- **Write down the metric names you see.** `migratekit/serving/vllm_metrics.py` accepts several spellings; add yours if they differ.
- For the memory-pressure runs, restart with a lower `--gpu-memory-utilization` (for example 0.5). That gives a smaller KV pool, which is a standard way to emulate a busy server.

## 2. Gate 1: does pre-warming help? (4090, about 30 min)

```bash
python -m scripts.bench_warmup --model openai/gpt-oss-20b --lengths 4000,16000,32000
```

- **Pass:** `cold/warm` is clearly above 1 (aim for 3× or more at 16k), and `warm cached` is close to L.
- **Fail:** the warm-up isn't being reused. Check that prefix caching is on, and whether the model's chat template rewrites earlier turns. Fix this before going further.

## 3. Pilot on the GPU (4090, about 2 h)

```bash
export MIGRATEKIT_BACKEND=vllm MIGRATEKIT_VLLM_MODEL=openai/gpt-oss-20b
python -m scripts.run_load --groups 1 --jobs 4 --concurrency 4 --runner local \
  --policies none,blocking,shadow,shadow_nowarm --budget 8000 --max-steps 60 --metrics --name pilot_gpu
python -m scripts.summarize_results results/pilot_gpu
```

Check:
- `cached_tokens` is filled in, since the cache-hit column is not `-`.
- Compactions happen.
- Shadow's "stall hidden" is high.
- Success rates are sane.

## 4. Main experiments (A100/H100, about 1.5–2 days)

Repo sizes from `scripts/run_load --groups G` (4 modules × 3 models per group, checked by `python -m scripts.check_longrepo`):

| Groups | Modules | Code (tokens) | Peak agent context (estimate) | Steps needed |
|---|---|---|---|---|
| 1 | 4 | ~9.5K | ~15–20K | ~25–35 |
| 3 | 12 | ~28K | ~45–60K | ~70–90 |
| 5 | 20 | ~47K | ~75–100K | ~110–140 |

| Exp | Command (see the `--help` of each script) |
|---|---|
| E1 characterisation | `summarize_results` on all traces collected so far + `replay_traces extract` |
| E2 single agent | `run_load --groups 3 --jobs 5 --concurrency 1 --policies none,blocking,shadow,shadow_nowarm --budget 16000 --max-steps 100` |
| E3 concurrency | the same with `--jobs 32 --concurrency {4,8,16,32}`, and once more with low `--gpu-memory-utilization` |
| E3b scale via replay | `replay_traces run results/traj.jsonl --concurrency {16,32,64} --copies 4` |
| E4 success | jobs.csv success column from E2/E3 |
| E5 ablations | `shadow_nowarm`, `--strategy llm`, `--budget {8000,16000,32000}`, `--keep-turns {1,2,4}` |

- Use `--repeats 3` (5 if time allows) for every row.
- Copy `results/` off the pod before stopping it.
