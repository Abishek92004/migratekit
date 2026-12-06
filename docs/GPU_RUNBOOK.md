# GPU Runbook (Modal / Kaggle / RunPod / Vast.ai / college cluster)

> **Since 1 Dec every paper experiment runs on T4 GPUs: Kaggle, and since 3 Dec also Modal with two T4s. See [KAGGLE_PLAN.md](KAGGLE_PLAN.md).** `scripts/modal_app.py` now runs the Kaggle session presets on a two-T4 machine. The A10G presets and commands below are out of date and are kept for history only.

## Fastest path: Modal ($30 free credit a month)
Everything below (vLLM setup, presets, cost guards) is automated in `scripts/modal_app.py`.

```bash
pip install modal
modal setup                       # one-time browser login
modal run scripts/modal_app.py --preset gate1 --gpu A10G --max-hours 0.5
```

| Preset | What it runs | Suggested limit (A10G) | Approx. cost |
|---|---|---|---|
| `gate1` | Cold vs pre-warmed resume latency | 0.5 h | ~$0.70 |
| `pilot` ×2 | All 4 policies, 2 jobs each: once with Qwen3-8B-AWQ, once with `--model Qwen/Qwen3-14B-AWQ` | 1.5 h each | ~$4 |
| `e2` | One agent at a time, long repo, 3 repeats | 5 h | ~$7 |
| `e3` | Concurrency 2/4/8 with a small KV pool | 5 h | ~$7 |
| `wait` | Tool-wait sweep: test time 0/5/15/30 s, blocking vs shadow | 3 h | ~$4 |
| `e5` | Ablations (budget, LLM summary, kept turns) | 4 h | ~$6 |

- **Run them one at a time, in this order.** Stop and look at the results after `gate1` and `pilot`.
- Together that is about $29, which is right at the $30 credit. If money runs short, cut `e5` to fewer settings or run it on Kaggle.
- **Choosing the model:** after both pilots, keep whichever model actually completes migrations (success > 0 and few "stuck" jobs). Use that one model for every later preset.
- All load presets except `wait` add `--test-latency 10`, an emulated 10 s test suite (our generated repo tests in ~1.5 s). The paper must state this. The `wait` preset shows how results change with the wait length.
- **What the Kaggle T4 pilot (26 Nov) found:**
  - Gate 1 passed: cold/warm was 3.9× / 6.0× / 11.7× at 2K / 4K / 8K tokens.
  - The 8B agent looped on one failing edit and went 0/8.
  - Fixes since then: a stuck-loop guard (a note after 2 identical calls, stop at 6), an edit error that shows the closest matching lines, Qwen's recommended sampling, and the test-wait emulation.
- **What the second Kaggle T4 pilot (30 Nov, budget 8000) found:**
  - Gate 1 repeated within 5%: 11.6× at 8K tokens.
  - No job got stuck, but all 8 failed the same way under every policy: module 1 migrated, modules 2–4 untouched. Most failed edits were "'old' matched N times", because each module repeats the same lines once per model. Fix: `replace_in_file` now takes `replace_all`.
  - Only 1 of 8 ShadowCompact compactions overlapped a test run; the other 7 fell back to blocking. With budget 8000 the context sits at about 4,000 tokens after a compaction, so early compaction is only possible between about 5,000 and 8,000 tokens, a range the agent crosses in a few instant tool calls. Fix: every preset now uses budget 16000 (E5 sweeps 8000/16000/24000).
  - Blocking compaction raised the resume TTFT from about 2 s to 6.7–12.4 s. The one warmed compaction resumed in 4.5 s with 3,712 of 4,748 tokens cached.
  - No compaction: contexts reached 32K, KV usage 100%, TTFT up to 596 s, jobs 71–86 min (vs 9–16 min with compaction).
- **What the third Kaggle T4 pilot (1 Dec, budget 16000) found:**
  - Gate 1 repeated again: 11.5× at 8K tokens.
  - The budget fix worked: all 6 ShadowCompact compactions (3 warm, 3 without warm-up) overlapped a test run, with no fallback and no stall. Warm-ups took 6.6–7.3 s inside an 11.4 s test run.
  - Resume TTFT after a compaction: blocking 5.6–11.8 s (~1,150 cached), shadow 5.2–5.4 s (~3,700 cached, ~1,100 uncached, mostly the new test output).
  - Still 0/8: every agent read only module 1, ran only its test file, and stopped when it passed. Fix: a finish check (`--finish-checks 3`): when the agent stops, the harness runs the full suite and, if it fails, sends back the failing test files.
  - The work ended after about 2 h, but the version ran to Kaggle's 12 h limit because `server.terminate()` stopped only the shell, not vLLM. The output was still saved. Fix: vLLM now runs in its own process group, and the last cell kills the whole group.
- **What the fourth Kaggle pilot (2 Dec, two GPUs, 100 steps, finish check) found:** see results_kaggle/pilot.
  - The two-GPU session worked and finished in 2.9 h.
  - Resume TTFT after a compaction: blocking 9.86 ± 2.18 s (8 compactions, 28% cached), shadow without warm-up 6.98 ± 2.75 s (8, 35%), ShadowCompact 2.57 ± 1.23 s (10, 87% cached, all overlapped a test run, 0.18 s mean stall).
  - Without compaction both jobs crashed at the 32K limit after 88-101 min.
  - Still 0/8, but three jobs removed every v1 construct and one passed 81/91 tests. Most remaining failures: `@model_validator(mode="after")` on a `@classmethod`, which Pydantic 2.12+ deprecates (an error under `-W error`). Since modules import each other in a chain, one bad module also breaks the tests of every later module, and the finish check only named test files. Fixes: an explicit cheat-sheet rule with the correct form, error lines in the finish-check message, 5 finish checks instead of 3, and `none` runs last so a session deadline cuts it first.
- **What the A10G + Qwen3-14B-AWQ E2 (3 Dec, Modal, `a10g_e2`) found:** see results_modal/a10g_e2.
  - 12 jobs in 1.35 h (about $2.10). Steps take about 4 s, so 100 steps last only about 6 min.
  - Resume TTFT: blocking 0.91 ± 0.54 s (6 compactions, 49% cached), shadow without warm-up 1.50 ± 0.40 s (10, 31%), ShadowCompact 0.52 ± 0.13 s (9, 76% cached, all overlapped a test run, no stall, 21,256 warm-up prompt tokens). Blocking and ShadowCompact intervals overlap; ShadowCompact vs no warm-up does not.
  - Still 0/12. All nine compacting jobs hit the 100-step limit while still editing (38–64 edits each). They removed 23–51% of the 189 v1 constructs. Of the failed edits, 93 were "'old' matched N times": the 14B model also ignores `replace_all`. Without compaction two jobs hit the 1M-token budget and one the 32K limit.
- **What s3 (3 Dec, Kaggle, E3, both servers 39,424 KV tokens) found:** see results_kaggle/s3. It stopped at the 9.5 h deadline.
  - Concurrency 2, all four policies: resume TTFT blocking 7.09 ± 2.96 s (9 compactions, 37% cached), shadow without warm-up 12.12 ± 2.86 s (13, 28%), ShadowCompact 5.44 ± 2.19 s (17, 67% cached, 13 of 17 overlapped a test run, no stall). Medians 6.66 / 11.62 / 3.69 s. Blocking and ShadowCompact intervals overlap. Without compaction: three jobs hit the 32K limit and one timed out, after 7,500 s on average; KV reached 100%.
  - Concurrency 4: only blocking finished (resume TTFT 27.94 ± 29.84 s, median 6.49 s, KV max 99.5%). ShadowCompact got 5 compactions in before the deadline (5.54 ± 1.68 s, 76% cached); too few and too early to compare.
  - Concurrency 8: only blocking ran, 7 of 8 jobs. KV 100%, 12 preemptions, prefix hit rate 33% (92% at concurrency 2), resume TTFT 218.6 ± 51.0 s, JCT about 7.9 h. Eight agents with 10K–16K-token contexts need two to three times the KV cache a T4 has; at that point every policy is queueing.
  - Jobs that crash (context limit) used to show 0 steps and 0 tokens in the tables; the summary now counts them from the trace.
- **What s5 (3–4 Dec, Modal, two T4s, 39,424 KV tokens each) found:** see results_modal/s5. The session ended after about 4.2 h without results.zip and without a deadline message, most likely a preemption whose restart failed on the old launcher; the result files on the volume were fetched one by one (the agents' work folders were not).
  - E3 at concurrency 4, complete: resume TTFT blocking 25.66 ± 18.42 s (10 compactions, median 11.58 s, 35% cached), shadow without warm-up 12.52 ± 3.57 s (18, median 11.12 s), ShadowCompact 4.61 ± 0.88 s (27, median 4.86 s, 82% cached, 26 of 27 overlapped a test run). The ShadowCompact and blocking intervals do not overlap. TTFT p99 over all steps: 160.65 s blocking, 21.17 s ShadowCompact. Blocking reached 100% KV with 4 preemptions; the other two policies peaked at 93–94% with none. One job succeeded (shadow without warm-up), the first success on a T4.
  - E5 budget 8K: resume TTFT blocking 9.26 ± 1.46 s (31 compactions), ShadowCompact 2.90 ± 0.69 s (48, all overlapped, 88% cached).
  - E5 budget 24K: blocking finished (3 compactions, 114.43 s mean, 13.22 s median; three 24K contexts overfill the 39K cache, KV 100%). ShadowCompact was cut off after 1 of 3 jobs; incomplete.
- **What the A10G + 14B success set (3–4 Dec, Modal, `a10g_e2b`, 1 group, 200 steps) found:** see results_modal/a10g_e2b.
  - The first successful migrations: 1 of 3 jobs under every policy (4 of 12). The successes took 151–185 steps with compaction and 46 without it; the other compacting jobs hit 200 steps. Two of three no-compaction jobs hit the 32K limit.
  - Resume TTFT: blocking 1.32 ± 0.20 s (24 compactions, 42% cached), shadow without warm-up 1.11 ± 0.21 s (39), ShadowCompact 0.53 ± 0.08 s (43, all overlapped, 83% cached, 145,434 warm-up prompt tokens). The intervals do not overlap.
- **What the A10G concurrency run (5 Dec, `a10g_e3`, 52,736 KV tokens) found:** see results_modal/a10g_e3.
  - Concurrency 4: resume TTFT blocking 1.74 ± 0.27 s (16 compactions), shadow without warm-up 2.22 ± 0.46 s (24), ShadowCompact 0.74 ± 0.28 s (23, 84% cached). Intervals do not overlap.
  - Concurrency 6: resume TTFT blocking 3.82 ± 2.39 s (17), without warm-up 2.84 ± 0.59 s (31), ShadowCompact 1.08 ± 0.23 s (37, 85% cached); TTFT p99 23.49 / 4.65 / 3.12 s; TTFT summed per job 263 ± 58 / 92 ± 7 / 87 ± 8 s; JCT 1,081 ± 227 / 643 ± 91 / 718 ± 137 s. Blocking reached 99.8% KV. ShadowCompact's JCT is 34% below blocking, but the intervals just meet (854 vs 853 s); without warm-up it is clearly below blocking (upper bound 734 s); shadow without warm-up is as fast, so the JCT gain comes from compacting earlier (smaller contexts, 0.70 M vs 0.92 M prompt tokens per job), the resume gain from the warm-up.
- **What the second A10G success set (5 Dec, `a10g_e2c`) found:** see results_modal/a10g_e2c. Cut by its 3 h deadline: blocking 1/3, ShadowCompact 0/3, without warm-up 0/2, no compaction not run. Pooled with `a10g_e2b`: blocking 2/6, ShadowCompact 1/6, without warm-up 1/5, no compaction 1/3 (two of three hit the 32K limit). Too few successes to tell the policies apart. Resume TTFT repeats set 1: 1.33 / 1.18 / 0.54 s.
- The summaries now include the TTFT summed over each job (step calls only).
- **Modal spend by 5 Dec evening:** about $20.80 of the $30 limit (`modal billing report --start 2026-12-01`).
- **Modal closed on 5 Dec:** no more runs. Both volumes (migratekit-cache, migratekit-results) were deleted after the results were backed up as migratekit_results_backup_20261205.zip (3,064 files) on C: and on D: outside the repo. results_kaggle/ and results_modal/ in the repo are now the only working copy; nothing is left on Modal to fetch.
- `--max-hours` is a hard limit, so a bug can't drain the credit.
- Each run downloads `results_modal/<preset>_<gpu>_<time>.zip`.
- If a run is cut short, whatever it finished is still on the volume. Fetch it with `modal volume get migratekit-results / results_modal/`.
- The costs above are rough, at about $1.10/h for the A10G plus CPU and memory. Check modal.com/pricing and your billing page after `gate1`.
- **Every experiment in the paper must use the same GPU type and model.** Don't mix A10G and L4 results in one table.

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
  --policies none,blocking,shadow,shadow_nowarm --budget 16000 --max-steps 60 --metrics --name pilot_gpu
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
| E5 ablations | `shadow_nowarm`, `--strategy llm`, `--budget {8000,16000,24000}`, `--keep-turns {1,2,4}` |

- Use `--repeats 3` (5 if time allows) for every row.
- Copy `results/` off the pod before stopping it.
