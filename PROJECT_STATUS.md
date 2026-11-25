# MigrateKit: Project Status and One-Month Plan

*Snapshot: 11 Nov 2026 (revised). Deadline: about 11 Dec 2026.*
*Related work, competitor numbers and sources: [RELATED_WORK_AND_METRICS.md](RELATED_WORK_AND_METRICS.md)*

## 1. What the paper is

**The paper is about KV-cache management for LLM agents. MigrateKit is only the testbed** that produces real agent workloads with an objective success check (tests pass).

**Working title:** *"Compacting in the Shadows: Hiding Context-Compaction Cost Behind Tool Waits in Concurrent Agent Serving"*

**The problem in plain words**
- Long-running agents must **compact** (shrink) their history when it gets too long.
- Today, compaction **blocks** the agent: it stops, summarises, then the GPU must **re-prefill the whole new context**, because every cached token after the edit is now useless. The Penn State paper measured compaction at **51–62% of end-to-end time**.
- With many agents on one GPU, long contexts also fill the KV memory, and the cache **thrashes**. The UIUC study saw hit rate fall from **98.85% to 16.78%** going from 15 to 20 agents.

**Our idea (ShadowCompact)**
1. When an agent starts a **long tool call** (for example `run_tests`, which takes 10–60 s), decide whether to compact **now**.
2. If yes, build the compacted context **during the wait**. Keep it append-only, so the system prompt and tool list stay cached.
3. **Pre-warm** its KV cache with a 1-token request, so that when the tool returns, only the tool-result tokens need prefill.
4. The old, long context becomes dead KV, which **frees memory for other agents**.
5. Each decision uses (a) the predicted tool duration and (b) the server's KV-memory pressure, read from vLLM `/metrics`.

**What is new compared with prior work**

| Paper | What it does | What it lacks |
|---|---|---|
| CliffCompaction | Cache-aware compaction | Blocking, single agent, API cost only |
| Parallel Context Compaction | Faster compaction | Still blocking, no tool-wait overlap, no warm-up, no concurrency |
| Continuum | Keeps the KV alive during tool waits (TTL) | No compaction |
| KVTether | Cleans up dead KV after compaction | Doesn't decide when to compact or hide the cost |
| PASTE | Overlaps tool execution with the LLM | No compaction |

> ⚠️ **Scoop risk:** Penn State names asynchronous compaction during tool waits as a natural next step. **Post to arXiv as early as possible.**

## 2. Research questions and hypotheses
- **RQ1 (characterisation):** How much time and cache does compaction cost? How many tool waits are long enough to hide it? Uses our traces plus the UIUC released traces.
- **RQ2:** Does compacting during waits plus pre-warming remove compaction from the critical path?
  - **H:** At least 80% of the compaction stall is hidden.
- **RQ3:** Under concurrency and memory pressure, does pressure-triggered compaction prevent cache thrashing?
  - **H:** Hit rate stays at or above 70% where vLLM collapses, and job completion time is at least 25% lower.
- **RQ4:** Is task success preserved?
  - **H:** Within ±2 percentage points of no compaction.

## 3. Phases

| # | Phase | Status | Done |
|---|---|---|---|
| P1 | Trace schema | ✅ Done | 100% |
| P2 | Agent harness (Groq client) | ✅ Done | 100% |
| P3 | Sandbox, guarded tools, MCP servers | ✅ Done (one Docker re-run left) | 95% |
| P4 | Agents on the testbed: single worker, plus planner + parallel workers + integrator | ✅ Done; demo SUCCESS (11 Nov) | 100% |
| P5 | vLLM backend + metrics collection | ✅ Code done; needs a GPU run to confirm | 90% |
| P6 | ShadowCompact: background compaction, policies, warm-up, pressure signal | ✅ Code done and unit-tested | 90% |
| P7 | Workloads: long-repo generator, load generator, trace replay, analysis | ✅ Code done and unit-tested | 90% |
| P8 | GPU experiments E1–E5 (see docs/GPU_RUNBOOK.md) | ⬜ Needs GPU | 0% |
| P9 | Writing, arXiv, submission | ⬜ | 0% |
| R | Literature review | ✅ Mostly done (see related-work file) | 80% |

**Overall (updated 11 Nov, evening):**
- Everything before the GPU is built: 43 tests pass.
- Testbed: about 90%. Paper: about 35%.
- What's left: the GPU runs (P8) and writing (P9).

**Where each K item lives**

| Item | Files |
|---|---|
| K1 | `harness/openai_compat.py` (VLLMClient, streaming TTFT, cached_tokens, client_from_env), `serving/vllm_metrics.py` |
| K2–K6 | `harness/compaction.py`, `harness/loop.py` |
| K7 | `workloads/load.py`, `scripts/run_load.py`, `workloads/replay.py`, `scripts/replay_traces.py` |
| K8 | `workloads/longrepo.py` |
| K9 | `analysis/summarize.py`, `scripts/summarize_results.py` |
| Gate 1 | `scripts/bench_warmup.py` |
| Pod tests without Docker | `LocalRunner` (`MIGRATEKIT_RUNNER=local`) |
| Multi-agent demo | `orchestrator.py`, `agents/planner.py`, `agents/integrator.py`, `repo_map.py`, `scripts/demo_team.py`, `samples/pydantic_v1_shop/` |

## 4. Code changes to make

| # | Change | Where |
|---|---|---|
| K1 | **vLLM backend:** point the OpenAI-compatible client at a vLLM `base_url`. Log `cached_tokens` per call (start vLLM with `--enable-prompt-tokens-details`). Poll `/metrics` for KV usage and prefix-hit rate. | `harness/openai_compat.py`, new `serving/vllm_metrics.py` |
| K2 | **Non-blocking tools:** run each tool in a thread so the loop can do other work during the wait. | `harness/loop.py` |
| K3 | **Compaction module** with policies `none`, `blocking_fixed` (CliffCompaction-style baseline), `shadow` (ours) and `shadow_no_warmup` (ablation). Append-only layout. Log a `compaction` event (tokens before/after, stall seconds, overlapped yes/no). | new `harness/compaction.py`, `tracing/schema.py` |
| K4 | **Warm-up:** after compacting, send the new context with `max_tokens=1` so vLLM caches it. | `harness/compaction.py` |
| K5 | **Tool-duration predictor:** a running mean per tool name (for example run_tests is long, read_file is short). | `harness/compaction.py` |
| K6 | **Pressure trigger:** compact when KV usage exceeds a threshold, or when the context exceeds its budget. | `serving/vllm_metrics.py` |
| K7 | **Load generator:** run N agent jobs at once against one vLLM server (N = 1/4/8/16/32). Also a trace replayer for the UIUC released traces (synthetic tokens with the same structure). | `scripts/run_load.py`, `analysis/replay.py` |
| K8 | **Testbed tasks:** a generic worker prompt and 10–20 tasks with real tests (Pydantic repos and/or a TimeMachine-bench subset). Long tasks matter, because compaction only happens in long runs. | `agents/worker.py`, `benchmarks/` |
| K9 | **Analysis scripts:** job completion time, critical-path stall, hit rate, p50/p99 TTFT, throughput, success, with 95% CIs. | `analysis/` |

**Dropped:** RAG, OpenTelemetry/dashboard, git MCP server, prefix router, cache simulator, RL.
- The planner/integrator team was built anyway, for the demo (11 Nov). The experiments use single-agent jobs run concurrently, which give enough load.
- Real GPU measurements replace the simulator.

**Setup decision to make (week 1):** rented GPU pods usually **can't run Docker inside them**, so choose one:
- (a) Run the agents and Docker sandboxes on your laptop, with vLLM on the pod over the network. Simple, but 32 sandboxes may be too many for a laptop.
- (b) Run tests on the pod in a plain venv per task. Recommended: the repos are trusted, and the sandbox matters less for experiments.

## 5. GPU needs

| When | What | GPU | Cost (approx.) |
|---|---|---|---|
| Week 1 | Smoke test: vLLM + prefix caching + `/metrics` + warm-up microbenchmark | RTX 4090, 2–3 h | ~$2 |
| Week 2 | Pilots of all policies, small concurrency | RTX 4090, ~10 h | ~$5–7 |
| Week 3 | Main experiments E2–E5, 3–5 seeds | A100/H100 80GB, ~40–60 h | ~$60–120 |

- Use **one open model with good tool calling** for every run (for example gpt-oss-20b or Qwen3-14B); pick it during the smoke test.
- Use vLLM's `gpu_memory_utilization` to set the memory budget for the pressure experiments.

## 6. Experiments and metrics to beat

| Exp | What | Baselines | Metric → target (reference from prior work) |
|---|---|---|---|
| E1 | Characterisation: compaction cost, tool-wait lengths, cache lost | — | Share of waits long enough to hide compaction |
| E2 | Single agent: blocking vs shadow compaction | `blocking_fixed`, naive summarisation | Critical-path stall hidden ≥ 80% (Penn State: compaction = 51–62% of E2E; their best E2E gain about 1.44×) |
| E3 | Concurrency 1–32 under a memory cap | vLLM LRU (no compaction), `blocking_fixed`, Continuum TTL (public code) | Hit rate ≥ 70% (vLLM ~17% at 20 agents); JCT ≥ 25% lower (KVTether −26.3%); p99 TTFT ≥ 20% lower (CacheScout −18–45%) |
| E4 | Task success on testbed tasks | No compaction | Within ±2 pp (CliffCompaction −2 pp) |
| E5 | Ablations and sensitivity: no warm-up, no pressure trigger, tool-latency scale, memory budget | — | Each component's contribution |

Use 3–5 seeds, 95% CIs, the same model and the same hardware for every policy, and release the code and traces.

## 7. Four-week schedule

**Week 1 (11–17 Nov): testbed works, and the smoke test checks that the idea works at all**
- [ ] Docker on: `python -m pytest -q`, then `python -m scripts.check_step3b`, then commit.
- [ ] `python -m scripts.run_step4` until SUCCESS (on Groq).
- [ ] K1 (vLLM backend). Rent a 4090 for 2–3 h: start vLLM, run one agent, confirm `cached_tokens` and `/metrics` work.
- [ ] **Microbenchmark (Gate 1):** time-to-first-token after a tool returns, with a pre-warmed compacted context vs a cold one. If pre-warming doesn't cut it clearly, rethink before going further.
- [ ] Read Parallel Context Compaction, CliffCompaction, Continuum and KVTether in full. **Meet the advisor.**
- [ ] Decide Docker-on-laptop vs venv-on-pod.

**Week 2 (18–24 Nov): build ShadowCompact and the workloads**
- [ ] K2–K6 (async tools, compaction policies, warm-up, predictor, pressure trigger).
- [ ] K8: 10–20 long-running tasks. K7: load generator; download the UIUC traces.
- [ ] Pilot runs on the 4090. **Gate 2:** all policies run end to end at 4 concurrent agents.
- [ ] Start writing Background and Related Work.

**Week 3 (25 Nov–1 Dec): main experiments**
- [ ] Rent an A100/H100 for 2 days and run E1–E5.
- [ ] K9 analysis: tables and plots with CIs.

**Week 4 (2–11 Dec): write and submit**
- [ ] Introduction, Design, Implementation, Evaluation, Related Work, Limitations.
- [ ] Release code + traces, **post to arXiv first**, then submit.
- [ ] Choose the venue with your advisor: IEEE TPDS, FGCS, JSA, or a systems workshop/conference.

**Fallback if Gate 1 fails** (pre-warming doesn't help): publish E1 (characterisation of compaction cost) plus a blocking-vs-pressure-triggered compaction study. That's weaker, but still a paper.

## 8. Biggest risks

| Risk | Mitigation |
|---|---|
| Penn State publishes asynchronous compaction first | Gate 1 in week 1; arXiv by early December |
| vLLM has no way to say "free this old KV" | Unused blocks are evicted by LRU anyway; measure it. A small vLLM patch or a KVTether-style hint is optional |
| Testbed tasks too short to need compaction | Pick long tasks; lower the context budget (for example 16K) |
| Open model too weak at tool use on vLLM | Choose the model in the week-1 smoke test |
| No money or time for the A100 | 4090 results with a smaller model, framed as a limitation |

## 9. Housekeeping
- [ ] Confirm the leaked Groq key is revoked.
- [ ] `git rm --cached migratekit/samples/pydantic_v1_demo/pytest.ini` (stray copy).
- [ ] Commit the `repo_tools.py` engine check, `agents/worker.py` and `scripts/run_step4.py`.
