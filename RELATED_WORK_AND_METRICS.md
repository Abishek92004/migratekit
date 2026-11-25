# Related Work, Metrics to Beat, and Novelty

*Literature check done 11 Nov 2026. Re-check arXiv every 2 weeks.*

**How to read this file**
- Numbers are each paper's own reported results, on its own hardware and workloads, so they are **not directly comparable** with each other.
- For the 2026 papers, only the first part of each paper was read word for word. Items marked † come from a summary of the later sections, so check them in the PDF before citing.

---

## 1. Big picture: what changed

When the plan was written, the field looked open. **In 2026 the space filled up fast:**

| Our RQ | Status now | Who covered it |
|---|---|---|
| RQ1: where is cache reuse lost in agent traces | **Mostly covered** | Agentic AI Workload Characterization (IISWC 2026†), KVTether |
| RQ2: keep / offload / drop the cache during tool pauses | **Taken** | InferCept, Continuum, KVTether, CacheScout |
| RQ3: compaction vs cache invalidation | **Partly covered** | CliffCompaction, Leyline, KVTether, Beyond Compaction |
| RQ4: fork-aware layout and prefix routing | **Taken** | KVFlow, KVTether (fork), ForkKV, Preble, SGLang |
| Workload: LLM-driven library migration | **Partly covered** | PyMigBench / MigrateLib, TimeMachine-bench |

**Most important finding:**
- The Workload Characterization paper measured **cache hit rates of 84.6–99.5%**. Prefill was only **1.4–9.0% of LLM time** for single agents on 2×H100.
- So at low load, our hypothesis H1 ("much prefill is recomputed for nothing") is **false**.
- The problem appears **only under memory pressure / concurrency**: Terminal-Bench hit rate dropped from **98.85% to 16.78%** going from 15 to 20 concurrent agents, and throughput fell by up to 66%†.
- **Our paper must target that high-concurrency regime.**

---

## 2. Paper-by-paper summary

### A. Foundations (cite, do not compete)

| Paper | Venue | Idea | Headline claim |
|---|---|---|---|
| **vLLM / PagedAttention** (2309.06180) | SOSP 2023 | Paged KV memory | 2–4× throughput vs FasterTransformer/Orca |
| **SGLang / RadixAttention** (2312.07104) | NeurIPS 2024 | Radix-tree prefix reuse | Up to 6.4× throughput, 3.7× lower latency |
| **Prompt Cache** (2311.04934) | MLSys 2024 | Reusable prompt modules | TTFT 8× faster (GPU), 60× (CPU) |
| **Parrot** (2405.19888) | OSDI 2024 | App-level "semantic variables" | Up to an order of magnitude |
| **Preble** (2407.00023) | ICLR 2025 | Prefix-aware distributed routing | 1.5–14.5× avg latency, 2–10× p99 |
| **CacheBlend** (2405.16444) | EuroSys 2025 (from memory; verify) | Reuse non-prefix KV (RAG) | TTFT 2.2–3.3× faster, throughput 2.8–5× |
| **Mooncake** (2407.00079) | arXiv | KV-centric disaggregated serving | Up to +525% throughput (simulated); Kimi serves 75% more requests |
| **LMCache** (2510.09665) | arXiv | KV cache layer for vLLM | Up to 15× throughput |

### B. Agent-aware KV management (direct competitors)

**InferCept** (2402.01869, ICML 2024). *The original tool-pause paper.*
- Finding: recomputation after tool calls is 37–40% of model forwarding time.
- Method: choose discard / preserve / swap per pause, whichever wastes the least memory.
- Result: 1.6–2× higher request rate, 1.3–12× lower normalized latency.

**Continuum** (2511.02230, ICLR 2026; Berkeley, Stoica/Gonzalez).
- Method: pin the KV for a **TTL** set from the predicted tool duration, plus program-level FCFS scheduling.
- Setup: vLLM, Llama-3.1 8B/70B, SWE-bench and BFCL.
- Result: lower job completion time; gains grow with turn count. Code is public (vllm-continuum).

**Autellix** (2502.13965; Berkeley/DeepMind).
- Method: program-level schedulers (PLAS, ATLAS) plus locality-aware load balancing.
- Result: 4–15× program throughput at equal latency vs vLLM.

**KVFlow** (2507.07400, NeurIPS 2025; UCSD/AWS).
- Method: agent step graph, "steps-to-execution" eviction, CPU→GPU prefetch.
- Result: up to 1.83× (single workflow) and 2.19× (concurrent) vs SGLang HiCache.

**CacheScout** (2608.14624, Jul 2026; UCSC/UW/UChicago).
- Method: learns agent transitions (Markov model), survival-probability eviction, anchor prefetch. Sits between the framework and vLLM+LMCache, with no engine changes.
- Setup: Llama-3.1-8B on RTX PRO 6000, Qwen3-235B on H200. GSM8K, MT-Bench, GAIA, SWE-bench.
- Result vs vLLM/Continuum: **hit rate +10–18 pp, TTFT −18–45%, per-turn latency −29–38%, throughput +57%**.
- Gap: **no compaction handling**.

**KVTether** (2609.39819, 30 Sep 2026). *Closest overall competitor.*
- Method: semantic primitives (message edit, fork, lifetime) let the harness tell the KV engine which KV is dead or idle. Reclaims dead KV first, then MRU on idle KV.
- Explicitly covers **tool waits, compaction ("ends reuse"), and sub-agent forks**.
- Setup: 12× GB200, SGLang + LMCache + Mooncake†, GLM-4.7†. Production coding traces (Agent-X, Agent-G, Codex on TerminalBench).
- Findings: "zombie" KV reaches up to 36.3% of cache capacity; 71–95% of LRU evictions go the wrong way.
- Result: **latency −26.3% vs LMCache, −17.4% vs MORI; task cost −40.0% / −33.2%**.
- Gaps†: tool waits are simulated; it **reacts** to compaction but **does not decide when to compact**; no multi-agent beyond forks.

### C. Compaction and the cache

**CliffCompaction** (2609.26779, 22 Sep 2026; CMU, Dettmers).
- Method: rule-based, **append-only** compaction. Context grows untouched until a budget is hit, then it drops large tool outputs and keeps the system prompt, first message and last K turns. Designed so the cache stays valid between compactions.
- Setup: API prompt caching (Kimi K2.6, GLM 5.1); one self-hosted vLLM run on an RTX PRO 6000†. SWE-bench Verified, Terminal-Bench 2.0/2.1, KernelBench.
- Results:
  - **cost −50%**, **cache-read cost −90%**
  - Terminal-Bench 61.42% (16K budget) vs 59.16% full context
  - SWE-bench Verified 71.87% vs 73.87%
  - wall-clock −23% / −34%†
  - hit rate 86–98% (Kimi)†
- Gaps: single agent; mostly **API cost** rather than serving-side memory; no tool-pause or concurrency modelling.

**Leyline** (2606.01065, May 2026; FAU Erlangen).
- Method: KV "directives" to **splice** (edit in place) a span of KV without re-prefilling the rest. About a 200-line SGLang patch.
- Result: replay hit rate 49.6% → 60.8% (+11.2 pp); e2e latency −241 ms at C=8; solve rate 31.2% → 45.5%†.
- Gaps: one model, the rotation kernel is MLA-specific, single agent.

**Beyond Compaction / CWL** (2606.11213, May 2026).
- Method: the agent tags episodes; a deterministic graduated eviction replaces summarization.
- Result: accuracy about equal to baseline; cost "up to 3×" lower† but wall-clock up to 2× higher†.
- Only qualitative KV analysis; single agent.

**CommitKV** (2608.07855, Aug 2026; Xiamen/WeChat).
- Method: KV **compression** (token dropping) aware of tool-call "commit" points.
- Result: +22.24 pp accuracy vs the best compressed baseline, 5× peak memory saving, 5.62× speedup.
- This is a different axis (lossy KV compression, not reuse). Cite it, but don't compete with it.

### D. Characterisation

**Agentic AI Workload Characterization** (2605.26297, IISWC 2026†; UIUC/Intel).
- Setup: Claude Code-style agents on SWE-bench Pro, Terminal-Bench 2.0, GAIA and others. vLLM 0.20, 2×H100, OpenTelemetry.
- Findings: hit rate 84.6–99.5%; decode is 91–98.6% of LLM time; LLM is 71–98% of runtime, tools 2–29%; failed runs carry up to 1.8× the context; thrashing beyond 15 concurrent agents†.
- **Traces released on figshare (CC BY 4.0)†**. We could reuse them.
- Stated gap†: **excludes dynamic compaction**.

### E. Software-engineering side (our workload)

**PyMigBench + "Using LLMs for Library Migration"** (2504.13272).
- 321 real Python library migrations. GPT-4o is fully correct on 57%; the MigrateLib tool reaches 32% complete correctness.
- Not agentic, not multi-agent.

**TimeMachine-bench** (2601.22597, Jan 2026).
- Agentic benchmark built from repos whose tests break after dependency updates. Fully automated, 11 models evaluated.
- **Very close to MigrateKit's workload.** Use it as a benchmark source instead of hand-picking repos.

---

## 2b. Added after the second check (11 Nov): closest to our final idea

**Parallel Context Compaction** (2605.23296, May 2026; Penn State, Kandemir/Das).
- Method: splits compaction into parallel block summaries on vLLM with a prefix-cache-friendly layout.
- Still **blocking**: the agent waits for all workers. No tool-wait overlap, no KV warm-up, single agent.
- Setup: H100, Llama-3.1-8B up to gpt-oss-120B, on HotpotQA and LoCoMo.
- Results: compaction is **51–62% of E2E time** at a 16k threshold; compaction throughput up to 3.48×; E2E gain 0.78–1.44× (some configurations are slower).
- Penn State names tool waits as a natural compaction trigger, so **scoop risk is high**.

**PASTE** (2603.18897, Jun 2026; SJTU/MSR/HKUST).
- Method: speculatively runs predicted tool calls and co-schedules the LLM and tools.
- Finding: tools are 45–57% of E2E latency.
- Result: **−43.5% task completion time**, 1.8× lower tool latency. Uses vLLM on A100s, with SWE-bench among the workloads.
- No compaction.

**AgentKV** (2609.14872, Sep 2026; Imperial).
- Method: phase-aware (think/act/tool) KV eviction and page compaction in SGLang.
- Result: +5.5 points vs R-KV, up to 1.80× throughput.
- This is lossy KV compression, a different axis.

**Final novelty chosen (see PROJECT_STATUS.md):** *ShadowCompact.*
- Compact **during long tool waits**, **pre-warm** the compacted context's KV, and trigger on **server KV pressure** across concurrent agents.
- None of the papers found combine these three. Verify again before submission.

## 3. What is still open (first analysis, superseded by 2b)

None of the papers above does all of the following at once:
1. **The agent decides *when* to compact using serving-side signals.** CliffCompaction compacts at a fixed budget and ignores the server. KVTether cleans up *after* compaction but doesn't choose its timing. Workload-Char excludes compaction.
2. **Compaction as a fix for thrashing under multi-agent concurrency.** Workload-Char shows hit rate collapsing from 98.85% to 16.78% past 15 agents. Nobody has tested whether well-timed compaction (smaller live KV, compacted during long `run_tests` waits) prevents that collapse.
3. **A multi-agent, test-verified migration workload** (planner plus parallel workers sharing a repo prefix), where success is objective and tampering is checked.

**Proposed core contribution (narrow and defensible):**

> **Pressure-aware compaction for concurrent coding agents.**
> - Each agent compacts **when the serving engine reports KV-memory pressure, and preferably during a long tool wait**, when its KV would be lost anyway.
> - Compaction is append-only, so the shared prefix (system prompt, tool list, repo summary) is never invalidated.
> - We show that this delays or removes the thrashing cliff at high concurrency, while keeping test-verified migration success.

**Honest rating:**
- Narrow and real, but **close to KVTether and CliffCompaction**. A reviewer could call it "CliffCompaction + KVTether's signal".
- It only survives if the high-concurrency result is strong, which **needs a real GPU** (an H100/A100 for 1–2 days).
- Q1 in one month: **unlikely**. arXiv plus a submission is achievable.

**Safer alternative (software-engineering venue, needs little GPU):**
> *"Multi-agent, test-verified library migration: success, failure modes, and cost/cache efficiency."*
- Run MigrateKit on a TimeMachine-bench / PyMigBench subset.
- Compare single-agent vs planner + parallel workers, and no compaction vs fixed (CliffCompaction-style) vs pressure-aware compaction.
- Report success, test-tampering attempts, failure taxonomy, tokens, $ and cache hit rate.
- Fits SE journals such as *Journal of Systems and Software*, *Empirical Software Engineering* or *Information and Software Technology*. **Check their quartile on SJR/JCR yourself.**
- Much less overlap with the 2026 systems papers.

---

## 4. Metrics to beat (targets)

### If systems paper (pressure-aware compaction)

| Metric | Baseline(s) | Reference number from prior work | Our target |
|---|---|---|---|
| Prefix-cache hit rate at high concurrency (≥20 agents) | vLLM LRU | Workload-Char: falls to **16.78%** at 20 agents† | Stay **≥ 70%** at 20–32 agents |
| Hit-rate gain vs vLLM | vLLM, Continuum-TTL | CacheScout **+10–18 pp**; Leyline **+11.2 pp** | **≥ +15 pp** under pressure |
| End-to-end latency / job completion time | vLLM, LMCache, Continuum | KVTether **−26.3%**; CacheScout per-turn **−29–38%** | **≥ 25%** lower JCT at ≥ 16 agents |
| TTFT (p50/p99) | vLLM | CacheScout **−18–45%** | ≥ 20% lower p99 |
| Cost / GPU-seconds per solved task | fixed-budget compaction | CliffCompaction **−50%**; KVTether **−40%** | ≥ 20% fewer GPU-s than CliffCompaction-style at equal success |
| Throughput (tasks/hour) | vLLM | CacheScout **+57%**; Autellix 4–15× (different axis) | ≥ +30% at ≥ 16 agents |
| Task success (tests pass, no tampering) | full context | CliffCompaction: −2 pp on SWE-bench Verified | Within **±2 pp** of full context |
| Simulator error vs real vLLM | — | — | < 10% (max 15%) |

### If SE paper (multi-agent migration study)

| Metric | Reference | Our target |
|---|---|---|
| Fully correct migrations | MigrateLib 32%, GPT-4o 57% (PyMigBench, non-agentic) | Beat 57% on a comparable subset with an agent + tests |
| Success on dependency-update tasks | TimeMachine-bench published agent baselines (read their tables) | Beat their best open-model baseline |
| Multi-agent vs single-agent | (none in prior work) | Show the gain or loss in success, time and $ |
| Test-tampering / guardrail violations | (rarely reported) | Report the rate; show 0 slip through the referee |
| Cost per solved migration, cache hit rate | CliffCompaction-style compaction | ≥ 20% cheaper at equal success |

**Experiment rules for both:**
- 5 seeds, 95% confidence intervals, and the same model across policies.
- Report the hardware.
- Release the code and traces.

---

## 5. Recommendation and decision needed

1. **Talk to your advisor this week** and pick a track. The systems track needs a GPU and has higher risk. The SE track has lower risk and is a better fit for one month.
2. Either way, **reuse existing benchmarks** (TimeMachine-bench / PyMigBench, and possibly Workload-Char's released traces) instead of building repos from scratch. That saves about a week.
3. Read these in full first: **KVTether, CliffCompaction, Workload Characterization, TimeMachine-bench.** They are the papers reviewers will compare you against.

## Sources

- InferCept: https://arxiv.org/abs/2402.01869
- Continuum: https://arxiv.org/abs/2511.02230
- Autellix: https://arxiv.org/abs/2502.13965
- KVFlow: https://arxiv.org/abs/2507.07400
- CacheScout: https://arxiv.org/abs/2608.14624
- KVTether: https://arxiv.org/abs/2609.39819
- CliffCompaction: https://arxiv.org/abs/2609.26779
- Leyline: https://arxiv.org/abs/2606.01065
- Beyond Compaction: https://arxiv.org/abs/2606.11213
- CommitKV: https://arxiv.org/abs/2608.07855
- Agentic AI Workload Characterization: https://arxiv.org/abs/2605.26297
- ForkKV: https://arxiv.org/abs/2604.06370
- vLLM: https://arxiv.org/abs/2309.06180
- SGLang: https://arxiv.org/abs/2312.07104
- Prompt Cache: https://arxiv.org/abs/2311.04934
- Parrot: https://arxiv.org/abs/2405.19888
- Preble: https://arxiv.org/abs/2407.00023
- CacheBlend: https://arxiv.org/abs/2405.16444
- Mooncake: https://arxiv.org/abs/2407.00079
- LMCache: https://arxiv.org/abs/2510.09665
- Using LLMs for Library Migration (PyMigBench): https://arxiv.org/abs/2504.13272
- TimeMachine-bench: https://arxiv.org/abs/2601.22597
