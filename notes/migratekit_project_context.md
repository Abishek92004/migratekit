# MigrateKit: Complete Project Context

*Snapshot of everything decided and built so far (as of 25 Oct 2026). Use this as the single source of truth when resuming work or starting a fresh chat.*

---

## 1. Project goals

### 1.1 Two deliverables from one build
- **Project (resume):** an open-source multi-agent platform called **MigrateKit** that migrates Python repos across library upgrades (first: Pydantic v1 to v2), verifies every change with the repo's own tests, and logs detailed traces of every model and tool call.
- **Paper (Q1-targeted journal):** a systems study of how agent behaviour (tool-call pauses, context compaction, parallel forks, shared prefixes) interacts with **KV-cache reuse** in LLM serving, plus a policy that reduces latency and cost without hurting task success.
- **Governing rule:** every feature is built either because it makes the project strong or because the experiments need it. Nothing else.
- **Honest expectation:** Q1 acceptance cannot be guaranteed and journal review takes months. What the plan guarantees is a submission-ready, reproducible paper with real-system validation, an arXiv preprint, and a public repo.

### 1.2 The project must cover (learning goals)
MCP, embeddings and RAG, memory and context storage, a custom agent harness, multi-agent orchestration, skills, human-in-the-loop, guardrails, data validation, hallucination control, evals, observability (OpenTelemetry), security (sandboxing, prompt injection), and LLM serving internals (KV cache, prefix caching, batching).

### 1.3 Personal context
- Student in the 9th semester, based in Chennai, India. Goal: go abroad for further study, so the paper plus a strong public project matter.
- Windows 10 Pro 22H2 (build 19045). **No GPU.** Project root: `D:\9th_semester\migratekit`. GitHub: `Abishek92004/migratekit` (branch `main`).
- Wants step-by-step work: explain each step in simple terms, then build it.

---

## 2. How the project was chosen (decisions and rejected options)

| Option | Outcome |
|---|---|
| Incident-response "AI on-call" agent | Offered first, not chosen |
| Codebase migration agent | **Chosen** (objective verification via tests, long runs, parallel workers) |
| Self-improving agent platform, computer-use QA agent, multi-agent data analyst | Offered as alternatives, not chosen |
| REA (Reverse Engineer Anything, viral GitHub repo) | Studied for MCP design inspiration only; deliberately **not** used (it targets compiled binaries, has legal/takedown issues, and would add scope) |
| RL | Not in the plan. Optional extension: learned retention/compaction policy trained in the simulator, weeks 9-12, only if the simulator reaches its accuracy gate |
| Critic agent | **Removed** by the user. Gaps are covered by plain-code checks (no test edits, leftover-old-call search, syntax check) |
| Optional 4th agent | A **test agent** (writes characterization tests for weakly tested files). Add only after the core works, keep only if it measurably helps |

### Agent set (final)
- **Planner:** analyzes the repo, builds a dependency graph, orders tasks (leaf modules first).
- **Workers (parallel):** each in its own git worktree and Docker sandbox; rewrite files, run tests, fix errors.
- **Integrator:** merges worker results, runs the full suite, opens PRs.
- **Orchestrator:** ordinary code, not an LLM. Holds the task list, starts agents, tracks cost, saves checkpoints.

### Workloads for the paper
- **A:** library-upgrade migrations (Pydantic v1 to v2 first; SQLAlchemy 1.4 to 2.0 as a second family if time allows), 5-8 public repos with solid tests.
- **B:** a SWE-bench Lite subset (familiar benchmark, different tool-call profile).
- **C (optional):** research/RAG agent with search.

---

## 3. The research paper

### 3.1 Working title
*KV-Cache-Aware Context Management for Multi-Agent LLM Systems.*

### 3.2 Why agents break serving assumptions
Long shared prefixes; pauses for tool calls (cache evicted then recomputed); context compaction rewrites the prefix and destroys reuse; fan-out/fan-in of parallel sub-agents; steadily growing contexts.

### 3.3 Research questions
- **RQ1 (characterization):** how much prefill is repeated, and where is cache reuse lost?
- **RQ2 (retention):** can predicting tool latency and choosing keep-on-GPU / offload-to-CPU / drop beat default eviction?
- **RQ3 (compaction):** when does compaction cost more in cache invalidation than it saves in tokens?
- **RQ4 (sharing and scheduling):** fork-aware prompt layout and prefix-aware routing under concurrency.
- **RQ5 (quality guard):** do the gains preserve task success?

### 3.4 Hypotheses
- H1: a large share of prefill is recomputed unnecessarily by default.
- H2: tool-latency-aware retention beats fixed eviction and fixed TTL.
- H3: compaction at cache-friendly boundaries beats naive whole-history summarization.
- H4: canonical prompt layout plus co-location improves throughput.

### 3.5 Baselines and proposed policies
- **Baselines:** B0 default engine (prefix caching, LRU), B1 caching off, B2 fixed TTL, B3 always-retain (upper bound), B4 best reproducible published agent-aware scheme.
- **P1** retention/offload with a latency predictor (log-normal per tool, then gradient boosting); **P2** compaction cost model; **P3** canonical prompt layout (stable content first, volatile last); **P4** prefix-aware routing.
- Implement policies in the scheduler/router layer, **not** by rewriting vLLM internals.

### 3.6 Experiments
E1 characterization; E2 retention vs baselines; E3 compaction (latency and task success); E4 concurrency 1/4/16/64; E5 ablations; E6 sensitivity (tool latency, memory pressure, model size, context length); E7 simulator fidelity (target under 10% error, fallback trigger at 15%).
Rigor: at least 5 seeds, confidence intervals, non-parametric tests, everything released.

### 3.7 Related work to verify on arXiv (week 1, then monthly)
vLLM (PagedAttention), SGLang (RadixAttention), Mooncake, LMCache, CacheBlend, Prompt Cache, Parrot, Preble, InferCept, Autellix. **Re-check for scooping every month.** The novelty claim lives in the gap column of the related-work table.

### 3.8 Venues
Candidates to verify for scope and current quartile on Scimago/JCR with the advisor: IEEE TPDS, IEEE Transactions on Cloud Computing, Future Generation Computer Systems, Journal of Systems Architecture. Post to arXiv at submission.

### 3.9 Fallback papers if serving validation fails (no GPU needed)
Memory/context strategies for long-horizon agents; parallelism vs coordination (1 to N workers); verification design; agent failure taxonomy; MCP prompt-injection defenses.

---

## 4. Evidence strategy: three phases

1. **Phase 1, real traces (no GPU):** run the platform on workloads A and B with hosted models (Groq) and log everything.
2. **Phase 2, simulator:** trace-driven discrete-event simulator replays traces under each policy on a laptop.
3. **Phase 3, real GPU validation:** replay and live runs on vLLM/SGLang with open 7-8B models; calibrate and validate the simulator. Use **trace replay** (recorded token counts and timings) for efficiency numbers and **live runs** for task success.

**Gates:** Gate 1 (week 5) end-to-end small-repo migration; Gate 2 (week 6) at least 200 logged runs; Gate 3 (week 10) simulator error within target.
**Groq limitation:** it runs on Groq's own hardware, so the KV cache cannot be observed or controlled. It is for building the platform and collecting traces, not a replacement for vLLM.

---

## 5. Phase 3 GPU budget (estimates, to be redone in weeks 7 and 10)

**Assumptions:** about 25 LLM calls per trace, 20K average prompt, 350 output tokens per call, so about 500K input and 9K output tokens per trace. 8B model in FP16 on vLLM.

| Tier | Input tokens | Output tokens | A100 GPU-hours | Approx. cost |
|---|---|---|---|---|
| Minimum viable (3 seeds, 30 traces, fewer configs) | about 1.0B | about 20M | about 30 | $50-70 |
| Planned (about 5,600 replays) | about 3.0B | about 57M | about 65 | $90-130 |
| Planned + pilots + buffer | **about 4.3B** | **about 82M** | **about 95** | **$130-190** |

- **Hardware choice:** report all headline numbers on an **A100 80GB** (an 8B FP16 model leaves only about 35K tokens of KV cache on a 24 GB card). Use an RTX 4090 only for pilots (about 25 hours, $10-20).
- **Prices seen (check live):** RTX 4090 about $0.34-0.69/hr (RunPod); A100 80GB from about $1.39/hr (RunPod), $2.06/hr (Lambda), about $0.50-0.80 (Vast.ai marketplace); hyperscalers $3.67-5.03/hr.
- **Azure for Students ($100):** usually cannot be used for GPU VMs (zero GPU quota, no quota increases on student subscriptions). Spend on RunPod/Vast/Lambda instead, or use a college cluster (ask the advisor first).
- **Cost cutters:** 3 seeds instead of 5, 25 traces instead of 40, workload B and E6 only for the headline policy.
- **Not yet estimated:** the phase 1 API token budget (Groq trace collection).

---

## 6. Model and API decisions

- **Provider:** Groq (OpenAI-compatible API), open models. Same client works for vLLM later.
- **Per-role models (`migratekit/config.py`, overridable in `.env` as `MIGRATEKIT_MODEL_<ROLE>`):**
  - planner: `llama-3.3-70b-versatile`
  - worker: `openai/gpt-oss-120b`
  - integrator: `openai/gpt-oss-20b`
  - light: `llama-3.1-8b-instant`
- **Free-tier limits (from third-party summaries, verify in the Groq console):** gpt-oss models about 30 req/min, 1,000 req/day, 8K tokens/min, 200K tokens/day; llama-3.3-70b about 12K tokens/min and 100K/day; llama-3.1-8b about 14,400 req/day and 500K tokens/day. Limits are **per model**, so different roles use different budgets.
- **Consequence:** free tier is fine for building and debugging (about 30 steps per day on a 6K-token prompt) but **not** enough for the 200+ runs of bulk trace collection. Plan: add a payment method on the Groq Developer plan in week 6, set a spend limit (gpt-oss-120b about $0.15 input / $0.60 output per million tokens, so tens of millions of tokens cost a few dollars). Groq also documents prompt caching on gpt-oss models, worth reading for the paper.
- **Open-model behaviour observed:** hallucinated tool names (e.g. `repo_browser.list_dir`), ignoring "use at most 4 tool calls", empty final replies, and calling tools when tools were disabled. The harness now handles these. Counting them can become a metric.

---

## 7. Technology map (what is built where)

| Area | Implementation |
|---|---|
| MCP | Custom servers: files, tests (Step 3b); git deferred to Step 7. Resources/prompts later. |
| Embeddings / RAG | tree-sitter code chunking, hybrid search (BM25 + vectors), reranking, pgvector or Qdrant; retrieve migration docs, repo code, past migrations, learned rules |
| Memory / context | Working context with compaction, run ledger, checkpoints, episodic store of past migrations, learned-rules store, code knowledge graph |
| Harness | Own loop (no framework): tool dispatch, retries, checkpoint/resume, step and token budgets, forced final answer |
| Guardrails | No test edits, no path escape, no secrets, syntax check before write, size caps, diff-size limits, approval gates on risky modules |
| Data validation | Pydantic schemas on agent outputs and tool args, retry on malformed output |
| Hallucination control | Tests and syntax checks as ground truth, retrieved docs instead of recall |
| Security | Docker sandbox, least privilege, repo content treated as untrusted (prompt injection) |
| Observability | JSONL trace events now; OpenTelemetry and dashboard in Step 9 |
| Serving | Groq now; vLLM/SGLang plus router policies and simulator in Step 10 |

---

## 8. Build plan: 10 steps and status

| Step | Component | Status |
|---|---|---|
| 1 | Repo setup and trace schema | **Done**, committed |
| 2 | Agent harness (loop, tools, Groq client, checkpoints, tracing) | **Done**, pushed to GitHub |
| 3a | Sample repo, Docker sandbox, guarded repo tools | **Done**, 18 tests pass, check script passes (commit if not yet done) |
| 3b | MCP servers (files, tests) and a sync adapter in the harness | **In progress**, code not yet delivered |
| 4 | Single-agent migration of one file/repo with test feedback | Not started |
| 5 | Repo analysis, dependency graph, planner | Not started |
| 6 | RAG and memory (code index, docs index, ledger, learned rules) | Not started |
| 7 | Multi-agent workers in git worktrees plus integrator; git MCP server | Not started |
| 8 | Guardrails, validation, optional test agent | Not started |
| 9 | Evals, ablations, OpenTelemetry, dashboard | Not started |
| 10 | Serving layer (vLLM), router policies, cache simulator | Not started |

### 16-week schedule
| Week | Work |
|---|---|
| 1 | Literature survey, advisor meeting, finalize RQs/workloads, trace schema, repo |
| 2 | Harness core |
| 3 | Custom MCP servers, Docker sandbox |
| 4 | RAG pipeline and memory ledger |
| 5 | Multi-agent (planner, workers, integrator), skills. **Gate 1** |
| 6 | Eval harness, benchmark repos, SWE-bench subset, injection tests, trace collection. **Gate 2** (200+ runs) |
| 7 | Workload characterization (E1), small vLLM smoke test on Kaggle/Colab; redo token budget |
| 8 | Simulator v1 with baselines |
| 9 | Policies P1-P3 in the simulator, latency predictor, compaction cost model |
| 10 | Rent GPU, deploy vLLM, microbenchmarks, calibrate simulator. **Gate 3** |
| 11 | Real-GPU main experiments E2-E3 |
| 12 | E4-E7, workload B |
| 13 | Write methods, experiments, results |
| 14 | Intro, related work, discussion; advisor review |
| 15 | Revisions, artifact packaging, arXiv, demo video |
| 16 | Submit, update resume, buffer |

*Note: the real calendar has slipped relative to this plan; the build is currently around Step 3 of 10 and the literature and RQ work (week 1) still needs doing in parallel.*

---

## 9. What has been built (details)

### 9.1 Repository layout
```text
migratekit/                      <- project root
├── migratekit/                  <- Python package (name must stay exactly "migratekit")
│   ├── config.py                <- role-to-model mapping
│   ├── repo_tools.py            <- guarded repo tools + DockerRunner (Step 3a)
│   ├── tracing/                 <- schema.py, tracer.py
│   ├── harness/                 <- llm.py, tools.py, loop.py, openai_compat.py
│   ├── agents/ mcp_servers/ memory/ retrieval/ serving/   (placeholders)
├── samples/pydantic_v1_demo/    <- app/, tests/, pytest.ini (v1-style sample repo)
├── sandbox/Dockerfile           <- python:3.12-slim + pydantic v2 + pytest
├── scripts/                     <- demo_step2.py, check_step3a.py (root level, not inside the package)
├── tests/                       <- test_tracing, test_harness, test_openai_compat, test_repo_tools
├── analysis/ docs/ evals/
├── pytest.ini                   <- testpaths = tests, pythonpath = .
├── requirements.txt  .gitignore  .env (never committed)
```

### 9.2 Trace schema (Step 1)
Pydantic events written as JSONL, one per line, thread-safe. Types: `llm_call` (model, backend, prompt/completion tokens, `shared_prefix_tokens`, ttft, segment hashes, cost), `tool_call` (tool, arg/result bytes), `compaction` (strategy, tokens before/after). Every event has run id, agent id, parent agent id, step, start/end timestamps, success, error. These fields are the raw data for the paper, so names should stay stable.

### 9.3 Harness (Step 2)
- Loop: call model, run tools, feed results back, repeat. Internal message format is Anthropic-style blocks; `openai_compat.py` translates to the OpenAI chat format at the boundary, so one loop serves Groq now and vLLM later.
- Features: tool errors returned to the model, unknown-tool message lists available tools, max steps and token budget, atomic checkpoint save and resume, retry with exponential backoff **only for 429/5xx/network errors** (401/404 fail fast), per-call tracing.
- Fixes made along the way: final step hides tools, flattens history to plain text and asks for a plain answer (Groq rejects tool calls when tools are disabled); empty-reply guard re-asks once; `shared_prefix_tokens` is recorded as `None` on the flattened step.
- Demo result: agent lists the directory, reads files, answers; `stop=done`.

### 9.4 Sandbox and guardrails (Step 3a)
- **Sample repo:** 11 tests. Under Pydantic v1 all pass. Under v2, 7 fail (optional fields become required, config key ignored, etc.), and with `-W error::DeprecationWarning` collection fails until every old-style construct is migrated. That makes "tests pass" a meaningful signal.
- **DockerRunner:** no network, read-only bind mount of the repo, memory 1g, 1 CPU, pids limit 256, all capabilities dropped, no-new-privileges, tmpfs `/tmp`, 180 s timeout, and a check that the Docker engine is running (so a dead engine is not mistaken for failing tests).
- **RepoTools** (list_dir, read_file, search, write_file, replace_in_file, run_tests): paths cannot escape the repo; `.git`, `.venv`, caches, `.env*`, `*.pem`, `*.key` are hidden and unreadable; test files (tests/ dirs, `test_*.py`, `*_test.py`, `conftest.py`, `pytest.ini`) are read-only; `.py` writes are syntax-checked; 200 KB write limit; `replace_in_file` requires a unique match; test output truncated.
- **Check script** (`python -m scripts.check_step3a`): baseline FAILED, four guardrail blocks, scripted v2 migration, tests PASSED (11 passed).

---

## 10. Step 3b: what comes next (design)

- **Servers:** `files_server` (list_dir, read_file, search, write_file, replace_in_file) and `tests_server` (run_tests), run over stdio as `python -m migratekit.mcp_servers.<name> <repo_root>`, with the project root as working directory. Servers must never print to stdout (it carries the protocol).
- **Client adapter** (`harness/mcp_client.py`): the harness is synchronous and the MCP SDK is async, so run the async client in a background thread, keep sessions open in one task, expose every MCP tool as a normal harness `Tool`, surface MCP errors (including guardrail messages) back to the model, and provide `start()`/`close()`.
- **Version pin:** the MCP Python SDK **2.x renamed `FastMCP` to `MCPServer`** and changed other APIs. Pin `mcp<2` in `requirements.txt` (v1 API: `from mcp.server.fastmcp import FastMCP`, `ClientSession`, `StdioServerParameters`, `stdio_client`), or adapt to 2.x after checking its migration guide. Decide this first when resuming 3b.
- **Tests:** integration test starting the files server over real stdio on a temp repo (tool list, read, guardrail errors); check script `check_step3b.py` repeating the 3a flow through MCP with both servers.
- Not testable by me: the Docker call on Windows paths (it did work on the user's machine in 3a).

---

## 11. Key facts and environment lessons

- Use `python -m pytest` (not bare `pytest`) from the project root, with the venv active (`.venv\Scripts\Activate.ps1`). Each new terminal needs activation; VS Code's terminal with the `.venv` interpreter selected does it automatically.
- Never paste file contents into the terminal; code blocks labelled `powershell` go in the terminal, `python`/`text` go in files.
- `scripts/` and `samples/` must be at the **project root**, not inside the `migratekit` package folder. Never rename the inner `migratekit` package folder.
- `.env` holds `GROQ_API_KEY=...` (no quotes, ASCII). Use `load_dotenv(override=True)` if a stale environment variable interferes.
- Docker Desktop must show **Engine running** before any Docker command; it does not always start on its own. Docker 29.8.2 installed; image `migratekit-sandbox` built (224 MB). The `docker info` plugin warnings were harmless.
- Python on this machine: a broken `C:\Program Files\python.exe` (no pip/venv) existed; a proper Python 3.11 install fixed it.
- Free tooling: Kaggle/Colab free GPU tiers for smoke tests; university cluster is the best free GPU option.

---

## 12. Open questions

- **GPU access for phase 3:** college cluster available (ask the advisor), or budget $130-190 for rental? This decides the full KV-cache paper vs the no-GPU fallback; decision point around week 8.
- **Semester length and real deadlines:** the plan assumes 16 weeks; the actual calendar and journal-submission deadline need confirming.
- **Faculty advisor:** not yet confirmed. Needed for GPU access, venue choice, and a recommendation letter.
- **Novelty check:** the related-work table and RQ document (week 1 deliverables) are not done. Must verify that tool-call-aware KV retention and compaction-vs-cache work has not already been published.
- **Venue:** which Q1 journal (verify quartile and scope), and whether to also target a conference/workshop.
- **Second migration family:** SQLAlchemy 2.0 or something else, and which 5-8 public repos have usable tests (Docker-installable, fast tests, real upgrade commits as ground truth).
- **Optional extensions:** add the RL policy extension to the plan doc? Add the test agent?
- **Phase 1 API budget:** Groq paid-tier token estimate not computed.
- **Groq free-tier limits:** the figures above are third-party; confirm in the console.
- **MCP SDK:** pin `mcp<2` or port to 2.x.
- **Housekeeping to confirm:** (1) the leaked Groq key was pasted in chat once and should stay revoked; (2) `traces/` added to `.gitignore` and the checkpoint file removed from git with `git rm -r --cached traces migratekit/scripts`; (3) stray `migratekit/scripts/` folder deleted; (4) Step 3a committed and pushed; (5) `.env` never listed by `git status`.

---

## 13. Next steps (in order)

1. Run the housekeeping items above and commit Step 3a (`git add .`, `git commit`, `git push`).
2. Finish **Step 3b** (MCP servers and adapter), pinning the MCP SDK version first.
3. **Step 4:** a single worker agent migrates the Pydantic sample repo using the MCP tools, looping until the sandboxed tests pass; record first real traces.
4. In parallel, **week-1 research tasks:** meet the advisor, read about 10 key papers, start the related-work table, write the one-page RQ document, ask about GPU cluster access.
5. Continue Steps 5-9, reaching 200+ logged runs by the Gate 2 point (add a Groq payment method with a spend limit for bulk runs).
6. Recompute the token and GPU budget with real trace numbers (week 7), then build the simulator (weeks 8-9) and calibrate on a rented A100 (week 10).
7. Run the main experiments, write the paper, release traces and code, post to arXiv, submit.

---

*Companion document:* the full plan (RQs, policies, experiment design, timeline, paper outline, risks) was also written as a Claude Doc titled "KV-Cache-Aware Multi-Agent Systems: Project and Journal Paper Plan".
