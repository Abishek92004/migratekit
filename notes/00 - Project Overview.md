# 00 - Project Overview

*Last updated: 25 Oct 2026. Related: [[01 - Decisions]] · [[02 - Notes from chat 1]] · [[Next Steps]]*

## One-line summary
**MigrateKit** is an open-source multi-agent platform that migrates Python repos across library upgrades (first: Pydantic v1 to v2), verifies every change with the repo's own tests in a Docker sandbox, and logs detailed traces of every model and tool call. Those traces feed a journal paper on **KV-cache-aware context management for multi-agent LLM systems**.

## Two deliverables, one build
| Deliverable | What it is | Why it matters |
|---|---|---|
| **Project** | MigrateKit platform, public GitHub repo (`Abishek92004/migratekit`) | Resume piece covering MCP, RAG, memory, harness, multi-agent, evals, observability, security, serving |
| **Paper** | Systems study of agent workloads vs. KV-cache reuse, plus a retention/compaction policy | Target: Q1 journal (not guaranteed), plus arXiv preprint, for study-abroad applications |

**Governing rule:** build a feature only if it makes the project stronger or the experiments need it.

## The system

### Agents (LLM-driven)
- **Planner:** reads the repo, builds a dependency graph, orders migration tasks.
- **Workers (parallel):** each in its own git worktree and Docker sandbox; rewrite files, run tests, fix errors.
- **Integrator:** merges worker output, runs the full suite, opens PRs.
- *(Critic agent was removed. Optional later: a test agent.)*

### Regular software around the agents
- **Orchestrator** (plain code): task list, starting agents, cost tracking, checkpoints.
- **Harness:** the loop that calls the model, runs tools, retries, saves checkpoints, enforces budgets.
- **MCP tool servers:** files, tests (git later).
- **Sandbox:** Docker, no network, read-only repo mount, resource limits.
- **Guardrails and validation:** no test edits, no path escape, no secrets, syntax check before writes, schema checks.
- **RAG and memory:** code index, docs index, run ledger, learned rules, checkpoints.
- **Tracing and evals:** JSONL traces now, OpenTelemetry and a dashboard later.
- **Serving layer:** Groq now, vLLM on a rented GPU for the paper.

## The paper in brief
- **Problem:** agents pause for tools, compact context, fork into sub-agents and grow long prefixes, which breaks the assumptions of LLM serving caches.
- **Research questions:** RQ1 where cache reuse is lost; RQ2 retention policy across tool pauses; RQ3 compaction vs. cache invalidation; RQ4 fork-aware layout and routing; RQ5 task success preserved.
- **Evidence in three phases:** (1) real traces from API runs, (2) trace-driven simulator, (3) validation on a rented GPU with vLLM.

## Build status
| Step | Component | Status |
|---|---|---|
| 1 | Repo setup, trace schema | Done |
| 2 | Agent harness, Groq client | Done, pushed |
| 3a | Sample repo, Docker sandbox, guarded repo tools | Done (18 tests pass) |
| 3b | MCP servers and harness adapter | In progress |
| 4 | Single-agent migration | Not started |
| 5 | Repo analysis and planner | Not started |
| 6 | RAG and memory | Not started |
| 7 | Multi-agent workers, integrator, git server | Not started |
| 8 | Guardrails, validation, optional test agent | Not started |
| 9 | Evals, OpenTelemetry, dashboard | Not started |
| 10 | vLLM serving, router policies, simulator | Not started |

## Repo layout
```text
migratekit/                  <- project root
├── migratekit/              <- package (keep this exact name)
│   ├── config.py  repo_tools.py
│   ├── tracing/  harness/  agents/  mcp_servers/  memory/  retrieval/  serving/
├── samples/pydantic_v1_demo/
├── sandbox/Dockerfile
├── scripts/                 <- at the project root, not inside the package
├── tests/
├── pytest.ini  requirements.txt  .gitignore  .env (never committed)
```

## Context
- Student in the 9th semester, Chennai. Goal: further study abroad.
- Windows 10 Pro 22H2, Python 3.11 venv, Docker Desktop installed, **no GPU**.
- Models via Groq free tier for now; rented GPU only for paper phase 3.
