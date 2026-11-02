# 02 - Notes from chat 1

*Chronology, key facts, explanations and troubleshooting from the first chat. Related: [[00 - Project Overview]] · [[01 - Decisions]] · [[Next Steps]]*

## How the conversation evolved
1. Asked for a strong agentic AI project covering MCP, embeddings, memory, multi-agent, harness. First suggestion: incident-response agent; then a codebase migration agent.
2. Added the need for a journal paper to help with study abroad. Advice: make the project the **experiment platform** and answer a measurable research question.
3. Chose the GPU/KV-cache angle. No GPU available, so the plan became three phases (traces, simulator, rented GPU).
4. Costed GPU rental; Azure student credits turned out not to work for GPUs.
5. Wrote the full plan as a Claude Doc (RQs, policies, experiments, 16-week timeline, paper outline, risks).
6. Clarified what the system does, with the Pydantic v1 to v2 example, then explained agents, RAG, orchestrator, critic. Critic removed.
7. Started building: repo, harness, Groq client, Docker sandbox, guarded tools. Step 3b (MCP) is next.

## Plain-language explanations given
- **What we automate:** rewriting code for breaking library upgrades (e.g. Pydantic v1 to v2), verified by the repo's own tests. Worth it at scale and on messy cases; weak where tests are weak, and small repos may be faster by hand or with `bump-pydantic`.
- **Orchestrator:** plain code that runs the whole migration; the planner LLM only advises on tasks and order.
- **Critic (removed):** would review diffs for bugs the tests miss, but scripted checks do most of that cheaper.
- **RAG here:** retrieves migration docs, repo code (tree-sitter chunks), past migration diffs and learned rules; hybrid BM25 plus embeddings with reranking; used at task start and as a mid-task tool.
- **Context and embeddings stored:** working context (with compaction), run ledger, checkpoints, vector index in pgvector or Qdrant.
- **MCP:** a standard way to run tools as separate servers the agent connects to; lets us isolate and restrict tools.
- **Harness:** the loop around the model: send conversation and tools, run requested tool, feed result back, repeat, with retries, limits, checkpoints and tracing.
- **REA repo:** went viral for a one-command install and a dramatic promise ("point AI at any app"), plus controversy and fast releases; not relevant to MigrateKit's core.

## Key numbers
### GPU prices seen (per hour, verify live)
- RTX 4090: about $0.34-0.69 (RunPod)
- A100 80GB: from about $1.39 (RunPod), $2.06 (Lambda), about $0.50-0.80 (Vast.ai marketplace)
- Hyperscalers (AWS/Azure A100): $3.67-5.03

### Phase 3 token budget (estimate)
Assumptions: about 25 calls per trace, 20K average prompt, 350 output tokens per call, about 500K input and 9K output tokens per trace, 8B model FP16 on vLLM.

| Tier | Input | Output | A100 hours | Cost |
|---|---|---|---|---|
| Minimum | about 1.0B | about 20M | about 30 | $50-70 |
| Planned | about 3.0B | about 57M | about 65 | $90-130 |
| With pilots and buffer | about 4.3B | about 82M | about 95 | $130-190 |

Redo with real trace numbers in week 7 and with measured throughput after the week-10 microbenchmarks. Phase 1 API (Groq) token budget is not yet estimated.

### Groq free-tier limits (third-party summaries, verify in console)
- gpt-oss-120b / 20b: 30 req/min, 1,000 req/day, 8K tokens/min, 200K tokens/day
- llama-3.3-70b: 12K tokens/min, 100K tokens/day
- llama-3.1-8b-instant: about 14,400 req/day, 500K tokens/day
- Paid Developer plan, gpt-oss-120b: about $0.15 input and $0.60 output per million tokens
- Free tier allows roughly one 6K-token agent step per minute on gpt-oss: fine for development, not for bulk runs.

### Sample repo facts
- Pydantic v1 baseline: 11 tests pass. On v2: 7 fail. With deprecation warnings as errors, collection fails until fully migrated. After the scripted v2 migration: 11 pass.

## Observed behaviour of open models (potential metrics)
- Invented tool names (`repo_browser.list_dir`).
- Ignored "use at most 4 tool calls" (made 7).
- Called a tool when tools were disabled (Groq returned 400 `tool_use_failed`).
- Returned an empty final reply.
- Repeated `list_dir` several times before reading anything.

## Troubleshooting log
| Symptom | Cause | Fix |
|---|---|---|
| `No module named venv` / `pip` | Broken Python at `C:\Program Files\python.exe` | Install a proper Python with PATH ticked |
| Pasted `.gitignore` lines into terminal, got "not recognized" | Code block meant for a file | Create the file in VS Code; blocks labelled `powershell` go in the terminal |
| `no tests ran` / `No module named migratekit.schema` | Tracing code pasted into the wrong `__init__.py` | Top-level `__init__.py` empty; imports belong in `tracing/__init__.py` |
| `No module named scripts` | `scripts/` was inside the package folder | Move to project root |
| `ImportError: AgentLoop` | Harness files never created | Create all five harness files |
| `GROQ_API_KEY not found` | `.env` missing or misplaced | `.env` in the project root with `GROQ_API_KEY=...` |
| `401 Invalid API Key` | Old/revoked key in `.env` | Create a new key and rewrite `.env` |
| `No module named openai` | Package not installed | `pip install openai`, uncomment in `requirements.txt` |
| Demo hung | Retrying a 401 | Fail-fast retry logic |
| `Tool choice is none, but model called a tool` | Old tool calls in history on the final step | Flatten history to text on the final step |
| Empty answer, `stop=done` | Model returned empty reply | Re-ask once with tools hidden |
| `failed to connect to the docker API` | Docker Desktop engine not running or still starting | Open Docker Desktop, wait for "Engine running", check `docker info --format "{{.ServerVersion}}"` |
| `No module named pytest` / `scripts` in a new window | `.venv` not activated | `.venv\Scripts\Activate.ps1`; use VS Code terminal |
| Accidentally renamed the package folder | VS Code rename mode | Keep the inner folder named exactly `migratekit` |

## Handy commands
```powershell
.venv\Scripts\Activate.ps1                       # activate the environment
python -m pytest -q                              # run tests (18 expected)
python -m scripts.demo_step2                     # Step 2 demo (needs GROQ_API_KEY)
python -m scripts.check_step3a                   # sandbox and guardrail check (needs Docker engine)
docker build -t migratekit-sandbox sandbox       # build the sandbox image
docker info --format "{{.ServerVersion}}"        # is the Docker engine up?
git add . ; git commit -m "message" ; git push   # save and upload work
```

## Security notes
- A Groq key was pasted into the chat once; treat it as compromised and keep it revoked.
- `.env` is in `.gitignore`; check `git status` before every commit.
- Checkpoint files in `traces/` can contain whatever an agent read; keep `traces/` out of git.
