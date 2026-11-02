# 01 - Decisions

*Decision log. Related: [[00 - Project Overview]] · [[02 - Notes from chat 1]] · [[Next Steps]]*

## Decisions made

### Project and scope
| # | Decision | Why | Alternatives set aside |
|---|---|---|---|
| D1 | Build a **codebase migration agent** (MigrateKit) | Objective verification via the repo's tests, long runs, parallel workers; stresses the KV cache | Incident-response agent, self-improving platform, computer-use QA agent, data analyst agent |
| D2 | Combine project and paper: the platform is the experiment testbed | One build gives a resume project and a data source for the paper | Separate paper and project |
| D3 | Paper topic: **KV-cache-aware context management for multi-agent systems** | Hot area, real gaps, fits the platform's traces | Memory architectures, critic diversity, MCP injection defenses (kept as fallbacks) |
| D4 | Migration family: **Pydantic v1 to v2** first, SQLAlchemy 2.0 as an optional second | Public repos made the upgrade, tests verify behaviour | Python 2 to 3, Flask to FastAPI, JS to TypeScript |
| D5 | Workloads: A migrations, B SWE-bench Lite subset, C optional research/RAG agent | Reviewers expect more than one workload | Single workload |

### Agents
| # | Decision | Why |
|---|---|---|
| D6 | Three agents: **planner, workers, integrator** | Enough for the paper and the project; avoid padding |
| D7 | **Critic agent removed** (user request) | Plain-code checks cover most of its job more cheaply and reliably |
| D8 | Orchestrator is ordinary code, not an LLM | Predictable, testable, cheap |
| D9 | Optional **test agent** later, kept only if it measurably helps | Strengthens the referee for weakly tested files |
| D10 | RL is **not** in the plan; optional learned retention policy in the simulator, weeks 9-12, only if the simulator passes its accuracy gate | Keeps scope safe; gives a "heuristic vs learned" comparison if time allows |

### Engineering
| # | Decision | Why |
|---|---|---|
| D11 | Write our **own harness**, no agent framework | Understand every part; control tracing and caching behaviour |
| D12 | Internal messages in Anthropic-style blocks; **OpenAI-compatible client** translates at the boundary | Same loop works for Groq now and vLLM later |
| D13 | Provider: **Groq** (open models, free tier) | No GPU needed for phase 1 |
| D14 | Models per role: planner `llama-3.3-70b-versatile`, worker `openai/gpt-oss-120b`, integrator `openai/gpt-oss-20b`, light `llama-3.1-8b-instant`; override via `MIGRATEKIT_MODEL_<ROLE>` | Separate per-model rate limits; different model family for the planner |
| D15 | Retry **only** 429, 5xx and network errors; fail fast on 401/404 | A bad key should not wait minutes |
| D16 | Final step hides tools, flattens history to plain text, asks for a plain answer; empty replies are re-asked once | Open models call tools when told not to and sometimes reply empty |
| D17 | Trace schema fixed early (includes `shared_prefix_tokens`, compaction events, segment hashes) | It is the raw data for the paper; hard to change later |
| D18 | Tests run in Docker with `-W error::DeprecationWarning` | Makes "tests pass" mean the migration is actually complete |
| D19 | Sandbox flags: no network, read-only repo mount, 1 GB, 1 CPU, 256 pids, all caps dropped, 180 s timeout, engine check | Model-written code never runs directly on the host |
| D20 | Guardrails live in code (`RepoTools`): no escape from repo, no `.git`/`.env`/keys, test files read-only, syntax check before write, size limits, unique-match edits | Rules enforced by software, not by the prompt |
| D21 | Shared tool logic in `repo_tools.py`; MCP servers are thin wrappers (Step 3b) | One place for safety rules |
| D22 | Git MCP server deferred to Step 7 | Needed with worktrees and the integrator, not before |
| D23 | Pin `mcp<2` (SDK 2.x renamed `FastMCP` to `MCPServer`) or port after reading its migration guide | Avoid breaking code on install |
| D24 | REA (Reverse Engineer Anything) **not used** | Targets compiled binaries, legal risk, scope creep; studied for MCP design only |

### Evidence, GPU and budget
| # | Decision | Why |
|---|---|---|
| D25 | Three evidence phases: API traces, simulator, GPU validation | Works without a GPU until the end; simulation alone is too weak for Q1 |
| D26 | Report headline numbers on an **A100 80GB**; use a 4090 only for pilots | An 8B FP16 model on 24 GB leaves almost no KV cache |
| D27 | Azure for Students credits are **not** relied on for GPUs | Student subscriptions normally have zero GPU quota |
| D28 | Rent GPU hours from RunPod, Vast.ai or Lambda, or use a college cluster (ask the advisor first) | Cheapest realistic options |
| D29 | Phase 3 budget: about 4.3B input and 82M output tokens, about 95 A100-hours, $130-190 with pilots and buffer; minimum version about $50-70 | See assumptions in [[02 - Notes from chat 1]] |
| D30 | Add a Groq paid tier with a spend limit around week 6 for bulk trace collection | Free tier cannot supply 200+ runs |
| D31 | Venue candidates (verify quartile and scope): IEEE TPDS, IEEE Trans. Cloud Computing, Future Generation Computer Systems, J. Systems Architecture; post to arXiv | Advisor to confirm |
| D32 | Gates: Gate 1 (week 5) small-repo end-to-end, Gate 2 (week 6) 200+ runs, Gate 3 (week 10) simulator within 10% error; above 15% means fall back to characterization plus one simple validated policy | Prevents sinking time into a weak simulator |

## Decisions still pending
- **GPU path:** cluster access vs. paid rental (decide by about week 8).
- **Venue:** final journal choice with the advisor.
- **Second migration family** and the exact 5-8 repos.
- **Add the optional RL extension and test agent?**
- **MCP SDK:** pin `mcp<2` or port to 2.x.
- **Embedding model and vector store** (pgvector vs. Qdrant; local vs. API embeddings).
