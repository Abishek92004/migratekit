# Next Steps

*Working checklist. Related: [[00 - Project Overview]] · [[01 - Decisions]] · [[02 - Notes from chat 1]]*

## 1. Housekeeping (do first)
- [ ] Confirm the leaked Groq key is revoked and `.env` holds a fresh one
- [ ] Add `traces/` to `.gitignore`
- [ ] `git rm -r --cached traces migratekit/scripts` (remove checkpoint files and the stray folder from git)
- [ ] Delete the leftover `migratekit/scripts/` folder
- [ ] Check `git status` and `git ls-files | Select-String ".env"` show no `.env`
- [ ] Commit and push Step 3a: `git add .` then `git commit -m "Step 3a: sample repo, Docker sandbox, guarded repo tools"` then `git push`

## 2. Step 3b: MCP servers and harness adapter
- [ ] Decide the SDK: pin `mcp<2` in `requirements.txt` (v1 API) or port to 2.x (`MCPServer`)
- [ ] `files_server`: list_dir, read_file, search, write_file, replace_in_file
- [ ] `tests_server`: run_tests (uses the Docker sandbox)
- [ ] `harness/mcp_client.py`: run the async MCP client in a background thread, expose MCP tools as harness `Tool`s, return errors to the model
- [ ] Integration test over real stdio on a temp repo (tools listed, read works, guardrail errors surface)
- [ ] `scripts/check_step3b.py`: repeat the 3a flow through MCP
- [ ] Commit

## 3. Step 4: first real migration
- [ ] A worker agent migrates `samples/pydantic_v1_demo` using only MCP tools
- [ ] Loop until sandboxed tests pass; respect step and token limits
- [ ] System prompt lists the exact tool names and the rules (no test edits)
- [ ] Record traces; note failures (invented tools, repeated calls, empty replies)
- [ ] Compare to the scripted reference migration

## 4. Week-1 research tasks (still open)
- [ ] Meet the faculty advisor: share the plan, ask about GPU cluster access, journal choice, a recommendation letter
- [ ] Read about 10 key papers (vLLM, SGLang, Preble, InferCept, Parrot, Autellix, Mooncake, CacheBlend, LMCache, Prompt Cache) and search arXiv for newer work
- [ ] Build the related-work table (problem, method, workload, baselines, gap)
- [ ] Write the one-page RQ document: novelty claim, RQs, success criteria
- [ ] Re-check for scooping monthly

## 5. Build roadmap
- [ ] Step 5: repo analysis, dependency graph, planner
- [ ] Step 6: RAG (tree-sitter chunks, hybrid search, reranking) and memory (ledger, learned rules)
- [ ] Step 7: parallel workers in git worktrees, integrator, git MCP server
- [ ] Step 8: guardrails and validation hardening; optional test agent
- [ ] Step 9: evals and ablations, OpenTelemetry, dashboard
- [ ] Step 10: vLLM serving layer, router policies, cache simulator

## 6. Gates and milestones
- [ ] **Gate 1:** end-to-end migration of a small repo
- [ ] **Gate 2:** 200+ logged runs (add a Groq paid tier with a spend limit first)
- [ ] Choose and collect 5-8 real repos with usable tests; add a SWE-bench Lite subset
- [ ] Recompute token and GPU budget with real trace numbers (week 7)
- [ ] Simulator v1, then policies P1-P3 and the latency predictor (weeks 8-9)
- [ ] **Gate 3:** rent an A100, run microbenchmarks, calibrate the simulator (week 10)
- [ ] Run main experiments E2-E7 on the GPU, write the paper, release traces and code
- [ ] Post to arXiv, submit to the chosen journal, update the resume

## 7. Open questions to resolve
- [ ] College GPU cluster or paid rental ($130-190 planned, $50-70 minimum)?
- [ ] Which journal, and the real submission deadline?
- [ ] Real semester length (plan assumes 16 weeks)
- [ ] Second migration family and repo list
- [ ] Add the RL extension and/or test agent?
- [ ] Embedding model and vector store
- [ ] Verify Groq free-tier limits in the console

## 8. Rules to remember
- Run commands from the project root with `.venv` active; use `python -m pytest`.
- Keep `scripts/` and `samples/` at the project root and the inner package folder named `migratekit`.
- Docker Desktop must show "Engine running" before sandbox runs.
- Never paste keys into chats or commit `.env`.
