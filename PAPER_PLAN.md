# Paper Plan: ShadowCompact

*30 Nov 2026. Read with PROJECT_STATUS.md (phases) and RELATED_WORK_AND_METRICS.md (all papers).*

**Working title:** *ShadowCompact: Hiding Context Compaction Behind Tool Waits with KV-Cache Pre-Warming for LLM Agents*

**One-line claim:** Agents compact their context while a tool (e.g. the test suite) runs, and pre-fill the compacted context into the server's KV cache. The next model call then starts warm instead of re-reading everything from scratch.

---

## 1. The three base papers we compete against

These are the papers a reviewer will hold next to ours. Read all three in full before writing.

### ① Parallel Context Compaction: our main baseline
- **Who / where:** Penn State (Kandemir, Das), arXiv 2605.23296, May 2026.
- **What they do:** speed up compaction by splitting it into parallel block summaries on vLLM.
- **Their numbers:** compaction is **51–62% of end-to-end time**; compaction throughput up to **3.48×**; end-to-end only **0.78–1.44×**, and some configurations get slower.
- **Their gap (our opening):** compaction is still **blocking**, so the agent waits. There is no overlap with tool waits, no KV pre-warming, and only a single agent.
- **Danger:** they name "compact during tool waits" as future work. **This is the scoop risk, so we post to arXiv first.**
- **How we beat them:** we hide the stall instead of shrinking it (target: **≥80% of the stall hidden**).

### ② CliffCompaction: the compaction style we build on
- **Who / where:** CMU (Dettmers), arXiv 2609.26779, Sep 2026.
- **What they do:** rule-based, **append-only** compaction that keeps the prompt cache valid between compactions.
- **Their numbers:** **cost −50%**, cache-read cost −90%, accuracy within about 2 pp of full context.
- **Their gap:** compaction happens at a fixed budget, **blocking**, on the agent's critical path. They measure API cost, not serving latency. No concurrency and no tool-wait modelling.
- **How we beat them:** our `blocking` policy *is* CliffCompaction-style. ShadowCompact uses the same compaction but moves it off the critical path and pre-warms the cache. We compare **resume TTFT and JCT** at equal success.

### ③ KVTether: the closest serving-side system
- **Who / where:** arXiv 2609.39819, Sep 2026.
- **What they do:** the agent harness tells the KV engine which cache is dead or idle (edits, forks, tool waits), and dead KV is reclaimed first.
- **Their numbers:** **latency −26.3%** vs LMCache, **task cost −40%**. Up to 36.3% of the cache is "zombie" KV.
- **Their gap:** they **react** after compaction (it "ends reuse") but **never decide when to compact**. Tool waits are simulated.
- **How we differ:** we choose *when* to compact (tool wait or server KV pressure) and make the new context reusable *before* it is needed.

**Also cite and compare in text, without beating them head-on:**
- **Continuum** (ICLR 2026): KV time-to-live during tool calls.
- **CacheScout:** +10–18 pp hit rate, −18–45% TTFT.
- **Agentic Workload Characterization** (UIUC): hit rate collapses at 20 agents.
- **PASTE:** overlaps tools with the LLM, without compaction.

---

## 2. Where to publish

### Can we get "Q1"?
Yes, the target journals below are Q1. But be realistic about timing:
- **By ~11 Dec 2026 we can *submit* and post to arXiv.** We cannot be *accepted* by then. Q1 review takes **3–6+ months**, usually with one revision round.
- If your college or advisor needs "accepted in Q1" by a date, tell them the timeline now.

### Recommended order

| Choice | Journal | Publisher | Quartile* | Why it fits us | Risk |
|---|---|---|---|---|---|
| **1st (recommended)** | **Future Generation Computer Systems (FGCS)** | Elsevier | **Q1** | Broad systems scope (cloud, distributed, AI infrastructure); accepts single-GPU experimental systems papers | Medium |
| 2nd | **IEEE Transactions on Parallel and Distributed Systems (TPDS)** | IEEE | Q1, top of the field | Recently published LLM-serving papers (e.g. FlexKV, remote KV reuse); 12 pages, up to 18 with overlength charges | **High:** reviewers expect multi-GPU, large-model, high-concurrency results we may not have |
| Fallback | **Journal of Systems Architecture (JSA)** | Elsevier | **Q1** (Hardware & Architecture) | Full name is "...: Embedded Software Design", so GPU LLM serving is at the edge of its scope | Medium; ask the advisor first |

\*From third-party listings (Resurchify, Researcher.life, SciJournal), which disagree on exact impact-factor numbers. **Confirm the quartile on scimagojr.com and your university's approved list before submitting.**

**Why FGCS first:**
- Our evaluation is one GPU, 8–14B models and up to 8 concurrent agents. That is solid for FGCS or JSA, but thin for TPDS.
- FGCS regularly publishes LLM-serving and agent-infrastructure work.
- If FGCS rejects it, the paper goes to TPDS. That means cutting it to 12 pages and strengthening the concurrency results.
- Writing rules for every section are in the `human-paperwriting` skill (`.claude/skills/human-paperwriting/`). Run its checker on each draft.

### Before submitting
1. Post to **arXiv** first, to claim priority over Penn State.
2. Release the code and traces on GitHub (add a DOI with Zenodo).
3. Check the journal's template (Elsevier `elsarticle` LaTeX) and page limits.
4. Get your **advisor's sign-off** on venue and authorship.

---

## 3. What makes or breaks acceptance
- **Gate 1 is our strongest evidence:** pre-warming resumes **3.9× / 6.0× / 11.7×** faster at 2K / 4K / 8K tokens (Kaggle T4). This goes in the paper as a microbenchmark.
- **We still need:**
  - end-to-end runs where jobs **succeed** (pilot 2 running now),
  - shadow hiding the stall (stall hidden > 80%),
  - the tool-wait sweep (benefit vs wait length),
  - a concurrency/pressure result.
- **Honest limitation to state up front:** test-suite wait times are emulated (`--test-latency`) on our generated repos. We report a sweep, including 0 s.

## Sources
- [Parallel Context Compaction (arXiv 2605.23296)](https://arxiv.org/abs/2605.23296)
- [CliffCompaction (arXiv 2609.26779)](https://arxiv.org/abs/2609.26779)
- [KVTether (arXiv 2609.39819)](https://arxiv.org/abs/2609.39819)
- [FGCS metrics: SciJournal](https://scijournal.org/future-gener-comp-sy), [Researcher.life](https://researcher.life/journal/future-generation-computer-systems/9536)
- [JSA metrics: Resurchify](https://www.resurchify.com/impact/details/12398), [Journal Metrics](https://www.journalmetrics.org/journal/journal-of-systems-architecture)
- [TPDS: SciJournal](https://scijournal.org/ieee-t-parall-distr), [IEEE CS TPDS highlights](https://computer.org/digital-library/journals/td/tpds-highlights-and-updates)
