# MigrateKit and ShadowCompact, Explained Simply

*A beginner's guide to what we are building and why. The numbers in the examples are made up to keep things simple.*
*Details: [PROJECT_STATUS.md](PROJECT_STATUS.md) · [RELATED_WORK_AND_METRICS.md](RELATED_WORK_AND_METRICS.md) · [docs/GPU_RUNBOOK.md](docs/GPU_RUNBOOK.md)*

---

## 1. The whole project in one sentence

**We're making AI agents faster and cheaper to run on a GPU by changing *when* they clean up their memory.**

The paper is about that idea. MigrateKit, the code-fixing agent we built, is only the test vehicle we use to prove it.

---

## 2. Four basic ideas you need first

### Idea A: What an "agent" is
An agent is an AI model that works in a loop:

```
think → use a tool → look at the result → think again → use a tool → ...
```

**Example (our MigrateKit agent):**
1. "Let me read `user.py`" → tool: `read_file`
2. "I'll rewrite it for the new library version" → tool: `write_file`
3. "Let me check it works" → tool: `run_tests` (takes about 30 seconds)
4. "Tests pass. Done."

### Idea B: The model re-reads everything, every time
An AI model has no memory between calls. At every step, the agent sends it the **whole conversation so far**:

| Step | What gets sent to the model | Size |
|---|---|---|
| 1 | instructions + task | 2,000 tokens |
| 5 | instructions + task + 4 steps of history | 15,000 tokens |
| 10 | instructions + task + 9 steps of history | 30,000 tokens |

(A token is roughly a word piece.)

Notice that step 10's text starts with exactly the same 28,000 tokens as step 9's. Only the end is new.

### Idea C: Reading costs time, and the "KV cache" saves it
Before the model can answer, the GPU must first **read** the whole input. This reading step is called **prefill**, and longer input means slower reading.

To save time, the GPU keeps its reading notes of the earlier text in GPU memory. These notes are called the **KV cache**.

> 📖 **Analogy:** you're answering questions about a long book. The first time, you read all 300 pages, which is slow. If you keep your notes, the next question only needs you to read the 2 new pages. The KV cache is those notes.

So at step 10 the GPU reuses its notes for the 28,000 old tokens and only reads 2,000 new ones. That's fast.

**The catch:** the notes only work if the start of the text is *exactly* the same. Change even one word on page 1, and every note after that point is useless, so the GPU must read everything again.

### Idea D: "Compaction" means the agent cleans up its memory
After many steps the conversation gets huge (say 80,000 tokens). That's slow, expensive, and it eventually won't fit. So the agent **compacts**: it replaces old history with a short summary.

> 📝 **Analogy:** your notebook is full, so you rewrite 20 pages of notes as a 2-page summary.

Every serious agent does this. Claude Code, for example, has "auto-compact".

---

## 3. The problem we're solving

Compaction has **two hidden costs**, and today agents pay both while sitting idle.

**Cost 1: the agent stops to write the summary.** While it summarises, no useful work happens. A study we found (Penn State, 2026) measured compaction at **51–62% of total run time**.

**Cost 2: the GPU's notes become useless.** The summary changed the text, which is the catch from Idea C. So the next call must read the whole new context from scratch.

**Timeline today ("blocking" compaction):**

```
[agent runs tests, waits 30s] → [tests done] → [STOP: summarise, 20s] → [GPU re-reads everything, 3s] → continue
                                                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                                                 23 seconds of pure waiting
```

**And it gets worse with many agents.** One GPU usually serves many agents at once, say 20, and all their notes share the same GPU memory.

> 🍽️ **Analogy:** 20 students share one desk, and each keeps a pile of notes on it. When the desk is full, someone's pile gets thrown away. That student must re-read their whole book, which takes longer, so the desk stays crowded, and more piles get thrown away.

This collapse is called **thrashing**. A UIUC study measured it: the share of reading served from notes fell from **98.85% to 16.78%** when going from 15 to 20 agents.

---

## 4. Our solution: ShadowCompact

The key observation: **agents already spend a lot of time just waiting**, for tests to run, commands to finish, files to load. During that wait, the agent is idle anyway.

So we move the compaction into that waiting time:

1. When the agent starts a **long tool**, like a 30-second test run, we check: "Is the memory getting big, or is the GPU crowded?"
2. If yes, we write the summary **during the wait** ("in the shadow" of the tool).
3. We also make the GPU **read the new summary during the wait** ("pre-warming"), so its notes are ready.
4. The old long history is dropped, which **frees GPU memory** for the other agents.

**Timeline with ShadowCompact:**

```
[agent runs tests, waits 30s]   ← meanwhile in the background: summarise + GPU reads the summary
[tests done] → continue immediately
```

The 23 seconds of waiting disappear, and the GPU desk is less crowded.

> 🧺 **Analogy:** you rewrite your notes **while the washing machine runs**, instead of after it finishes.

---

## 5. How we'll prove it works (the experiment)

We run the same agent tasks under **4 rules** and compare them:

| Rule (policy) | What it does |
|---|---|
| `none` | never compacts (the baseline) |
| `blocking` | compacts the normal way: stop, summarise, re-read |
| `shadow` | **our method**: compact during waits, plus pre-warm |
| `shadow_nowarm` | our method without pre-warming, to show that part matters |

For each rule we measure:
- **Total task time:** is it faster?
- **Cache hit rate:** how much reading was served from notes?
- **Waiting time per compaction:** how much did we hide?
- **Success:** do the tests still pass? We must not break the agent's work.

We run this with 1, 4, 8, 16 and 32 agents at once, to show the thrashing problem and how ShadowCompact reduces it.

---

## 6. Where MigrateKit fits

To run experiments we need **real agents doing real work**. MigrateKit is that agent:
- It upgrades Python code from an old library version (Pydantic v1) to a new one (v2).
- Its **tests passing** gives us an objective check that the work was done correctly.
- Every model call is logged with token counts and cache data, and those logs are the paper's raw data.

**Example of the work it does:**

```python
# before (old v1 style)              # after (new v2 style)
user.dict()                    →     user.model_dump()
@validator("email")            →     @field_validator("email")
```

We also built a **multi-agent version** for the demo:
- A **planner** splits the files into tasks.
- **4 workers** fix the files in parallel, each on its own git branch.
- An **integrator** merges the branches and checks everything.

That demo **succeeded**: 15/15 tests passed, no test file was touched, and no old code was left. Run it with:

```bash
python -m scripts.demo_team
```

---

## 7. Where we are now

| Phase | What it is | Status |
|---|---|---|
| P1–P3 | Agent engine, safe tools, sandbox | ✅ Done |
| P4 | Agents working (single + team demo) | ✅ Done |
| P5 | Connect to a GPU server (vLLM), read its memory stats | ✅ Code done |
| P6 | **ShadowCompact itself** | ✅ Code done and tested |
| P7 | Long tasks, load generator (many agents at once), analysis tables | ✅ Code done and tested |
| P8 | **Run the experiments on a rented GPU** | ⬜ Needs a GPU |
| P9 | Write the paper | ⬜ Not started |

The test suite passes (44 tests). Everything that can be done without a GPU is built.

**Why we need a GPU now:** Groq, the API we use today, runs the model on its own servers. We can't control its cache or memory. To prove our idea we must run the model **ourselves** on a GPU, where we can see and measure the cache. That's step P8, and [docs/GPU_RUNBOOK.md](docs/GPU_RUNBOOK.md) has the exact commands.

---

## 8. The paper in one breath

> "AI agents waste time and GPU memory every time they compact their history. We hide that cost inside the time agents already spend waiting for tools, and we pre-load the GPU's cache during the wait. In experiments with up to 32 concurrent agents, this cuts task time and prevents cache collapse, without hurting task success."

The real numbers for that last sentence will come from the GPU runs.

---

## 9. Mini glossary

| Word | Meaning |
|---|---|
| Token | A word piece; models measure text in tokens |
| Context | Everything sent to the model in one call |
| Prefill | The GPU reading the input before answering |
| KV cache | The GPU's saved reading notes of earlier text |
| Prefix | The unchanged start of the context, which is reusable from the cache |
| Cache hit rate | How much of the input was served from notes instead of re-read |
| Compaction | Shrinking old history into a summary |
| Thrashing | Too many agents for GPU memory, so notes keep getting thrown away |
| TTFT | Time to first token: how long until the model starts answering |
| vLLM | Open-source software that runs a model on your own GPU |
| Groq | A cloud API that runs models for you (no cache control) |
