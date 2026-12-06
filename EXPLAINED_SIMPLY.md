# MigrateKit and ShadowCompact, Explained Simply

*A beginner's guide to the whole project, from the basic ideas to the real results. Every number here comes from our experiments (Kaggle and Modal, 1–6 Dec 2026).*
*Details: [PROJECT_STATUS.md](PROJECT_STATUS.md) · [RELATED_WORK_AND_METRICS.md](RELATED_WORK_AND_METRICS.md) · [docs/GPU_RUNBOOK.md](docs/GPU_RUNBOOK.md)*

---

## 1. The whole project in one sentence

**We make AI agents wait less after they clean up their memory, by doing the clean-up while they are already waiting for a tool.**

The paper is about that idea, called **ShadowCompact**. MigrateKit, the code-fixing agent we built, is only the test vehicle, like a test track for a car.

---

## 2. Five basic ideas you need first

### Idea A: Models read text in "tokens"
A token is a piece of a word. "migration" might be two tokens. 16,000 tokens is roughly 12,000 words.

### Idea B: An agent is a model working in a loop
A chatbot answers once. An **agent** keeps going until the job is done:

```
think → use a tool → read the result → think again → use a tool → ...
```

**Example (our MigrateKit agent):**
1. "Let me read `user.py`" → tool: `read_file`
2. "I'll rewrite it for the new library version" → tool: `write_file`
3. "Let me check it works" → tool: `run_tests` (about 11 seconds in our experiments)
4. "Tests pass. Done."

### Idea C: The model has no memory, so it re-reads everything
At every step the agent sends the model the **whole conversation so far**: instructions, task, every step and every tool result. By step 30 that can be 15,000 tokens just to get one short answer.

Step 30's text starts with exactly the same tokens as step 29's. Only the end is new.

### Idea D: Reading is the slow part, and the KV cache saves it
Before the model writes anything, the GPU must process the whole input. This is called **prefill**. The time until the first word of the answer appears is called **TTFT** (time to first token).

The GPU keeps its working notes on text it has already read. These notes are the **KV cache**. Our serving software, **vLLM**, reuses them whenever a new prompt **starts with exactly the same text** as before (the **prefix cache**).

> 📖 **Analogy:** you answer questions about a book. The first question means reading the whole book. For the next one you keep your notes and only read the new page.

**The catch:** the notes only work for text that matches **from the very beginning**. Change something near the start, and everything after it must be read again.

### Idea E: Compaction means the agent shrinks its memory
The conversation keeps growing, and the model has a limit (32,000 tokens for us). So the agent **compacts**: it replaces old turns with a short note and keeps only the **last 2 turns** in full. In our experiments the agent compacts when the conversation reaches its **budget of 16,000 tokens**.

> 📝 **Analogy:** your notebook is full, so you rewrite 20 pages as a 2-page summary.

Every serious agent does this (Claude Code calls it "auto-compact").

---

## 3. The problem

Compaction changes the **start** of the conversation: the old turns become a short note. That breaks the catch in Idea D. The GPU's notes no longer match, so the next model call must re-read the whole compacted prompt from scratch.

**We measured this before building anything ("Gate 1"):** re-reading 8,000 tokens without notes was **11.7× slower** than with notes ready (repeated twice: 11.6× and 11.5×).

Normal agents use **blocking compaction**: they compact right before the next model call, then sit and wait while the GPU re-reads.

```
[tool runs, ~11 s] → [compact + GPU re-reads everything: agent stuck waiting] → next step
```

**With several agents on one GPU it gets worse.** All their notes share one GPU memory.

> 🍽️ **Analogy:** many students share one desk, each with a pile of notes. When the desk is full, someone's pile gets thrown away and must be rebuilt, and everyone slows down.

---

## 4. Our solution: ShadowCompact

Agents spend a lot of time **waiting for tools**, like an 11-second test run. During that wait the GPU has nothing to do for this agent. So:

1. **Compact early, during the wait.** When a tool starts and the conversation is past **60% of the budget**, compact in the background, "in the shadow" of the tool. Also compact if the GPU memory is more than **85% full**.
2. **Warm up the GPU.** Send the new, shorter prompt to the GPU asking for just **1 token** of output. The GPU reads it and keeps its notes. This is the **warm-up request**.
3. When the tool finishes, the next call finds the notes ready and starts quickly.
4. **Safety net:** if no tool wait comes in time and the conversation passes the budget, fall back to normal blocking compaction.

```
[tool runs, ~11 s]   ← meanwhile in the background: compact + warm up
[tool done] → resume quickly (notes ready) → next step
```

> 🧺 **Analogy:** you rewrite your notes **while the washing machine runs**, not after it finishes.

---

## 5. Where MigrateKit fits

To test the idea we need real agents doing real work. MigrateKit is that agent:
- It upgrades Python code from **Pydantic v1 to v2** (Pydantic is a popular library).
- **Passing tests** give an objective answer to "did the agent do the job correctly?"
- Every model call is logged (tokens, cache use, timing). Those logs are the paper's raw data.

```python
# before (old v1 style)              # after (new v2 style)
user.dict()                    →     user.model_dump()
@validator("email")            →     @field_validator("email")
```

**The test projects are generated** from a fixed recipe, so every run starts from exactly the same code. One project has 4 files, 12 data models and 91 tests.

**The tool wait:** we add 10 seconds to each test run (so it takes about 11.4 s), to act like a real project's slower test suite. One experiment varies this from 0 to 30 seconds.

We also built a **multi-agent version** for a demo: a **planner** splits the files into tasks, **4 workers** fix them in parallel on their own git branches, and an **integrator** merges and checks everything. That demo passed 15/15 tests (`python -m scripts.demo_team`). It is not part of the paper's experiments.

---

## 6. The experiment

We run the same jobs under **4 policies** (rules for when to compact):

| Policy | What it does | Why it's in the study |
|---|---|---|
| `none` | never compacts | baseline; it crashes past 32K tokens |
| `blocking` | compacts right before the next call | how agents normally work |
| `shadow` | **ShadowCompact**: compact during waits, then warm up | our method |
| `shadow_nowarm` | the same, without the warm-up | shows how much the warm-up itself matters |

**What we measure:**
- **Resume TTFT:** the wait for the first word of the first call after each compaction. This is exactly the delay we attack, so it is the main number.
- **p99 TTFT:** the wait of the slowest 1% of calls (the worst stalls).
- **TTFT summed per job:** the total time a job spent waiting for first words.
- **JCT (job completion time):** start to finish for one job, which is what a user feels.
- **Task success:** did all tests pass at the end?

**Repetitions:** each setting runs 3–6 jobs. We report averages with a **95% confidence interval** (the "±" range). If two policies' ranges overlap, we don't claim a difference.

**Hardware (rented GPUs):**
- **NVIDIA T4** (older, weaker) running **Qwen3-8B**: on Kaggle (free) and Modal (paid).
- **NVIDIA A10G** (stronger) running the larger **Qwen3-14B**: on Modal.

Seeing the same pattern on two GPUs and two models makes the result more convincing.

---

## 7. The results

### Main result: resuming after a compaction is much faster

Resume TTFT in seconds (lower is better):

| Setting | Blocking | No warm-up | **ShadowCompact** |
|---|---|---|---|
| T4, 1 agent | 7.78 | 8.50 | **2.09** |
| T4, 4 agents | 25.66 | 12.52 | **4.61** |
| A10G, 1 agent | 0.91 | 1.50 | **0.52** |
| A10G, 4 agents | 1.74 | 2.22 | **0.74** |
| A10G, 6 agents | 3.82 | 2.84 | **1.08** |

ShadowCompact is about **2–5× faster** at resuming in every setting. The no-warm-up column is about as slow as blocking, so **the warm-up is what removes this delay**.

You can see why in the logs: on the T4 with 1 agent, the resume call found **89%** of its prompt already in the GPU's notes with ShadowCompact, but only **33%** with blocking.

### The worst stalls shrink too
- T4, 4 agents: the slowest 1% of calls took **160.7 s** with blocking vs **21.2 s** with ShadowCompact.
- A10G, 6 agents: **23.5 s** vs **3.1 s**.

### Job time: improved only under heavy load
- **Most settings:** job time was about the same for all policies. A job runs for many minutes, so a few seconds saved per compaction hardly moves the total.
- **A10G, 6 agents:** ShadowCompact finished jobs **34% faster** than blocking (718 s vs 1,081 s). The two ranges just touch (854 s and 853 s), so on its own this is borderline; the no-warm-up variant (643 s) is clearly faster than blocking.
- **Why there:** compacting early keeps every conversation smaller, which leaves the crowded GPU more room. The no-warm-up variant was just as fast (643 s), so this gain comes from **compacting early**, not from the warm-up.

So the two parts do two different jobs:
- **Compacting early** helps job time when the GPU is crowded.
- **The warm-up** fixes the resume delay.

### Task success: we can't tell the policies apart
Very few jobs passed all their tests under any policy. Pooled over the two A10G success sets: blocking 2 of 6, ShadowCompact 1 of 6, no warm-up 1 of 5, no compaction 1 of 3. With so few successes, these counts can't show whether a policy helps or hurts. The paper says exactly that.

---

## 8. The honest weak points (reviewers will ask)

1. **Job time** usually doesn't improve, except under heavy load (6 agents on the A10G).
2. **ShadowCompact compacts 2–3× as often** as blocking, because it compacts earlier. The warm-ups cost some extra GPU work (on the A10G with 6 agents, 126,089 warm-up prompt tokens in total).
3. **Small samples:** 3–6 jobs per setting, so the ranges are wide.
4. **Generated projects and an added test wait** stand in for real projects.
5. **Close prior work:** KVTether and CliffCompaction also study compaction and the KV cache. Our new part is narrower: **choosing when to compact by using tool waits, plus the warm-up**.

The paper claims what the data shows and no more: a **large cut in resume delay and worst-case stalls on two GPUs**, and **shorter jobs only under heavy load**.

---

## 9. Where we are now

| Phase | What it is | Status |
|---|---|---|
| P1–P7 | Agent, tools, sandbox, vLLM connection, ShadowCompact, load generator, analysis | ✅ Done (63 tests pass) |
| P8 | Experiments on rented GPUs (Kaggle T4, Modal T4 and A10G) | ✅ Done; Modal spend about $20.80 of $30, Modal storage deleted |
| P9 | Write the paper | 🟡 Setup section written; results, limitations, conclusion, abstract still to write |

**Deadline:** compile in Overleaf by 8 Dec, advisor review, submit to FGCS by 11 Dec.

**Backups:** all results are in `results_kaggle/` and `results_modal/` (not in git), plus `migratekit_results_backup_20261205.zip` on C: (Documents) and in `D:\9th_semester\`. Upload one copy to the cloud too.

---

## 10. The paper in one breath

> "When an agent compacts its context, the next model call must re-read the whole new prompt, and the agent waits. ShadowCompact compacts during tool waits and warms the GPU's cache before the agent needs it. On two GPUs and two models this cuts the wait after a compaction by 2–5× and the slowest 1% of calls by up to 7.6×; with six agents on one GPU it also shortens jobs by 34%."

---

## 11. Mini glossary

| Word | Meaning |
|---|---|
| Token | A word piece; models measure text in tokens |
| Context | Everything sent to the model in one call |
| Budget | The context size at which the agent must compact (16,000 tokens here) |
| Prefill | The GPU reading the input before answering |
| KV cache | The GPU's saved reading notes of earlier text |
| Prefix cache | Reusing those notes when a new prompt starts with the same text |
| Compaction | Replacing old history with a short note |
| Blocking compaction | Compacting right before the next call, then waiting for the re-read |
| Warm-up request | A 1-token request that makes the GPU read the new prompt early |
| TTFT | Time to first token: how long until the model starts answering |
| Resume TTFT | TTFT of the first call after a compaction |
| p99 | The value that only the slowest 1% of cases exceed |
| JCT | Job completion time: start to finish for one job |
| 95% CI | The "±" range; overlapping ranges mean no clear difference |
| vLLM | Open-source software that runs a model on your own GPU |
| Kaggle / Modal | Websites that rent out GPUs (Kaggle free, Modal paid) |
