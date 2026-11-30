# How papers in our area are written

Studied 30 Nov 2026 from the three papers we compete with. Verbatim reading covered the abstracts, introductions, tables of contents and early body. Later sections were read through extracts, so treat those details as approximate.

- **Parallel Context Compaction for Long-Horizon LLM Agent Serving.** Cim, Topcu, Das, Kandemir (Penn State), arXiv 2605.23296.
- **CliffCompaction: Cost-Efficient Compaction for Long-Horizon Coding Agents.** Nguyen, Cho, Chen, Dettmers (CMU), arXiv 2609.26779.
- **Capture the lifecycle: KV Cache management in ReAct Agents with KVTether.** Fu et al., arXiv 2609.39819.

Do not copy their sentences. Copy their *moves*.

## Contents
1. Section skeletons
2. Abstract
3. Introduction and contributions
4. Motivation and design sections
5. Evaluation
6. Related work, limitations, conclusion
7. Voice, numbers, terms
8. Figures, tables, cross-references

---

## 1. Section skeletons

| Paper | Skeleton |
|---|---|
| Parallel Context Compaction | 1 Introduction · 2 Background and Motivation (agents, compaction, motivating measurements) · 3 Experimental Methodology · 4 Parallel Compaction · 5 Characterizing Sequential Compaction · 6 Characterizing Parallel Compaction · 7 Related Work · 8 Discussion and Future Work · 9 Conclusion |
| CliffCompaction | 1 Introduction · 2 CliffCompaction (the method name *is* the section title) · 3–6 one section per claim, each with Setup and Results · 7 Related Work · 8 Limitations · Appendices |
| KVTether | 1 Introduction · 2 Background and Motivation (with Related Work as §2.5) · 3 Challenges and Design Overview · 4–6 one section per design module · 7 Implementation · 8 Evaluation (Setup, End-to-End, Ablation, Integration, Overhead) · 9 Conclusion |

**For ShadowCompact (FGCS, 18 pages double column), a skeleton that fits all three traditions:**
1. Introduction
2. Background and motivation: the agent loop, prefix caching, compaction, then *motivating measurements* from our traces and Gate 1
3. Design of ShadowCompact: overview figure, then one subsection per mechanism (overlap with tool waits; pre-warming; pressure trigger; append-only layout)
4. Implementation: the harness, vLLM, the metrics poller, lines of code
5. Evaluation: setup (hardware, model, workloads, baselines, metrics), then one subsection per research question, then ablation and overhead
6. Related work: themed paragraphs
7. Limitations (short, standalone: CliffCompaction does this and reviewers like it)
8. Conclusion
Then the Elsevier back matter (see journal_requirements.md).

Avoid a lone subsection (a 3.1 with no 3.2). Penn State has one, and it looks unfinished.

## 2. Abstract

Lengths: 168, 215 and 201 words. FGCS allows 250. Aim for 180–230.

The arc all three follow, one or two sentences per step:
1. **Context.** What agents do, stated concretely (long sessions, tool calls, contexts that outgrow the window).
2. **Problem.** The specific cost: compaction blocks the agent, and the next call re-prefills from scratch.
3. **Gap.** What prior work leaves open. Name the gap, not the papers.
4. **"We present ShadowCompact, a [category] for [setting]."** One appositive. Use the same wording in the introduction.
5. **Mechanism.** One or two sentences on how it works.
6. **Results with numbers.** Each number carries a metric, a baseline and an aggregation: "reduces mean job completion time by 27.4% relative to blocking compaction", "up to 11.7× faster resume at 8K tokens". KVTether's abstract is the model here.
7. (Optional) Release: code and traces are public.

Parallel Context Compaction keeps its abstract qualitative. The other two give numbers. We give numbers, because our Gate 1 and end-to-end results are our strongest argument.

## 3. Introduction and contributions

- **Open with the workload and a number.** KVTether's first paragraph already has token counts and GB of KV. Do not open with "Large language models have revolutionized..." That sentence appears in a thousand papers.
- **Name the mechanism of the problem precisely.** CliffCompaction names it a "cliff". KVTether names a "semantic gap" and "zombie KV". A coined term is fine if it is defined once, italicised at first use (`\emph{}`), and then reused verbatim. Coin at most one or two.
- **Preview findings with numbers before the design** (KVTether paragraph 3; CliffCompaction's results paragraph).
- **Contributions:** all three enumerate. Pick one device:
  - a numbered list, each item a short bold lead phrase followed by 1–3 sentences with numbers (Parallel Context Compaction), or
  - design modules with section pointers, "(§4)" (KVTether).
  The list states what we built and measured, not adjectives about it.
- **The introduction ends with the contributions or the evaluation summary.** A "The rest of this paper is organized as follows" roadmap is optional and none of the three uses one. Skip it unless the venue's reviewers expect it.

## 4. Motivation and design sections

- **Measure before you design.** Each paper opens §2 with measurements from traces or experiments. Our candidates: compaction stall vs tool wait; cache hit rate before and after a compaction; Gate 1's cold vs warm TTFT.
- **Label each observation** and end it with one sentence that states its implication. Penn State uses "Takeaway #1"–"#6". KVTether names two failures ("liveness failure", "ordering failure"). Use something similar: "Observation 1" with a one-line implication.
- **Map challenges to design.** KVTether lists C1–C3 and maps each to one module. This makes the design feel necessary rather than arbitrary.
- **Rule out the obvious alternatives first.** Penn State writes "Two natural alternatives exist", explains why each fails, then gives the chosen design. Reviewers ask "why not just X?"; answer it before they do.
- **Design choices as a short enumerated paragraph.** "ShadowCompact makes three choices. First, ... Second, ... Third, ..." (CliffCompaction's move). Use this only when there really are N choices.
- **Pseudo-code** for the policy loop (CliffCompaction's Algorithm 1) and notation only where it saves words.

## 5. Evaluation

- **Setup:** hardware (GPU model, count, memory), serving stack and version (vLLM x.y, prefix caching on), model and quantisation, workloads (generated Pydantic migration repos, sizes), baselines (none, blocking = CliffCompaction-style, shadow_nowarm), metrics, defined with a reason each ("we report p99 TTFT because resume stalls are tail events").
- **One subsection per question**, with a claim-sentence title in the CliffCompaction style ("Pre-warming removes the resume stall"), or neutral titles plus a takeaway sentence. Choose one and stay with it.
- **Matched conditions.** CliffCompaction repeats "matched mean peak context". State what is held equal across policies (same model, same budget, same jobs, same seed set).
- **Ablation:** name the variants plainly ("ShadowCompact w/o warm-up" = shadow_nowarm), as KVTether does ("w/o LT").
- **Overhead:** what ShadowCompact costs (extra warm-up tokens, a background thread, GPU time spent on warm-ups).
- **Report variance:** mean ± 95% CI or mean ± SD over N runs in tables. State N.

## 6. Related work, limitations, conclusion

- **Related work:** themed paragraphs, each opening with a run-in label (`\paragraph{Prefix caching and KV reuse.}`). Each paragraph names a cluster of systems with citations, states what they lack *for our problem*, and ends with one sentence that positions us. KVTether §2.5 is the cleanest model. Never write "Unlike prior work, our approach is novel." Say what differs.
- **Limitations:** two or three short paragraphs. State: emulated test latency (with the sweep that addresses it), one GPU type, 8–14B models, generated repos rather than real projects. For each, say how it bounds the claim.
- **Conclusion:** one paragraph. What we built, the two or three numbers that matter, and one sentence on what follows. No "In conclusion" (the heading says it), no restating every section.

## 7. Voice, numbers, terms

- **"We"** throughout. Present tense for claims and for what figures show ("Figure 4 shows"). Past tense for specific runs ("we ran each policy three times").
- **Hedges go on interpretation, not on measurements.** "Pre-warming reduces TTFT by 11.7×" (measured, no hedge). "This suggests the benefit grows with context length" (interpretation, hedged).
- **Sentence length varies.** CliffCompaction uses short declaratives for emphasis ("We never compact a compaction."). Penn State writes long explanatory sentences. A mix is human.
- **Numbers:**
  - percentages to one decimal (26.3%), multipliers with × (11.7×), thousands as K for token counts (8K).
  - **percentage points** for absolute differences in rates ("+15.2 percentage points hit rate"), **%** for relative changes.
  - every number states its baseline and aggregation: "by up to", "on average", "at p99", "relative to blocking compaction".
- **Terminology, fixed once and never varied:** compaction, prefix cache, prefill, TTFT (time to first token), JCT (job completion time), KV cache, tool wait, warm-up request, resume call, blocking compaction, shadow compaction. Define each abbreviation at first use, in the abstract and again in the body.
- **System name:** ShadowCompact, always spelled the same way, introduced with one appositive.

## 8. Figures, tables, cross-references

- **Captions:** a noun phrase, then a sentence stating the finding. "Fig. 3. Resume TTFT with and without pre-warming. Warm resumes stay under 3.1 s up to 8K tokens." The reader should get the point from the caption alone.
- Table captions go above tables; figure captions go below figures (all three papers, and Elsevier and IEEE both).
- Footnote marks († ‡) in tables for special cases, explained in the caption.
- Cross-references: "Fig. 4 shows...", "(Table 2)", "(§5.3)". Every figure and table is referenced in the text before it appears.
- A teaser figure on page 1 or 2 (CliffCompaction, KVTether) is common: for us, a timeline of one agent step showing the blocking stall vs the overlapped shadow compaction.
