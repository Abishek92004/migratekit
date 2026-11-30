---
name: human-paperwriting
description: Write or revise research-paper text (abstract, introduction, related work, design, evaluation, limitations, conclusion, highlights, captions, rebuttals) so it reads like careful human scholarly prose in the style of systems/LLM-serving papers, with none of the known machine-writing patterns (puffery, AI vocabulary such as delve/pivotal/underscore, em dashes, "not only...but", rule-of-three, trailing -ing clauses, vague attributions, "despite these challenges" endings). Use this whenever the user asks to draft, write, rewrite, polish, "humanize" or review any part of a paper, thesis chapter, journal submission or arXiv preprint, especially the ShadowCompact / MigrateKit paper for FGCS, JSA or IEEE TPDS, even if they only say "write the intro" or "make this sound less like AI".
---

# Human paper writing

This skill is for writing paper text that a reviewer would read as the work of a careful researcher: specific, measured, plain, and in the conventions of systems papers on LLM serving. The target is the ShadowCompact paper (KV-cache-aware context compaction for LLM agents; MigrateKit is only the testbed), first for **Future Generation Computer Systems**.

Why this matters: reviewers in 2026 have read a great deal of machine-generated prose, and they discount it. A paragraph full of "pivotal", "underscores" and "not only... but also" makes them doubt the results behind it. The underlying problem is not the words themselves. It is prose that sounds confident while saying little that can be checked. So the fix is mostly about content: concrete mechanisms, real numbers with baselines, named and cited prior work, one fixed term per concept. Avoiding the listed words is the last pass, not the first.

## Reference files (read when you reach that step)

- `references/systems_paper_style.md`: how the three competitor papers (Parallel Context Compaction, CliffCompaction, KVTether) structure each section, their voice, number conventions, captions. **Read before drafting any section.**
- `references/ai_signs.md`: the full catalogue of machine-writing patterns (from Wikipedia's *Signs of AI writing*, adapted to papers), with what to write instead, and the list of things that are *not* signs. **Read before revising.**
- `references/journal_requirements.md`: FGCS / JSA / TPDS rules (page limits, abstract ≤ 250 words, keywords, highlights ≤ 85 characters, required declarations). **Read when writing the abstract, highlights, keywords, back matter, or choosing a template.**
- `scripts/check_ai_patterns.py`: a linter for drafts. Run it on every section you produce.

## Where the facts come from

Every number, claim and citation must come from the project, never from memory or invention:
- results: `results*/**/summary.md`, `jobs.csv`, `gate1*.txt` (and what the user pastes);
- the method and its parts: `PROJECT_STATUS.md`, `EXPLAINED_SIMPLY.md`, the code in `migratekit/harness/compaction.py` and `loop.py`;
- prior work and their numbers: `RELATED_WORK_AND_METRICS.md` and `PAPER_PLAN.md`. Numbers marked † there came from summaries; flag them for checking against the PDF.

If a number does not exist yet (an experiment has not run), write `\TODO{number from E2: JCT shadow vs blocking}`. Do not write a plausible-looking number. Invented numbers or references in a submitted paper are research misconduct, and they are also the easiest way for a reviewer to spot generated text.

## Workflow

1. **Collect the facts for the section first.** List the mechanisms, numbers (with baseline, aggregation, hardware), and citations it needs. If something is missing, ask or leave a `\TODO`.
2. **Outline in moves, not sentences.** For an introduction, for example: workload with a number → the cost we target → why existing approaches leave it → what ShadowCompact does → results preview → contributions. `systems_paper_style.md` gives the moves for each section.
3. **Draft plainly.** Write it the way you would explain it to a colleague who knows systems: subject, verb, the fact. Then add only the qualifications the reader needs.
4. **Revise against the content signs** in `ai_signs.md` §1: is each significance claim backed by a number? Each "prior work" claim by a citation? Each term used the same way every time?
5. **Run the checker** and fix every HIGH hit; judge each MED/LOW hit (keep technical uses such as "key-value", "robust estimator"):
   ```bash
   python .claude/skills/human-paperwriting/scripts/check_ai_patterns.py paper/sections/intro.tex
   ```
6. **Read it aloud (mentally) once.** Uniform sentence lengths, a connector on every sentence, or a triplet in every paragraph are the rhythm tells the script only partly catches. Break the pattern where it shows.
7. **Report back** with the text, the checker summary (counts), and a short list of the `\TODO`s and unverified (†) numbers.

## Core rules, with the reason for each

**Say the mechanism and the number, not the importance.** "Pre-warming cuts resume TTFT from 35.5 s to 3.0 s at 8K tokens (T4, Qwen3-8B-AWQ)" persuades; "a pivotal improvement in responsiveness" does not, and it is the single most recognisable machine pattern.

**Every number carries its baseline and aggregation.** "by 27.4% on average relative to blocking compaction", "up to 11.7×", "p99". A bare "significantly faster" invites the reviewer to ask by how much and compared with what. Use percentage points for differences between rates, % for relative change, one decimal, × for ratios.

**Name and cite, or cut.** "Recent work has explored..." without a citation reads as filler. "KVTether [9] reclaims dead KV after compaction but does not decide when to compact" is a positioning sentence a reviewer can check.

**One term per concept, repeated.** Synonym-cycling (the agent / the system / our framework / the approach) is a machine habit and confuses readers about whether you mean different things. Fix terms early: compaction, prefix cache, prefill, TTFT, JCT, tool wait, warm-up request, resume call, blocking compaction, shadow compaction, ShadowCompact.

**Plain verbs and the copula.** "is", "has", "uses", "reduces", "measures". Not "serves as", "boasts", "leverages", "utilizes".

**No em dashes in prose.** Use a colon, parentheses, a comma, or a second sentence. In LaTeX this also means no `---`. En dashes in ranges (`51--62\%`) are fine. Keep a full range of punctuation; replacing every dash with a full stop produces the choppy rhythm that newer models show.

**Vary sentence length on purpose.** A long sentence that explains a mechanism, then a short one that states the result. "We never compact a compaction." (CliffCompaction) works because it is short and flat.

**Hedge interpretations, not measurements.** Measured: state it. Interpreted or generalised: "suggests", "in our setting", "we expect". Do not wrap results in disclaimers ("this does not by itself establish...").

**State limitations as limitations.** A short Limitations section with each limitation and what it bounds. Never the "Despite these challenges, X continues to..." formula, and never a "Challenges and Future Directions" heading.

**No summaries of what was just said.** No "In summary", "Overall", "In conclusion" openers. End a paragraph on its last new fact or on the bridge to the next section.

**No residue.** No chatbot phrases, no bracketed placeholders, no Markdown in LaTeX, no bold in running text (only `\paragraph{Label.}` run-ins), straight quotes in source.

## Example: one paragraph, before and after

Before (typical generated text):
> In the rapidly evolving landscape of LLM agents, context compaction plays a pivotal role in ensuring efficient long-horizon execution. However, it is not just a memory optimization — it fundamentally reshapes serving performance, highlighting the intricate interplay between latency and cache reuse. Additionally, existing approaches face several challenges, underscoring the need for robust, scalable, and efficient solutions.

After:
> A coding agent that runs for hours must compact its context: it replaces old turns with a short note so the prompt fits the model's window. The compaction itself is cheap. The call after it is not, because the compacted prompt no longer matches the cached prefix, and the server prefills it from scratch. On our T4 setup that resume call took 35.5 s at 8K tokens, compared with 3.0 s when the same context was already cached. Cim et al. [12] report that blocking compaction takes 51–62% of end-to-end time in their agents; their parallel design shortens the stall but keeps it on the critical path.

What changed: the mechanism is stated; each claim has a number with its condition; prior work is named and cited; no significance adjectives, no em dash, no "not just", no triplet, no trailing -ing clause.

## Section checklists

Use `systems_paper_style.md` for the full conventions. The short form:

- **Abstract** (≤ 250 words, aim 180–230): context → problem → gap → "We present ShadowCompact, a ..." → mechanism → 2–4 results with baselines → release. No citations, abbreviations defined.
- **Introduction:** open with the workload and a number; name the cost precisely; why existing work leaves it; ShadowCompact in one appositive; results preview; numbered contributions (what we built and measured).
- **Background and motivation:** measurements before design; label observations and give each a one-sentence implication.
- **Design:** challenges mapped to mechanisms; obvious alternatives ruled out first; algorithm or figure where it saves words.
- **Evaluation:** setup (GPU, vLLM version, model, workloads, baselines, metrics with reasons, N runs); one subsection per question; matched conditions stated; ablation (w/o warm-up); overhead; mean ± CI.
- **Related work:** themed `\paragraph{}`s; each names systems with citations, says what they lack for this problem, one positioning sentence.
- **Limitations:** emulated test latency (and the sweep), one GPU type, 8–14B models, generated repos.
- **Conclusion:** one paragraph, the key numbers, one forward sentence.
- **Highlights (FGCS):** 3–5 bullets, each ≤ 85 characters including spaces; count them.
- **Back matter (Elsevier):** CRediT, competing interests, funding, data availability (GitHub + Zenodo DOI), and the declaration of generative AI use (required when AI tools helped; template in `journal_requirements.md`).
