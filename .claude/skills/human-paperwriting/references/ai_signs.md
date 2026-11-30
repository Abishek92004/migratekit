# Signs of machine-written prose, adapted for research papers

Source: Wikipedia, *Signs of AI writing* (WikiProject AI Cleanup advice page, read 30 Nov 2026), plus academic boilerplate that reviewers flag. The Wikipedia page makes a point worth keeping in mind: **these are symptoms, not the disease.** The disease is prose that is generic, unverifiable and inflated. A paragraph that avoids every listed word but still says nothing specific is still bad. Fix the content, and most of these patterns disappear on their own.

The checker script (`scripts/check_ai_patterns.py`) finds many of these mechanically. The rest need a reading pass.

## Contents
1. Content-level signs (the serious ones)
2. Vocabulary
3. Sentence-level patterns
4. Formatting and punctuation
5. Chatbot residue and placeholders
6. Citations
7. What is NOT a sign (do not over-correct)

---

## 1. Content-level signs

**1.1 Puffing up significance.** The sentence claims a detail "represents", "marks", "plays a pivotal role in" or "contributes to the broader" something. In a paper this shows up as "a pivotal step toward efficient agent serving" or "underscoring the importance of cache-aware design".
*Instead:* say what the thing does and how much. "Pre-warming cuts resume TTFT from 35.5 s to 3.0 s at 8K tokens" makes the significance argument without the word significance.

**1.2 Superficial analysis in a trailing -ing clause.** The sentence ends with ", highlighting / underscoring / reflecting / ensuring / fostering / contributing to ...". The clause states an interpretation with no evidence behind it.
*Instead:* stop the sentence at the fact. If the implication matters, give it its own sentence and support it (a measurement, a citation, or a reason).

**1.3 Vague association.** "X is closely associated with Y", "in connection with". The writer knew there was a relationship but not which one.
*Instead:* name the relation: X causes Y, X is a component of Y, X is measured by Y.

**1.4 Vague attribution.** "Experts argue", "researchers have noted", "several studies show" with one citation or none.
*Instead:* "Cim et al. [12] measure compaction at 51–62% of end-to-end time." Name and cite, or cut.

**1.5 The "despite its challenges" outline.** A closing paragraph of the form "Despite its strengths, X faces several challenges... Despite these challenges, X continues to..." and headings like "Challenges and Future Directions" or "Future Outlook".
*Instead:* a Limitations section that states each limitation, why it matters for the claims, and what would remove it. Mentioning limitations is good. The formula is the problem.

**1.6 Disclaimers about evidence.** "Based on available information", "not widely documented", and the newer (mid-2026) forms: "should be treated as X rather than Y", "this does not by itself establish...".
*Instead:* in a paper, scope your claim precisely: "We measured this on one A10G with an 8B model; we did not test multi-GPU serving." That is honest scoping, not hedging.

**1.7 Over-attribution to sources.** Listing *that* something was covered or recorded instead of *what* it says ("as documented in industry reports and technical blogs").
*Instead:* report the content and cite it.

## 2. Vocabulary

One of these words alone means little. A cluster of them is one of the strongest signals. They co-occur, so where there is one, look for more.

**Flagged list (avoid in our prose):** additionally (sentence-initial), align with, boasts, bolster, crucial, deep dive, delve, emphasizing, enduring, enhance, foster, garner, highlight (verb), interplay, intricate/intricacies, key (as in "key role/insight"), landscape (abstract), meticulous, pivotal, robust (non-technical), showcase, tapestry, testament, underscore (verb), valuable, vibrant.

**Mid-2026 additions on the page:** challenge (overused), clearer, dependable, echoed, foster, leverage, matters, multifaceted, practical, prioritize, quietly, steady, universally.

**Academic hype the page does not list but reviewers hate:** realm, paradigm shift, game-changing, cutting-edge, groundbreaking, revolutionize, seamless, unlock, harness the power, plethora, myriad, a wide range of, remarkable, unprecedented, dramatically, novel (more than once).

**Stiff synonyms humans rarely use:** utilize (use), commence (start), endeavor (try), in order to (to), the fact that (that), a part of (part of).

**Elegant variation.** Older models had a repetition penalty, so they cycle synonyms for one referent: "the agent... the system... the framework... our approach... the solution". In a paper this is actively harmful, because readers assume a new word means a new thing. Pick one term per concept and repeat it.

## 3. Sentence-level patterns

**3.1 Negative parallelism.** "Not only X but also Y"; "X is not just A, it is B"; "It's not about A. It's about B"; and the reversed "Y rather than X" used for rhetoric rather than a real contrast.
*Instead:* state Y. If X is a real misconception, cite who holds it.

**3.2 Copula avoidance.** "serves as", "stands as", "functions as", "represents", "features", "offers" where "is" or "has" would do.
*Instead:* "The prefix cache is a hash table of KV blocks", not "serves as a repository".

**3.3 The rule of three.** Triplets of adjectives or short phrases ("scalable, efficient, and robust"). One triplet is normal. A triplet in every paragraph is a tic.
*Instead:* list as many items as are true. Two is fine. Four is fine.

**3.4 Throat-clearing.** "It is important to note that", "It should be noted that", "It is worth mentioning".
*Instead:* delete the preamble.

**3.5 Section-ending summaries.** "In summary, ...", "Overall, ...", "In conclusion, ..." restating the paragraph.
*Instead:* end on the last new fact or on the implication that leads into the next section.

**3.6 Uniform rhythm.** Every sentence 15–22 words, same structure, a connector in front ("Additionally", "Furthermore", "Moreover", "Notably"). The newest models also over-use short sentences and periods once em dashes were suppressed.
*Instead:* vary. A long sentence that carries a mechanism, then a five-word sentence with the result. Most sentences need no connector; the logic connects them.

## 4. Formatting and punctuation

- **Em dashes (—).** LLMs use them where people use commas, colons or parentheses, often with spaces around them and for punchy emphasis. In our paper: **no em dashes in prose.** In LaTeX that also means no `---`. Use a colon, parentheses, a comma or two sentences. En dashes for ranges (`51--62\%`) are correct and stay.
- **Boldface in running text.** Only for run-in paragraph labels (`\paragraph{Baselines.}`), never to emphasise words mid-sentence.
- **Inline-header bullet lists** ("**Speed:** ... **Cost:** ...") in the body. Papers use prose. Lists are for contributions or enumerated design steps.
- **Title Case vs sentence case.** Follow the template: Elsevier `elsarticle` papers use sentence case for section titles ("Experimental setup"); IEEE CS journals capitalise major words. Be consistent.
- **Curly quotes in LaTeX source.** Use ``` ``text'' ```.
- **Emoji, Markdown symbols (`**`, `#`) in LaTeX.** Never.

## 5. Chatbot residue and placeholders

- "Certainly!", "I hope this helps", "Let me know", "Here is a revised version", "As an AI language model".
- Placeholders: `[Your Name]`, `[citation needed]`, `[insert figure]`, `2026-XX-XX`, `INSERT_URL_HERE`, `example.com/...`.
- Procedural self-description that humans never write: "This section has been revised to ensure clarity while preserving the original meaning."
- *Rule:* any unfinished spot is written as `\TODO{...}`, which the checker flags and which renders in red. Never leave bracketed fill-ins.

## 6. Citations

LLM-written text fabricates references: plausible titles, real authors on wrong papers, DOIs that resolve to unrelated articles, book citations without pages.
- Cite only papers you have open, with the arXiv ID or DOI checked.
- Never cite a number you have not seen in the paper itself. Our `RELATED_WORK_AND_METRICS.md` marks numbers from summaries with †; check those in the PDF before using them.
- Remove tracking parameters from URLs (`utm_source=chatgpt.com`, `utm_source=openai`).

## 7. What is NOT a sign: don't over-correct

The page lists indicators that are unreliable. Chasing them makes writing worse.
- Correct grammar and a formal register are normal in papers.
- Transition words are fine in moderation. One "However" per paragraph is human.
- "Furthermore" or "thus" occasionally is fine. The problem is density.
- Technical uses of flagged words: "robust" in robust statistics, "key" in key-value cache or prefix key, "landscape" in a loss landscape, "highlight" as a noun in Elsevier "highlights" (the required bullet list). Keep these.
- Mentioning limitations or future work is good science. The formula is the sign, not the content.
- Do not replace every em dash with ever-shorter sentences. That pattern is itself becoming a tell. Use the full range of punctuation: colons, semicolons and parentheses.
