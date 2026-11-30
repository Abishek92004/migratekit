# Target journal requirements

Read from the official pages on 30 Nov 2026. Re-check the page before submitting, because these rules change.

## Future Generation Computer Systems (FGCS), Elsevier: first choice

Source: sciencedirect.com/journal/future-generation-computer-systems/publish/guide-for-authors

- **Scope:** distributed systems, collaborative environments, HPC, Big Data, grids, clouds and IoT. The scope lists include "scaling and performance theory" and resource management.
  - LLM-serving infrastructure fits under this distributed/HPC systems umbrella.
  - Frame the paper as **serving-system efficiency for distributed AI agent workloads**, not as an NLP paper.
- **Length:** a Full Length Article is **strictly double column, single spaced, at most 18 pages**, including figures, tables and references. Longer manuscripts are returned without review.
- **Abstract:** at most **250 words**. It must:
  - state the purpose, the procedures, and the main findings (with significance where applicable),
  - stand alone, without references,
  - avoid non-standard abbreviations, or define them.
- **Keywords:** **6–10**, in English. Avoid multi-word keywords joined by "and" or "of".
- **Highlights:** **required.**
  - 3–5 bullet points, each **at most 85 characters including spaces**.
  - Submitted as a separate editable file with "highlights" in the file name.
- **References:** numbered in square brackets in order of appearance, e.g. "as demonstrated [3,6]". Journal names follow LTWA abbreviations. Use the `elsarticle` LaTeX class with `elsarticle-num` style.
- **Files:** `.tex` source. Double-column formatting is allowed only for LaTeX submissions. A PDF is not an acceptable source file.
- **Title page:**
  - a concise title, avoiding abbreviations where possible;
  - full author names;
  - affiliations with superscript letters;
  - the corresponding author's email.
  - ORCID is required, and the corresponding author's ORCID must be visible.
- **Required back matter:**
  - **CRediT author contributions:** Conceptualization, Data curation, Formal analysis, Funding acquisition, Investigation, Methodology, Project administration, Resources, Software, Supervision, Validation, Visualization, Writing – original draft, Writing – review & editing.
  - **Declaration of competing interests.**
  - **Funding** statement. If there was no funding, say "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."
  - **Research data (Option C):** deposit the data in a repository and link it at submission, or explain why it cannot be shared. For us, this means GitHub plus a Zenodo DOI for the code and traces.
  - **Declaration of generative AI use** (required if AI tools were used). It goes in a new section before the references, titled "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process". The template statement is: "During the preparation of this work the author(s) used [NAME OF TOOL/SERVICE] to [REASON]. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the publication."
    - Elsevier: AI tools may support authors but must not replace their critical thinking. Authors must check every AI-produced output, including references.
    - AI tools must not be listed as authors.
- **Preprints:** allowed. Posting to arXiv does not count as prior publication, and SSRN posting is offered at submission.
- **Review:** single anonymised, with at least two reviewers.

## Journal of Systems Architecture (JSA), Elsevier: second choice, but check the fit

Source: sciencedirect.com/journal/journal-of-systems-architecture/publish/guide-for-authors

- **Scope:** "Journal of Systems Architecture: Embedded Software Design".
  - It covers design and architecture of **embedded systems and software**, from microarchitecture to system software. It includes real-time systems, operating systems, and parallel and distributed architectures.
  - **Warning:** the emphasis is embedded systems. GPU LLM serving is at the edge of this scope, so ask the advisor before choosing JSA.
- **Article types:** original research, review, short communication. No page limit is stated on the guide page.
- **Abstract:** at most 250 words, with the same rules as FGCS.
- **Keywords:** **1–7**.
- **Highlights:** encouraged, not required. Same format: 3–5 bullets, each at most 85 characters.
- **Graphical abstract:** encouraged.
- **Other rules:** the same numbered reference style, CRediT, competing interests, Option C research data, and generative-AI declaration as FGCS. Review is single anonymised.

## IEEE Transactions on Parallel and Distributed Systems (TPDS): stretch

Source: computer.org/csdl/journal/td, "Write for Us" → Author Information

- **Scope:** parallel and distributed systems; models of computation, parallel algorithms, scalability.
  - Recent TPDS issues include LLM-inference papers, for example "FlexKV: Resource-Efficient Remote KV Reuse for Low-Latency LLM Inference" and "Mix-or-Split: Latency-Aware Scheduling for Edge–Cloud LLM Inference". The topic fits.
- **Length:** a regular paper is **12 double-column pages**, including references and author biographies. Up to 18 pages may be submitted, but pages beyond 12 incur **Mandatory Overlength Page Charges**. Supplemental material goes in separate files.
- **Template:** IEEE Computer Society journal template (`IEEEtran`, `compsoc` option), found with the IEEE Template Selector.
- **Not read** (page not fetched): abstract word limit, keyword rules, AI-use policy. Check the IEEE Author Center before submitting. IEEE generally requires disclosure of AI-generated content in the acknowledgments section.

## What this means for writing

- Write to the FGCS shape: elsarticle, numbered references, sentence-case section titles, an abstract of at most 250 words, 6–10 keywords, and 3–5 highlights of at most 85 characters each.
- Write the highlights last, from the final numbers. Count characters; the checker does not count them.
- The AI-use declaration is a requirement, and it is not optional when AI tools were used. These style rules exist to make the writing *good*, specific, precise and verifiable. They do not hide how it was produced. The authors still own every claim and every citation.
