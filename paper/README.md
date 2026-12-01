# Paper: ShadowCompact (target: Future Generation Computer Systems)

## Compile
No LaTeX is installed on the laptop, so use **Overleaf** (free).
1. Zip this `paper/` folder.
2. In Overleaf, click **New Project → Upload Project** and choose the zip.
3. Set the compiler to **pdfLaTeX** and the main document to `main.tex`.

`elsarticle` is built into Overleaf.

## Status
| Section | File | State |
|---|---|---|
| Abstract | sections/abstract.tex | Draft. Gate 1 numbers are in; the E2/E3 results are TODO |
| 1 Introduction | sections/introduction.tex | Draft |
| 2 Background and motivation | sections/background.tex | Draft, with Table 1 (Gate 1) |
| 3 Design | sections/design.tex | Draft with Fig. 1 (timeline, from pilot means; redraw with E2 means) and Algorithm 1 |
| 4 Implementation | sections/implementation.tex | Draft with Table 2 (lines of code); only the source for real test-suite durations is TODO |
| 5 Evaluation | sections/evaluation.tex | 5.1 Setup drafted; results subsections wait for the Kaggle sessions (docs/KAGGLE_PLAN.md) |
| 6 Related work | sections/related.tex | Draft |
| 7 Limitations | sections/limitations.tex | Notes |
| 8 Conclusion | sections/conclusion.tex | Written last |
| Back matter | sections/declarations.tex | Fill in names, data DOI, and the AI-use statement |
| Highlights | highlights.txt | 4 of 5 done; each must be at most 85 characters |
| References | refs.bib | Complete the author lists marked TODO from arXiv |

## Rules
- **Every number has a source.** Each section file lists its sources in a comment at the top. Results come only from `results_kaggle/` (all experiments run on Kaggle T4s; see docs/KAGGLE_PLAN.md).
- **Mark missing items with `\TODO{...}`.** They render in red. Do not submit until none are left.
- **Check each section before committing:**
  `python .claude/skills/human-paperwriting/scripts/check_ai_patterns.py paper/sections/*.tex`
  Every HIGH hit apart from the open TODOs must be fixed.
- **Length:** at most 18 pages in double-column format, references included.
- **Figures** live in `figures/` and are drawn by scripts, never by hand. Fig. 1: `python -m scripts.make_fig_timeline` (needs `pip install matplotlib` on the laptop). Upload `figures/` to Overleaf together with `sections/`.
