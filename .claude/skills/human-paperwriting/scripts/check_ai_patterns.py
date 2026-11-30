"""Flags wording that reads as machine-written in a paper draft (.tex, .md or .txt).

    python check_ai_patterns.py paper/main.tex [more files] [--strict]

Every hit is a prompt to look again, not a verdict. Some words are fine in their
technical sense ("robust statistics", "key" in a key-value store); keep them when
they carry a precise meaning and you can say why. Exit code 1 if any HIGH hit
remains (or any hit at all with --strict), so it can gate a build.

Patterns come from Wikipedia's "Signs of AI writing" (WikiProject AI Cleanup),
adapted to scholarly prose, plus academic boilerplate that reviewers flag.
"""
from __future__ import annotations

import re
import statistics
import sys
from pathlib import Path

HIGH, MED, LOW = "HIGH", "MED", "LOW"

# (regex, severity, why, what to do instead)
WORDS: list[tuple[str, str, str, str]] = [
    # The vocabulary the Wikipedia guide lists as over-represented in LLM text.
    (r"\bdelv(e|es|ed|ing)\b", HIGH, "AI vocabulary", "examine, study, look at; or just say what you found"),
    (r"\btapestry\b", HIGH, "AI vocabulary", "delete; name the actual parts"),
    (r"\btestament\b", HIGH, "AI vocabulary", "state the evidence directly"),
    (r"\bpivotal\b", HIGH, "AI vocabulary", "say what depends on it, with a number"),
    (r"\bintricac(y|ies)\b|\bintricate\b", HIGH, "AI vocabulary", "name the specific complication"),
    (r"\binterplay\b", HIGH, "AI vocabulary", "say which variable affects which"),
    (r"\bmeticulous(ly)?\b", HIGH, "AI vocabulary", "describe the procedure instead of praising it"),
    (r"\bvibrant\b", HIGH, "AI vocabulary", "delete"),
    (r"\bshowcas(e|es|ed|ing)\b", HIGH, "AI vocabulary", "show, demonstrate, or state the result"),
    (r"\bunderscor(e|es|ed|ing)\b", HIGH, "AI vocabulary", "state the implication plainly"),
    (r"\bfoster(s|ed|ing)?\b", HIGH, "AI vocabulary", "say what it causes"),
    (r"\bgarner(s|ed|ing)?\b", HIGH, "AI vocabulary", "get, receive"),
    (r"\bbolster(s|ed|ing)?\b", HIGH, "AI vocabulary", "support, strengthen, or give the number"),
    (r"\bboasts?\b", HIGH, "AI vocabulary (= has)", "has"),
    (r"\bdeep dive\b", HIGH, "AI vocabulary", "analysis, study"),
    (r"\b(evolving|ever-evolving|rapidly evolving) landscape\b|\blandscape of\b", HIGH, "abstract 'landscape'", "name the field or the set of systems"),
    (r"\bin the realm of\b|\brealm\b", HIGH, "filler", "in, for"),
    (r"\bparadigm shift\b|\bgame[- ]chang(er|ing)\b|\bcutting[- ]edge\b|\bgroundbreaking\b|\brevolutioniz", HIGH, "hype", "delete; let the numbers carry the claim"),
    (r"\bseamless(ly)?\b", HIGH, "hype", "say what does not need changing (e.g. 'without modifying vLLM')"),
    (r"\bleverag(e|es|ed|ing)\b", MED, "AI vocabulary (mid-2026 list)", "use"),
    (r"\bharness(es|ed|ing)? the (power|potential)\b", HIGH, "hype", "use"),
    (r"\bunlock(s|ed|ing)?\b", MED, "hype", "enable, allow"),
    (r"\bmultifaceted\b", HIGH, "AI vocabulary", "list the facets or delete"),
    (r"\bnuanced?\b", MED, "AI vocabulary", "say what the distinction is"),
    (r"\benhanc(e|es|ed|ing|ement)\b", MED, "AI vocabulary", "improve, reduce, increase: with a number"),
    (r"\bcrucial(ly)?\b", MED, "AI vocabulary", "say why it matters, or delete"),
    (r"\bvital\b", MED, "AI vocabulary", "delete or explain"),
    (r"\bvaluable (insight|contribution|resource)s?\b|\bvaluable\b", MED, "AI vocabulary", "state the insight itself"),
    (r"\benduring\b", MED, "AI vocabulary", "delete"),
    (r"\balign(s|ed)? with\b", MED, "AI vocabulary", "matches, agrees with, follows"),
    (r"\bresonat(e|es|ed|ing)\b", HIGH, "AI vocabulary", "delete"),
    (r"\bholistic\b|\bsynerg(y|ies|istic)\b", MED, "buzzword", "be specific"),
    (r"\bcomprehensive\b", LOW, "often unearned", "say what is covered and what is not"),
    (r"\brobust(ly|ness)?\b", LOW, "AI vocabulary unless used technically", "keep only for robustness in the statistical/systems sense, and say to what"),
    (r"\bnotabl(e|y)\b", LOW, "filler adverb", "delete; if it is notable, the number shows it"),
    (r"\bkey (role|factor|insight|component|challenge)s?\b", MED, "generic 'key X'", "name it; 'key-value' and 'prefix key' are fine"),
    (r"\b(plays|play|played) a (crucial|pivotal|vital|key|significant|central) role\b", HIGH, "significance puffery", "say what it does"),
    (r"\b(stands|serves|acts|functions|operates) as\b", MED, "copula avoidance", "is"),
    (r"\bmark(s|ed)? a (shift|turning point|milestone)\b|\bsets? the stage\b", HIGH, "significance puffery", "delete"),
    (r"\b(paving|paves|pave) the way\b", HIGH, "cliché", "delete or name the follow-up work"),
    (r"\bshed(s|ding)? light on\b", MED, "cliché", "shows, explains"),
    (r"\b(clearer|dependable|steady|quietly|universally|echoed)\b", LOW, "mid-2026 AI vocabulary", "check it is the precise word"),
    (r"\bprioritiz(e|es|ed|ing)\b", LOW, "mid-2026 AI vocabulary", "fine in a scheduling sense; otherwise reword"),
    # Phrasing patterns
    (r"\bnot only\b[^.]{0,120}\bbut (also)?\b", HIGH, "negative parallelism 'not only...but'", "two plain claims, or keep the stronger one"),
    (r"\bit'?s not (just|merely|simply)\b|\bis not (just|merely|simply) [^.]{0,80}(,|;)\s*(it|but)\b", HIGH, "negative parallelism 'not just X, it's Y'", "state Y directly"),
    (r"\b(is|are|was|were) not (just|merely|simply|only)\b", MED, "'is not just X' framing", "say what it is"),
    (r"\brather than\b", LOW, "'Y rather than X' (fine for real contrasts)", "keep only when X is a real alternative a reader would expect"),
    (r"\b(it is|it's) (important|worth|crucial|essential) to (note|mention|remember|emphasize)\b", HIGH, "didactic disclaimer", "delete the preamble; state the fact"),
    (r"\bit (should|must) be noted that\b|\bnote that\b", MED, "throat-clearing", "delete; state the fact"),
    (r"\b(in conclusion|in summary|to summarize|overall,|to sum up)\b", MED, "section summary tic", "the Conclusion heading already says this; start with the finding"),
    (r"\bdespite (these|its|their|the) [^.]{0,60}(challenges|limitations)\b|\bfaces? (several|many|numerous|significant) challenges\b", HIGH, "outline-like 'despite challenges' formula", "state each limitation with its consequence"),
    (r"\bchallenges and (future|opportunities)\b|\bfuture (outlook|prospects)\b", HIGH, "formulaic heading", "'Limitations' or 'Discussion'"),
    (r"\b(experts|researchers|studies|observers|critics) (argue|suggest|have noted|agree|believe|report|show|have shown|find|found|indicate)\b(?![^.]{0,40}\[)", HIGH, "vague attribution without citation", "name the paper and cite it"),
    (r"\b(several|many|numerous) (studies|works|papers|sources)\b(?![^.]{0,60}(\\cite|\[))", MED, "unsupported 'many studies'", "cite them or say 'prior work [x,y]'"),
    (r"\b(is|are|was|were) (widely|commonly|often|closely) associated with\b|\bin (connection|association) with\b", HIGH, "vague association", "state the relation (uses, causes, is part of)"),
    (r"\b(highlighting|underscoring|emphasizing|reflecting|symbolizing|showcasing|demonstrating|illustrating|ensuring|fostering|contributing to)\b[^.]{0,80}\.", MED, "trailing -ing significance clause", "end the sentence at the fact; make the implication its own sentence with evidence"),
    (r"\bdoes not (by itself )?establish\b|\bshould be (treated|interpreted|viewed) as\b[^.]{0,80}\brather than\b", MED, "mid-2026 hedging disclaimer", "say what the data shows and what it does not, concretely"),
    (r"\b(based on|given) (the )?available (information|data|evidence)\b|\bnot widely (documented|available)\b", HIGH, "source-availability disclaimer", "delete; cite or measure"),
    (r"\b(I hope this helps|let me know|feel free|certainly!|of course!|great question)\b", HIGH, "chatbot residue", "delete"),
    (r"\bas an AI\b|\bas a (large )?language model\b|\bmy (last )?(training|knowledge) (update|cutoff)\b", HIGH, "chatbot residue", "delete"),
    (r"\[(your|insert|add|todo|citation needed|ref)[^\]]*\]|\bINSERT_[A-Z_]+\b|20\d\d-(XX|xx)-(XX|xx)", HIGH, "placeholder left in text", "fill it in or use \\TODO{} so the build catches it"),
    (r"\\TODO\{", HIGH, "open TODO", "resolve before submission"),
    (r"^\s*additionally,|(?<=\. )Additionally,", MED, "sentence-initial 'Additionally'", "start with the subject; or 'We also...'"),
    (r"\b(furthermore|moreover)\b", LOW, "connector (fine once in a while)", "most sentences need no connector"),
    (r"\b(utilize|utilizes|utilized|utilizing|utilization)\b", MED, "stiff synonym", "use"),
    (r"\b(in order to)\b", LOW, "wordy", "to"),
    (r"\b(a wide (range|array|variety) of|a diverse array of|a myriad of|plethora)\b", HIGH, "vague quantity", "give the count"),
    (r"\b(significant(ly)?)\b(?![^.]{0,60}(p\s*[<=]|\\pm|±|confidence|CI\b|statistic))", MED, "'significant' without a test", "give the number, or reserve for statistical significance"),
    (r"\bnovel\b", LOW, "overused in abstracts", "say what is new once, concretely"),
    (r"\b(remarkabl[ey]|impressive(ly)?|exceptional(ly)?|unprecedented|dramatic(ally)?|substantial(ly)?)\b", MED, "evaluative intensifier", "the number is the claim; drop the adjective"),
    (r"\butm_source=|contentReference\[oaicite|oaicite", HIGH, "chatbot citation artefact", "use the clean URL / real citation"),
]

PUNCT = [
    ("\u2014", HIGH, "em dash", "use a comma, colon, parentheses or a new sentence"),
    (" -- ", MED, "spaced double hyphen (renders as dash)", "rephrase"),
    ("---", MED, "triple hyphen (renders as em dash in LaTeX)", "rephrase"),
    ("\u201c", LOW, "curly quote", "LaTeX: ``...''; Markdown: straight quotes"),
    ("\u2019", LOW, "curly apostrophe", "straight apostrophe"),
]

TITLE_CASE_SKIP = {"a", "an", "the", "and", "or", "of", "for", "to", "in", "on", "with", "vs", "via", "by", "at"}


def strip_latex(line: str) -> str:
    line = re.sub(r"(?<!\\)%.*$", "", line)                       # comments
    line = re.sub(r"\\(cite[pt]?|ref|eqref|label|url|autoref|cref|Cref)\{[^}]*\}", " CITEREF ", line)
    return line


def headings(lines: list[str]) -> list[tuple[int, str]]:
    out = []
    for i, ln in enumerate(lines, 1):
        m = re.match(r"\s*\\(sub)*section\*?\{(.+?)\}", ln) or re.match(r"\s*#{1,6}\s+(.+)", ln)
        if m:
            out.append((i, m.groups()[-1]))
    return out


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\\])", text)
    return [p for p in parts if len(p.split()) >= 3]


def check(path: Path) -> list[tuple[str, int, str, str, str]]:
    raw = path.read_text(encoding="utf-8", errors="replace").splitlines()
    tex = path.suffix == ".tex"
    lines = [strip_latex(l) if tex else l for l in raw]
    hits = []
    in_verbatim = False
    for i, ln in enumerate(lines, 1):
        if re.search(r"\\begin\{(verbatim|lstlisting|minted|algorithmic)", ln) or ln.strip().startswith("```"):
            in_verbatim = not in_verbatim if ln.strip().startswith("```") else True
            continue
        if re.search(r"\\end\{(verbatim|lstlisting|minted|algorithmic)", ln):
            in_verbatim = False
            continue
        if in_verbatim:
            continue
        for rx, sev, why, fix in WORDS:
            for m in re.finditer(rx, ln, flags=re.IGNORECASE):
                hits.append((sev, i, m.group(0), why, fix))
        for s, sev, why, fix in PUNCT:
            if s in ln:
                hits.append((sev, i, s.strip() or s, why, fix))
        bold = len(re.findall(r"\\textbf\{|\*\*[^*]+\*\*", ln))
        if bold >= 2:
            hits.append((MED, i, f"{bold} bold spans", "boldface in running prose", "use bold only for run-in paragraph labels"))

    for i, h in headings(raw):
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z-]*", h)]
        caps = [w for w in words[1:] if w.lower() not in TITLE_CASE_SKIP and w[0].isupper() and not w.isupper()]
        if len(words) >= 3 and len(caps) >= max(2, int(0.6 * (len(words) - 1))):
            hits.append((LOW, i, h, "Title Case heading", "check the template: Elsevier uses sentence case; IEEE CS uses title case"))
        if re.search(r"\band\b", h) and re.search(r"(Challenges|Future|Legacy|Recognition|Impact)", h):
            hits.append((HIGH, i, h, "formulaic 'X and Y' heading", "a heading that names the content"))

    # Rule of three: "A, B, and C" with short items, counted per document.
    body = " ".join(lines)
    triples = re.findall(r"\b\w+(?: \w+){0,2}, \w+(?: \w+){0,2},? and \w+(?: \w+){0,2}\b", body)
    if len(triples) > max(3, len(sentences(body)) // 12):
        hits.append((MED, 0, f"{len(triples)} 'A, B, and C' lists", "rule-of-three habit",
                     "vary list lengths; use two items or four when that is the truth"))

    # Sentence rhythm: machine text tends to uniform 12-22 word sentences.
    lens = [len(s.split()) for s in sentences(body)]
    if len(lens) >= 15:
        sd = statistics.pstdev(lens)
        short = sum(1 for n in lens if n <= 8) / len(lens)
        if sd < 6:
            hits.append((MED, 0, f"sentence length sd={sd:.1f} (mean {statistics.mean(lens):.0f})",
                         "uniform sentence rhythm", "mix short declaratives with longer explanatory sentences"))
        if short < 0.05:
            hits.append((LOW, 0, f"{short:.0%} sentences of 8 words or fewer", "no short sentences",
                         "a few short, flat statements carry emphasis better than adjectives"))

    # Overused connectors per 1000 words.
    words_n = max(1, len(body.split()))
    conn = len(re.findall(r"\b(Additionally|Furthermore|Moreover|Notably|Importantly|Consequently|Thus|Hence)\b", body))
    if conn * 1000 / words_n > 6:
        hits.append((MED, 0, f"{conn} sentence connectors ({conn * 1000 / words_n:.1f}/1000 words)",
                     "connector-heavy", "let the logic carry the flow; cut most connectors"))
    return hits


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    strict = "--strict" in sys.argv
    if not args:
        sys.exit(__doc__)
    worst = 0
    for a in args:
        p = Path(a)
        hits = sorted(check(p), key=lambda h: ({HIGH: 0, MED: 1, LOW: 2}[h[0]], h[1]))
        n = {s: sum(1 for h in hits if h[0] == s) for s in (HIGH, MED, LOW)}
        print(f"== {p}: {n[HIGH]} high, {n[MED]} medium, {n[LOW]} low")
        for sev, line, text, why, fix in hits:
            where = f"line {line}" if line else "document"
            print(f"  [{sev}] {where}: '{text}' - {why}. Try: {fix}")
        if n[HIGH] or (strict and (n[MED] or n[LOW])):
            worst = 1
    sys.exit(worst)


if __name__ == "__main__":
    main()
