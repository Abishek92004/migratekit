"""Draws Fig. 1 of the paper: one agent step that triggers a compaction, under blocking
compaction and under ShadowCompact.

    python -m scripts.make_fig_timeline        (needs matplotlib: pip install matplotlib)
Writes paper/figures/timeline.pdf, and a PNG preview with --png <path>.

The bars are drawn to scale. The durations below are means from the single-agent experiment
on the T4 (results_kaggle/s2/e2/summary.md, budget 16,000); keep the caption in
paper/sections/design.tex in step with them.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

TOOL_S = 11.4            # a test run: about 1.4 s of tests plus the 10 s emulated wait
COMPACT_S = 0.25         # rule-based compaction takes under 1 ms: drawn as a sliver over
                         # the start of the next bar, so it adds no time to either row
WARMUP_S = 7.06          # background work (compaction + warm-up), mean per compaction
RESUME_BLOCKING_S = 7.78  # resume TTFT after a blocking compaction (mean of 9)
RESUME_SHADOW_S = 2.09    # resume TTFT after a ShadowCompact compaction (mean of 11)

GREY, DARK = "#d9d9d9", "#252525"
ORANGE, BLUE, LIGHT_BLUE = "#fdbf86", "#9ecae1", "#deebf7"


def bar(ax, x0, width, y, h, color, text="", hatch=None, fs=6.5):
    ax.add_patch(Rectangle((x0, y - h / 2), width, h, facecolor=color, edgecolor=DARK,
                           linewidth=0.5, hatch=hatch))
    if text:
        ax.text(x0 + width / 2, y, text, ha="center", va="center", fontsize=fs)


def first_token(ax, x, y, h):
    ax.plot([x, x], [y - h / 2 - 0.08, y + h / 2 + 0.08], color=DARK, linewidth=1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures/timeline.pdf")
    ap.add_argument("--png", default=None, help="also write a PNG preview here")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "pdf.fonttype": 42, "hatch.linewidth": 0.4})
    fig, ax = plt.subplots(figsize=(3.5, 1.55))
    h, h_bg = 0.42, 0.28
    y_block, y_shadow, y_bg = 2.0, 1.1, 0.55

    # Blocking: the tool runs, then compaction and a cold prefill of the compacted context.
    bar(ax, 0, TOOL_S, y_block, h, GREY, "run_tests (tool wait)")
    end_block = TOOL_S + RESUME_BLOCKING_S
    bar(ax, TOOL_S, RESUME_BLOCKING_S, y_block, h, ORANGE,
        "resume: prefill whole\ncompacted context", fs=6)
    bar(ax, TOOL_S, COMPACT_S, y_block, h, DARK)
    first_token(ax, end_block, y_block, h)

    # ShadowCompact: compaction and warm-up run in a background thread during the tool call.
    bar(ax, 0, TOOL_S, y_shadow, h, GREY, "run_tests (tool wait)")
    end_shadow = TOOL_S + RESUME_SHADOW_S
    # The resume bar is too short to hold its label, so the label sits to its right.
    bar(ax, TOOL_S, RESUME_SHADOW_S, y_shadow, h, BLUE)
    first_token(ax, end_shadow, y_shadow, h)
    ax.text(end_shadow + 0.3, y_shadow, "resume: prefill\nnew tokens", ha="left", va="center",
            fontsize=6)
    bar(ax, 0, WARMUP_S, y_bg, h_bg, LIGHT_BLUE, "warm-up request", fs=6)
    bar(ax, 0, COMPACT_S, y_bg, h_bg, DARK)

    # The difference in time to first token.
    y_arrow = y_shadow + h / 2 + 0.16
    ax.annotate("", xy=(end_shadow, y_arrow), xytext=(end_block, y_arrow),
                arrowprops=dict(arrowstyle="<->", linewidth=0.6, color=DARK,
                                shrinkA=0, shrinkB=0))
    ax.text((end_shadow + end_block) / 2, y_arrow + 0.04,
            f"{end_block - end_shadow:.1f} s", ha="center", va="bottom", fontsize=6)

    ax.set_yticks([y_block, y_shadow, y_bg])
    ax.set_yticklabels(["Blocking", "ShadowCompact", "background thread"], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.3, end_block + 0.6)
    ax.set_ylim(0.2, 2.45)
    ax.set_xticks(range(0, int(end_block) + 1, 5))
    ax.tick_params(axis="x", labelsize=6.5, length=2)
    ax.set_xlabel("time since the tool call started (s)", fontsize=7, labelpad=1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.5)

    fig.tight_layout(pad=0.2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if args.png:
        fig.savefig(args.png, dpi=300)
    print(f"wrote {out}" + (f" and {args.png}" if args.png else ""))


if __name__ == "__main__":
    main()
