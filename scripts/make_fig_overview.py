"""Draws the system overview of the paper: the agent harness with ShadowCompact, and the
unmodified vLLM server it talks to.

    python -m scripts.make_fig_overview        (needs matplotlib)
Writes paper/figures/overview.pdf, and a PNG preview with --png <path>.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

DARK, GREY = "#252525", "#737373"
BLUE, LIGHT_BLUE, LIGHT = "#9ecae1", "#deebf7", "#f0f0f0"


def box(ax, x0, y0, x1, y1, text, color=LIGHT, dashed=False, fs=6.5, title=False):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="none" if dashed else color, edgecolor=GREY if dashed else DARK,
                                linewidth=0.6, linestyle="--" if dashed else "-"))
    if title:
        ax.text(x0 + 0.15, y1 - 0.12, text, ha="left", va="top", fontsize=fs, style="italic", color=GREY)
    else:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, pts, label=None, at=None, ha="center", va="bottom"):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=DARK, linewidth=0.6)
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=DARK,
                                linewidth=0.6, shrinkA=0, shrinkB=0))
    if label:   # a white background keeps the dashed container lines out of the label
        ax.text(*at, label, ha=ha, va=va, fontsize=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures/overview.pdf")
    ap.add_argument("--png", default=None, help="also write a PNG preview here")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.5, 2.45))

    box(ax, 0.1, 0.1, 6.25, 6.0, "agent harness (client)", dashed=True, title=True)
    box(ax, 6.95, 0.1, 9.9, 6.0, "vLLM (unmodified)", dashed=True, title=True)

    box(ax, 0.35, 4.2, 2.75, 5.2, "agent loop", fs=6)
    box(ax, 3.2, 4.2, 6.0, 5.2, "compaction policy\n(wait estimate,\nKV usage)", color=LIGHT_BLUE, fs=6)
    box(ax, 0.35, 2.3, 2.75, 3.3, "tools (run_tests,\nedit, read)", fs=6)
    box(ax, 3.2, 2.3, 6.0, 3.3, "background thread:\ncompact, then\nwarm up", color=BLUE, fs=6)
    box(ax, 3.2, 0.45, 6.0, 1.35, "metrics poller", color=LIGHT_BLUE, fs=6)
    box(ax, 7.15, 4.2, 9.7, 5.2, "chat API", fs=6)
    box(ax, 7.15, 2.3, 9.7, 3.3, "prefix cache\n(KV blocks)", fs=6)
    box(ax, 7.15, 0.45, 9.7, 1.35, "/metrics", fs=6)

    arrow(ax, [(1.55, 5.2), (1.55, 5.55), (8.42, 5.55), (8.42, 5.2)], "step calls", (5.0, 5.58))
    arrow(ax, [(1.55, 4.2), (1.55, 3.3)], "tool call", (1.65, 3.75), ha="left", va="center")
    arrow(ax, [(2.75, 4.9), (3.2, 4.9)])
    arrow(ax, [(4.6, 4.2), (4.6, 3.3)], "during a\ntool wait", (4.7, 3.75), ha="left", va="center")
    arrow(ax, [(6.0, 2.8), (7.15, 2.8)], "warm-up", (6.58, 2.88))
    arrow(ax, [(8.42, 4.2), (8.42, 3.3)], "prefill", (8.52, 3.75), ha="left", va="center")
    arrow(ax, [(7.15, 0.9), (6.0, 0.9)], "KV usage", (6.58, 0.98))
    arrow(ax, [(3.2, 0.9), (2.98, 0.9), (2.98, 4.5), (3.2, 4.5)])

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.1)
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if args.png:
        fig.savefig(args.png, dpi=250)
    print(f"wrote {out}" + (f" and {args.png}" if args.png else ""))


if __name__ == "__main__":
    main()
