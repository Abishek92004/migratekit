"""Draws the evaluation figures of the paper from the raw results.

    python -m scripts.make_figures             (needs matplotlib)
Writes paper/figures/{resume,wait,ttft_ccdf,kv,context,uncached,breakdown}.pdf, and PNG
previews with --png <dir>.

Reads trace.jsonl and server.jsonl under results_kaggle/ and results_modal/ (gitignored; backed
up as migratekit_results_backup_20261205.zip). The numbers match the summary.md tables, since
both use migratekit/analysis/summarize.py. Fig. 1 is scripts/make_fig_timeline.py and the
system overview is scripts/make_fig_overview.py.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from migratekit.analysis.summarize import mean_ci, resume_calls  # noqa: E402
from migratekit.tracing import read_events  # noqa: E402

COLOR = {"blocking": "#e6550d", "shadow_nowarm": "#969696", "shadow": "#3182bd", "none": "#252525"}
LABEL = {"blocking": "Blocking", "shadow_nowarm": "ShadowCompact w/o warm-up",
         "shadow": "ShadowCompact", "none": "No compaction"}
POLICIES = ["blocking", "shadow_nowarm", "shadow"]

T4_RUNS = [("1 agent", "results_kaggle/s2/e2"), ("2 agents", "results_kaggle/s3/e3_c2"),
           ("4 agents", "results_modal/s5/e3m_c4")]
A10G_RUNS = [("1 agent", "results_modal/a10g_e2/e2_14b"),
             ("1 agent, 200 steps", "results_modal/a10g_e2b/success_14b"),
             ("4 agents", "results_modal/a10g_e3/e3_14b_c4"),
             ("6 agents", "results_modal/a10g_e3/e3_14b_c6")]
WAITS = [0, 5, 15, 30]


def events(exp: str, policy: str) -> list:
    out = []
    for p in sorted(Path(exp).glob(f"{policy}_r*/trace.jsonl")):
        out.extend(read_events(p))
    return out


def resume_ttft(exp: str, policy: str) -> tuple[float, float]:
    return mean_ci([c.ttft_s for _, c in resume_calls(events(exp, policy))
                    if c.ttft_s is not None])


def step_calls(evs: list) -> list:
    return [e for e in evs if e.type == "llm_call" and e.success and e.purpose == "step"]


def style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "pdf.fonttype": 42, "font.size": 7, "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2, "legend.frameon": False,
                         "hatch.linewidth": 0.4})


def tidy(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig_resume(out: Path) -> None:
    """Grouped bars: resume TTFT per setting and policy, with 95% CIs, one panel per GPU."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), gridspec_kw={"width_ratios": [3, 4]})
    width = 0.26
    for ax, runs, title in ((axes[0], T4_RUNS, "T4, Qwen3-8B"), (axes[1], A10G_RUNS, "A10G, Qwen3-14B")):
        for i, pol in enumerate(POLICIES):
            ms, cis = zip(*(resume_ttft(exp, pol) for _, exp in runs))
            xs = [k + (i - 1) * width for k in range(len(runs))]
            ax.bar(xs, ms, width, yerr=cis, color=COLOR[pol], edgecolor="#252525", linewidth=0.4,
                   error_kw={"elinewidth": 0.6, "capsize": 1.5}, label=LABEL[pol],
                   hatch="////" if pol == "shadow_nowarm" else None)
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels([name for name, _ in runs])
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_ylim(bottom=0)
        tidy(ax)
    axes[0].set_ylabel("resume TTFT (s)")
    axes[1].legend(loc="upper left", fontsize=6.5)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    fig.savefig(out)


def fig_wait(out: Path) -> None:
    """Resume TTFT against the extra wait after each test run (T4, three agents)."""
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    for pol, dx in (("blocking", -0.4), ("shadow", 0.4)):   # offset so the error bars don't overlap
        ms, cis = zip(*(resume_ttft(f"results_kaggle/s2/wait_{w}s", pol) for w in WAITS))
        ax.errorbar([w + dx for w in WAITS], ms, yerr=cis, color=COLOR[pol], marker="o", markersize=3, linewidth=0.9,
                    elinewidth=0.6, capsize=2, label=LABEL[pol])
    ax.set_xticks(WAITS)
    ax.set_xlabel("extra wait after each test run (s)")
    ax.set_ylabel("resume TTFT (s)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=6.5)
    tidy(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)


def fig_ttft_ccdf(out: Path) -> None:
    """Share of step calls whose TTFT exceeds x, under memory pressure, one panel per GPU."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.8))
    for ax, (title, exp) in zip(axes, (("T4, 4 agents", "results_modal/s5/e3m_c4"),
                                       ("A10G, 6 agents", "results_modal/a10g_e3/e3_14b_c6"))):
        for pol in POLICIES:
            ttft = sorted(e.ttft_s for e in step_calls(events(exp, pol)) if e.ttft_s is not None)
            n = len(ttft)
            ax.step(ttft, [1 - (k + 1) / n for k in range(n)], where="post", color=COLOR[pol],
                    linewidth=0.9, linestyle="--" if pol == "shadow_nowarm" else "-",
                    label=LABEL[pol])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 1)
        ax.axhline(0.01, color="#bdbdbd", linewidth=0.5, zorder=0)
        ax.text(ax.get_xlim()[0] * 1.15, 0.0115, "p99", fontsize=6, color="#737373", va="bottom")
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xlabel("TTFT of a step call (s)")
        tidy(ax)
    axes[0].set_ylabel("share of calls slower")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=6.5)
    fig.tight_layout(pad=0.3, w_pad=1.5, rect=(0, 0, 1, 0.9))
    fig.savefig(out)


def fig_kv(out: Path) -> None:
    """KV-cache usage over time with six agents on the A10G, one row per policy."""
    exp = Path("results_modal/a10g_e3/e3_14b_c6")
    fig, axes = plt.subplots(3, 1, figsize=(3.4, 2.5), sharex=True, sharey=True)
    for ax, pol in zip(axes, POLICIES):
        rows = [json.loads(line) for line in
                next(exp.glob(f"{pol}_r*/server.jsonl")).read_text(encoding="utf-8").splitlines()
                if line.strip()]
        t0 = rows[0]["ts"]
        t = [(r["ts"] - t0) / 60 for r in rows]
        kv = [100 * r["kv_usage"] for r in rows]
        k = 4                                      # 2 s moving average of the 0.5 s samples
        smooth = [sum(kv[max(0, i - k + 1):i + 1]) / len(kv[max(0, i - k + 1):i + 1])
                  for i in range(len(kv))]
        ax.fill_between(t, smooth, color=COLOR[pol], alpha=0.35, linewidth=0)
        ax.plot(t, smooth, color=COLOR[pol], linewidth=0.7)
        ax.axhline(100, color="#bdbdbd", linewidth=0.5, zorder=0)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 50, 100])
        ax.text(0.99, 0.92, LABEL[pol], transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        tidy(ax)
    axes[1].set_ylabel("KV-cache usage (%)")
    axes[-1].set_xlabel("time since the first job started (min)")
    fig.tight_layout(pad=0.3, h_pad=0.4)
    fig.savefig(out)


def fig_context(out: Path) -> None:
    """Prompt size of each step of one single-agent T4 job, with its compactions."""
    exp = "results_kaggle/s2/e2"
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.1), sharex=True, sharey=True)
    for ax, pol in zip(axes, ("blocking", "shadow")):
        evs = events(exp, pol)
        by_agent = defaultdict(list)
        for e in step_calls(evs):
            by_agent[e.agent_id].append(e)
        agent = max(by_agent, key=lambda a: sum(c.agent_id == a for c in evs if c.type == "compaction"))
        calls = sorted(by_agent[agent], key=lambda e: e.start_ts)
        ax.plot(range(1, len(calls) + 1), [c.prompt_tokens / 1000 for c in calls],
                color=COLOR[pol], linewidth=0.8)
        ax.axhline(16, color="#737373", linewidth=0.5, linestyle="--")
        ax.text(1, 16.4, "budget", fontsize=6, color="#737373", va="bottom")
        if pol == "shadow":
            ax.axhline(9.6, color="#737373", linewidth=0.5, linestyle=":")
            ax.text(1, 10.0, "60% of budget", fontsize=6, color="#737373", va="bottom")
        ax.text(0.99, 0.95, LABEL[pol], transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
        ax.set_ylim(0, 20)
        tidy(ax)
    axes[0].set_ylabel("prompt (K tokens)")
    axes[1].set_ylabel("prompt (K tokens)")
    axes[-1].set_xlabel("step")
    fig.tight_layout(pad=0.3, h_pad=0.4)
    fig.savefig(out)


SINGLE = {"T4, Qwen3-8B": ["results_kaggle/s2/e2"],
          "A10G, Qwen3-14B": ["results_modal/a10g_e2/e2_14b", "results_modal/a10g_e2b/success_14b",
                              "results_modal/a10g_e2c/success_14b_set2"]}


def fit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Least-squares line y = a + b x, and its R^2."""
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    ss_res = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return a, b, 1 - ss_res / ss_tot


def fig_uncached(out: Path) -> None:
    """Resume TTFT against the uncached tokens of the resume prompt, single-agent runs."""
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.75))
    for ax, (title, exps) in zip(axes, SINGLE.items()):
        xs, ys = [], []
        for pol in POLICIES:
            pts = [((c.prompt_tokens - c.cached_tokens) / 1000, c.ttft_s)
                   for exp in exps for _, c in resume_calls(events(exp, pol))
                   if c.ttft_s is not None and c.cached_tokens is not None]
            xs += [p[0] for p in pts]
            ys += [p[1] for p in pts]
            ax.scatter(*zip(*pts), s=5, color=COLOR[pol], alpha=0.75, linewidths=0,
                       marker="^" if pol == "shadow_nowarm" else "o", label=LABEL[pol])
        a, b, r2 = fit(xs, ys)
        x1 = max(xs)
        ax.plot([0, x1], [a, a + b * x1], color="#252525", linewidth=0.6)
        ax.text(0.04, 0.96, f"{b:.2f} s per 1K tokens\n$R^2$ = {r2:.3f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=6)
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("uncached tokens (K)")
        tidy(ax)
    axes[0].set_ylabel("resume TTFT (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=5.5, markerscale=1.6,
               handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0, 1, 0.88))
    fig.savefig(out)


def fig_breakdown(out: Path) -> None:
    """Mean time per job split into waiting for the first token, generating and tools."""
    runs = [("T4, 1 agent", "results_kaggle/s2/e2"), ("T4, 4 agents", "results_modal/s5/e3m_c4"),
            ("A10G, 6 agents", "results_modal/a10g_e3/e3_14b_c6")]
    parts = [("ttft", "waiting for first token", "#fdae6b"), ("gen", "generating output", "#9ecae1"),
             ("tool", "tools", "#d9d9d9")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.3), sharey=True)
    for ax, (title, exp) in zip(axes, runs):
        for row, pol in enumerate(reversed(POLICIES)):
            per_job = defaultdict(lambda: defaultdict(float))
            for e in events(exp, pol):
                if e.type == "llm_call" and e.purpose == "step":
                    t = e.ttft_s or 0.0
                    per_job[e.agent_id]["ttft"] += t
                    per_job[e.agent_id]["gen"] += e.end_ts - e.start_ts - t
                elif e.type == "tool_call":
                    per_job[e.agent_id]["tool"] += e.end_ts - e.start_ts
            left = 0.0
            for key, name, color in parts:
                v = sum(j[key] for j in per_job.values()) / len(per_job)
                ax.barh(row, v, left=left, height=0.62, color=color, edgecolor="#252525",
                        linewidth=0.4, label=name if row == 0 else None)
                left += v
        ax.set_yticks(range(len(POLICIES)))
        ax.set_yticklabels([LABEL[p] for p in reversed(POLICIES)])
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_xlabel("mean time per job (s)")
        tidy(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=6.5)
    fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0, 1, 0.84))
    fig.savefig(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--png", default=None, help="also write PNG previews to this folder")
    args = ap.parse_args()
    style()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in (("resume", fig_resume), ("wait", fig_wait), ("ttft_ccdf", fig_ttft_ccdf),
                       ("kv", fig_kv), ("context", fig_context), ("uncached", fig_uncached),
                       ("breakdown", fig_breakdown)):
        draw(out / f"{name}.pdf")
        if args.png:
            plt.savefig(Path(args.png) / f"{name}.png", dpi=250)
        plt.close("all")
        print(f"wrote {out / name}.pdf")


if __name__ == "__main__":
    main()
