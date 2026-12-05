"""Turns experiment outputs into the paper's numbers.

Reads results/<exp>/<policy>_r<k>/ folders (jobs.csv, trace.jsonl, server.jsonl)
written by scripts/run_load.py, and replay JSONL files from scripts/replay_traces.py.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from migratekit.tracing import read_events

# Two-sided 95% t critical values; above 30 degrees of freedom, 1.96 is close enough.
_T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26,
        10: 2.23, 12: 2.18, 15: 2.13, 20: 2.09, 25: 2.06, 30: 2.04}


def mean_ci(values: list[float]) -> tuple[float, float]:
    """(mean, half-width of the 95% confidence interval); half-width is nan for n < 2."""
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return math.nan, math.nan
    m = statistics.fmean(vals)
    if len(vals) < 2:
        return m, math.nan
    df = len(vals) - 1
    t = next((_T95[k] for k in sorted(_T95) if k >= df), 1.96)
    return m, t * statistics.stdev(vals) / math.sqrt(len(vals))


def percentile(values: list[float], q: float) -> float:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return math.nan
    k = (len(vals) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def fmt(m: float, ci: float = math.nan, digits: int = 1) -> str:
    if math.isnan(m):
        return "-"
    return f"{m:.{digits}f}" + ("" if math.isnan(ci) else f" ± {ci:.{digits}f}")


def _policy_of(folder: Path) -> str:
    return folder.name.rsplit("_r", 1)[0]


def load_jobs(exp: Path) -> dict[str, list[dict]]:
    by_policy: dict[str, list[dict]] = defaultdict(list)
    for f in sorted(exp.glob("*_r*/jobs.csv")):
        with f.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        _fill_crashed(rows, f.parent / "trace.jsonl")
        by_policy[_policy_of(f.parent)].extend(rows)
    return by_policy


def _fill_crashed(rows: list[dict], trace: Path) -> None:
    """A job that ends in an exception (for example a prompt past the context limit)
    is saved with 0 steps and 0 tokens. Count them from its trace instead."""
    crashed = {r["job_id"]: r for r in rows if r.get("error") and float(r["steps"] or 0) == 0}
    if not crashed or not trace.exists():
        return
    for r in crashed.values():
        r["steps"] = r["tokens_in"] = r["tokens_out"] = 0
    for e in read_events(trace):
        r = crashed.get(e.agent_id)
        if r is not None and e.type == "llm_call" and e.success and e.purpose == "step":
            r["steps"] += 1
            r["tokens_in"] += e.prompt_tokens
            r["tokens_out"] += e.completion_tokens or 0


def resume_calls(events: list) -> list[tuple]:
    """(compaction, the agent's first step call after it) for every compaction. That
    call is the one blocking compaction delays and pre-warming targets."""
    steps = defaultdict(list)
    for e in events:
        if e.type == "llm_call" and e.success and e.purpose == "step":
            steps[e.agent_id].append(e)
    out = []
    for c in (e for e in events if e.type == "compaction"):
        nxt = min((s for s in steps[c.agent_id] if s.start_ts >= c.end_ts),
                  key=lambda s: s.start_ts, default=None)
        if nxt is not None:
            out.append((c, nxt))
    return out


def trace_stats(paths: list[Path]) -> dict:
    ttft, prompt, cached_prompt, cached, shared = [], 0, 0, 0, 0
    comp_bg, comp_stall, comp_before, comp_after, warm_tokens = [], [], [], [], 0
    n_comp = n_overlapped = 0
    resume_ttft, resume_cached, resume_prompt = [], 0, 0
    job_ttft: dict[str, float] = defaultdict(float)   # time to first token summed over a job
    for p in paths:
        events = list(read_events(p))
        for c, call in resume_calls(events):
            n_overlapped += bool(c.overlapped)
            if call.ttft_s is not None:
                resume_ttft.append(call.ttft_s)
            if call.cached_tokens is not None:
                resume_cached += call.cached_tokens
                resume_prompt += call.prompt_tokens
        for e in events:
            if e.type == "llm_call" and e.success:
                if e.purpose == "warmup":
                    warm_tokens += e.prompt_tokens
                    continue
                if e.purpose != "step":
                    continue
                prompt += e.prompt_tokens
                shared += e.shared_prefix_tokens or 0
                if e.ttft_s is not None:
                    ttft.append(e.ttft_s)
                    job_ttft[f"{p}/{e.agent_id}"] += e.ttft_s
                if e.cached_tokens is not None:
                    cached += e.cached_tokens
                    cached_prompt += e.prompt_tokens
            elif e.type == "compaction":
                n_comp += 1
                comp_bg.append(e.bg_s or 0.0)
                comp_stall.append(e.stall_s or 0.0)
                comp_before.append(e.tokens_before)
                comp_after.append(e.tokens_after)
    bg_total = sum(comp_bg)
    return {
        "step_prompt_tokens": prompt,
        "theoretical_reuse": shared / prompt if prompt else math.nan,
        "cache_hit_ratio": cached / cached_prompt if cached_prompt else math.nan,
        "recomputed_tokens": (cached_prompt - cached) if cached_prompt else math.nan,
        "ttft_p50": percentile(ttft, 0.5),
        "ttft_p99": percentile(ttft, 0.99),
        "compactions": n_comp,
        "compaction_bg_s": statistics.fmean(comp_bg) if comp_bg else math.nan,
        "compaction_stall_s": statistics.fmean(comp_stall) if comp_stall else math.nan,
        "stall_hidden": 1 - sum(comp_stall) / bg_total if bg_total else math.nan,
        "tokens_before": statistics.fmean(comp_before) if comp_before else math.nan,
        "tokens_after": statistics.fmean(comp_after) if comp_after else math.nan,
        "warmup_tokens": warm_tokens,
        "overlapped_share": n_overlapped / n_comp if n_comp else math.nan,
        "resume_ttft": mean_ci(resume_ttft),
        "resume_ttft_p50": percentile(resume_ttft, 0.5),
        "resume_cached": resume_cached / resume_prompt if resume_prompt else math.nan,
        "ttft_per_job": mean_ci(list(job_ttft.values())),
    }


def server_stats(paths: list[Path]) -> dict:
    kv, hit_rates, preempt = [], [], []
    for p in paths:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            continue
        kv += [r["kv_usage"] for r in rows if r.get("kv_usage") is not None]
        first, last = rows[0], rows[-1]
        if first.get("prefix_queries") is not None and last.get("prefix_queries") is not None:
            dq = last["prefix_queries"] - first["prefix_queries"]
            if dq > 0:
                hit_rates.append((last["prefix_hits"] - first["prefix_hits"]) / dq)
        if first.get("preemptions") is not None and last.get("preemptions") is not None:
            preempt.append(last["preemptions"] - first["preemptions"])
    return {
        "kv_usage_mean": statistics.fmean(kv) if kv else math.nan,
        "kv_usage_max": max(kv) if kv else math.nan,
        "server_hit_rate": statistics.fmean(hit_rates) if hit_rates else math.nan,
        "preemptions": sum(preempt) if preempt else math.nan,
    }


def summarize_experiment(exp: str | Path) -> str:
    exp = Path(exp)
    jobs = load_jobs(exp)
    lines = [f"# Results: {exp.name}", "",
             "| policy | jobs | success | JCT s (mean ± 95% CI) | steps | tokens in | compactions/job |",
             "|---|---|---|---|---|---|---|"]
    for policy, rows in jobs.items():
        ok = sum(r["success"] == "True" for r in rows)
        jct = mean_ci([float(r["jct_s"]) for r in rows])
        steps = mean_ci([float(r["steps"]) for r in rows])
        tok = mean_ci([float(r["tokens_in"]) for r in rows])
        comp = mean_ci([float(r["compactions"]) for r in rows])
        lines.append(f"| {policy} | {len(rows)} | {ok}/{len(rows)} ({100 * ok / len(rows):.0f}%) "
                     f"| {fmt(*jct)} | {fmt(*steps)} | {fmt(*tok, digits=0)} | {fmt(*comp)} |")

    lines += ["", "| policy | cache hit (server) | prefix reuse (theory) | TTFT p50 / p99 s "
              "| compaction bg s | stall s | stall hidden | tokens before → after |",
              "|---|---|---|---|---|---|---|---|"]
    for policy in jobs:
        folders = sorted(exp.glob(f"{policy}_r*"))
        t = trace_stats([f / "trace.jsonl" for f in folders if (f / "trace.jsonl").exists()])
        lines.append(
            f"| {policy} | {fmt(100 * t['cache_hit_ratio'])}% | {fmt(100 * t['theoretical_reuse'])}% "
            f"| {fmt(t['ttft_p50'], digits=2)} / {fmt(t['ttft_p99'], digits=2)} "
            f"| {fmt(t['compaction_bg_s'], digits=2)} | {fmt(t['compaction_stall_s'], digits=2)} "
            f"| {fmt(100 * t['stall_hidden'])}% "
            f"| {fmt(t['tokens_before'], digits=0)} → {fmt(t['tokens_after'], digits=0)} |")

    lines += ["", "| policy | compactions | overlapped a tool call | resume TTFT s (mean ± 95% CI) "
              "| resume TTFT p50 s | resume cached | warm-up prompt tokens | TTFT summed per job s |",
              "|---|---|---|---|---|---|---|---|"]
    for policy in jobs:
        folders = sorted(exp.glob(f"{policy}_r*"))
        t = trace_stats([f / "trace.jsonl" for f in folders if (f / "trace.jsonl").exists()])
        lines.append(
            f"| {policy} | {t['compactions']} | {fmt(100 * t['overlapped_share'])}% "
            f"| {fmt(*t['resume_ttft'], digits=2)} | {fmt(t['resume_ttft_p50'], digits=2)} "
            f"| {fmt(100 * t['resume_cached'])}% | {t['warmup_tokens']} "
            f"| {fmt(*t['ttft_per_job'], digits=0)} |")

    servers = {p: sorted(exp.glob(f"{p}_r*/server.jsonl")) for p in jobs}
    if any(servers.values()):
        lines += ["", "| policy | KV usage mean / max | server prefix hit rate | preemptions |",
                  "|---|---|---|---|"]
        for policy, paths in servers.items():
            s = server_stats(paths)
            lines.append(f"| {policy} | {fmt(100 * s['kv_usage_mean'])}% / {fmt(100 * s['kv_usage_max'])}% "
                         f"| {fmt(100 * s['server_hit_rate'])}% | {fmt(s['preemptions'], digits=0)} |")
    return "\n".join(lines) + "\n"


def summarize_replay(paths: list[str | Path]) -> str:
    lines = ["| replay file | calls | failed | TTFT p50 / p99 s | latency mean s | cache hit | JCT s |",
             "|---|---|---|---|---|---|---|"]
    for p in paths:
        rows = [json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]
        calls = [r for r in rows if "call" in r]
        ok = [r for r in calls if r.get("ok")]
        cached = [r for r in ok if r.get("cached_tokens") is not None]
        hit = (sum(r["cached_tokens"] for r in cached) / sum(r["prompt_tokens"] for r in cached)
               if cached else math.nan)
        jct = mean_ci([r["jct_s"] for r in rows if r.get("job_done")])
        lines.append(
            f"| {Path(p).name} | {len(calls)} | {len(calls) - len(ok)} "
            f"| {fmt(percentile([r['ttft_s'] for r in ok], 0.5), digits=2)} / "
            f"{fmt(percentile([r['ttft_s'] for r in ok], 0.99), digits=2)} "
            f"| {fmt(statistics.fmean([r['latency_s'] for r in ok]) if ok else math.nan, digits=2)} "
            f"| {fmt(100 * hit)}% | {fmt(*jct)} |")
    return "\n".join(lines) + "\n"
