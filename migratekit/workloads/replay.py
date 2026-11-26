"""Trace replay: re-issue recorded agent LLM calls against a model server.

Each trajectory keeps its calls' prompt length, output length, shared prefix and
the gap between calls (tool time). Prompts are synthetic token IDs, so no model
or task is needed: what is replayed is the cache-relevant *shape* of the work.
That lets one GPU session measure 1, 4, 16 or 64 concurrent agents from the
same traces.

Limitation: the server caches the tokens it actually generated, while the replay
continues with fresh random tokens in their place. Outputs are small next to
prompts (hundreds vs tens of thousands of tokens), so this slightly
underestimates cache hits.
"""
from __future__ import annotations

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from migratekit.tracing import read_events

TOKEN_LOW, TOKEN_HIGH = 1000, 30000   # IDs valid in any vocabulary of 32k or more


@dataclass
class ReplayCall:
    prompt_tokens: int
    completion_tokens: int
    shared_prefix_tokens: int     # how much of the previous prompt this one reuses
    gap_s: float                  # idle time before this call (tool execution)


@dataclass
class Trajectory:
    agent: str
    calls: list[ReplayCall] = field(default_factory=list)


def trajectories_from_trace(path: str | Path) -> list[Trajectory]:
    """One trajectory per (run, agent), from successful step calls in order."""
    by_agent: dict[tuple[str, str], list] = {}
    for e in read_events(path):
        if e.type == "llm_call" and e.success and e.purpose == "step" and e.prompt_tokens:
            by_agent.setdefault((e.run_id, e.agent_id), []).append(e)
    out = []
    for (run_id, agent), events in by_agent.items():
        events.sort(key=lambda e: e.start_ts)
        t = Trajectory(f"{run_id}/{agent}")
        prev_end = None
        for e in events:
            t.calls.append(ReplayCall(
                prompt_tokens=e.prompt_tokens,
                completion_tokens=max(1, e.completion_tokens),
                shared_prefix_tokens=e.shared_prefix_tokens or 0,
                gap_s=0.0 if prev_end is None else max(0.0, e.start_ts - prev_end),
            ))
            prev_end = e.end_ts
        out.append(t)
    return out


def save_trajectories(trajs: list[Trajectory], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for t in trajs:
            f.write(json.dumps({"agent": t.agent, "calls": [asdict(c) for c in t.calls]}) + "\n")


def load_trajectories(path: str | Path) -> list[Trajectory]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Trajectory(d["agent"], [ReplayCall(**c) for c in d["calls"]]))
    return out


def next_prompt(history: list[int], call: ReplayCall, rng: random.Random) -> list[int]:
    """Reuse up to shared_prefix_tokens of the history, then fresh tokens."""
    shared = min(call.shared_prefix_tokens, len(history), call.prompt_tokens)
    fresh = [rng.randrange(TOKEN_LOW, TOKEN_HIGH) for _ in range(call.prompt_tokens - shared)]
    return history[:shared] + fresh


def _send(client: Any, model: str, prompt: list[int], max_tokens: int) -> dict:
    """One streamed /v1/completions request; returns timing and usage."""
    t0 = time.time()
    ttft = None
    usage = None
    stream = client.completions.create(
        model=model, prompt=prompt, max_tokens=max_tokens, stream=True,
        stream_options={"include_usage": True},
        extra_body={"ignore_eos": True},   # vLLM: always generate max_tokens
    )
    for chunk in stream:
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        if ttft is None and chunk.choices and chunk.choices[0].text:
            ttft = time.time() - t0
    details = getattr(usage, "prompt_tokens_details", None)
    latency = time.time() - t0
    return {
        "latency_s": latency,
        # A token can decode to empty text (e.g. half a character); then the first
        # visible text never arrives and latency is the closest measure.
        "ttft_s": ttft if ttft is not None else latency,
        "prompt_tokens": getattr(usage, "prompt_tokens", len(prompt)),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "cached_tokens": getattr(details, "cached_tokens", None) if details else None,
    }


def replay(
    trajs: list[Trajectory], client: Any, model: str, concurrency: int,
    out_path: str | Path, time_scale: float = 1.0, seed: int = 0,
    max_prompt_tokens: int | None = None, stagger_s: float = 0.0,
) -> list[dict]:
    """Replay trajectories with at most `concurrency` running at once.
    time_scale multiplies the recorded gaps (0 = no tool time)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    rows: list[dict] = []
    t_start = time.time()

    def run_one(i_traj):
        i, traj = i_traj
        delay = t_start + i * stagger_s - time.time()
        if delay > 0:
            time.sleep(delay)
        rng = random.Random(f"{seed}/{traj.agent}")
        history: list[int] = []
        job_t0 = time.time()
        for k, call in enumerate(traj.calls):
            if call.gap_s and time_scale:
                time.sleep(call.gap_s * time_scale)
            if max_prompt_tokens:
                call = ReplayCall(min(call.prompt_tokens, max_prompt_tokens), call.completion_tokens,
                                  min(call.shared_prefix_tokens, max_prompt_tokens), call.gap_s)
            prompt = next_prompt(history, call, rng)
            row = {"agent": traj.agent, "call": k, "start_ts": time.time(),
                   "expected_shared": min(call.shared_prefix_tokens, len(history))}
            try:
                row.update(_send(client, model, prompt, call.completion_tokens))
                row["ok"] = True
            except Exception as e:  # noqa: BLE001 - record and keep going
                row.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
            with lock:
                rows.append(row)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
            # The output becomes part of the next prompt's prefix (as fresh tokens).
            history = prompt + [rng.randrange(TOKEN_LOW, TOKEN_HIGH)
                                for _ in range(call.completion_tokens)]
        with lock:
            rows.append({"agent": traj.agent, "job_done": True, "jct_s": time.time() - job_t0})

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(run_one, enumerate(trajs)))
    return rows
