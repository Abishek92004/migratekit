"""Context compaction for the agent loop, including ShadowCompact.

Compaction shrinks the history when it gets long. Every cached token after the
first changed message is then useless, so the next call re-prefills the whole new
context. The policies here differ in *when* that cost is paid:

  NoCompaction        never compacts (the context grows until the budget stops the run)
  BlockingCompaction  compacts right before a call once the context passes a budget;
                      the agent waits for any summary and the next call starts cold
  ShadowCompaction    compacts *during a long tool wait* (e.g. run_tests), triggered by
                      context size or server KV pressure, then pre-fills ("warms") the
                      compacted context so the next call finds it cached

All strategies are append-only at the front: the system prompt, tool list and task
message are never touched, so that prefix stays cached across every compaction.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any



NOTE_PREFIX = "[Compacted notes on your earlier work in this task]\n"
SUMMARY_SYSTEM = (
    "You compress an agent's working history. Write terse notes (under 250 words): "
    "files read and what matters in them, edits made, test results and errors still open. "
    "No tool calls."
)


def estimate_tokens(obj: Any) -> int:
    """Rough token count (about 4 characters per token); good enough for triggers."""
    return len(obj if isinstance(obj, str) else json.dumps(obj, default=str)) // 4


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + f"...[{len(text) - limit} more chars]"


def split_for_compaction(messages: list[dict[str, Any]], keep_last_turns: int):
    """(task message, older messages, recent messages). The recent part starts at an
    assistant turn so every tool result keeps the tool call it answers."""
    task, body = messages[0], messages[1:]
    starts = [i for i, m in enumerate(body) if m["role"] == "assistant"]
    if len(starts) <= keep_last_turns:
        return task, [], body
    cut = starts[-keep_last_turns] if keep_last_turns > 0 else len(body)
    return task, body[:cut], body[cut:]


def render_rules(old: list[dict[str, Any]], max_result_chars: int = 300) -> str:
    """Rule-based notes (no LLM): calls become signatures, outputs are cut short."""
    lines: list[str] = []
    for m in old:
        content = m["content"]
        if isinstance(content, str):
            lines.append(content.removeprefix(NOTE_PREFIX).strip())  # an earlier note
            continue
        for b in content:
            if b["type"] == "text" and b["text"].strip():
                lines.append("you said: " + _short(b["text"], max_result_chars))
            elif b["type"] == "tool_use":
                args = {k: (v if len(str(v)) <= 80 else f"<{len(str(v))} chars>")
                        for k, v in b["input"].items()}
                lines.append(f"you called {b['name']}({json.dumps(args)})")
            elif b["type"] == "tool_result":
                tag = "error" if b.get("is_error") else "result"
                lines.append(f"  {tag}: " + _short(b["content"], max_result_chars))
    return "\n".join(lines)


MAX_NOTE_CHARS = 3000   # notes keep only their newest lines, so they cannot pile up
MIN_SHRINK = 0.8        # a compaction must cut the history to at most 80% of its size


def compact_messages(
    messages: list[dict[str, Any]], keep_last_turns: int = 2, notes: str | None = None,
    max_note_chars: int = MAX_NOTE_CHARS,
) -> list[dict[str, Any]] | None:
    """[task, note, recent turns...], or None if there is nothing old enough to fold
    or the result would not be meaningfully smaller."""
    task, old, recent = split_for_compaction(messages, keep_last_turns)
    if not old:
        return None
    note = notes if notes is not None else render_rules(old)
    if len(note) > max_note_chars:
        note = "...[older notes dropped]\n" + note[-max_note_chars:].split("\n", 1)[-1]
    new = [task, {"role": "user", "content": NOTE_PREFIX + note}] + recent
    if estimate_tokens(new) > MIN_SHRINK * estimate_tokens(messages):
        return None
    return new


def summary_request(messages: list[dict[str, Any]], keep_last_turns: int):
    """LLM strategy: (system, messages) for the one call that writes the notes,
    or None if there is nothing old enough to fold."""
    task, old, _ = split_for_compaction(messages, keep_last_turns)
    if not old:
        return None
    transcript = render_rules(old, max_result_chars=1500)
    return SUMMARY_SYSTEM, [
        {"role": "user", "content": f"Task: {task['content']}\n\nHistory:\n{transcript}"}
    ]


class ToolDurationPredictor:
    """Running estimate of each tool's duration (exponential moving average)."""

    def __init__(self, priors: dict[str, float] | None = None, alpha: float = 0.5,
                 default_s: float = 0.1):
        self.est = dict({"run_tests": 5.0} if priors is None else priors)
        self.alpha = alpha
        self.default_s = default_s

    def predict(self, tool: str) -> float:
        return self.est.get(tool, self.default_s)

    def observe(self, tool: str, seconds: float) -> None:
        old = self.est.get(tool)
        self.est[tool] = seconds if old is None else self.alpha * seconds + (1 - self.alpha) * old


@dataclass
class CompactionPolicy:
    """Base class: never compacts."""
    name: str = "none"
    strategy: str = "rules"          # "rules" (no LLM) or "llm" (summary call)
    keep_last_turns: int = 2
    budget_tokens: int = 16_000
    warmup: bool = False
    predictor: ToolDurationPredictor = field(default_factory=ToolDurationPredictor)
    # Compact again only after the context has grown this much since the last
    # compaction. Without it, a budget below the context's floor (system + tools
    # + task + kept turns) compacts every step and wipes the agent's memory.
    min_growth: float = 1.25
    last_after_tokens: int | None = None

    def grown(self, ctx_tokens: int) -> bool:
        return self.last_after_tokens is None or ctx_tokens >= self.min_growth * self.last_after_tokens

    def before_call(self, ctx_tokens: int, pressure: float | None) -> str | None:
        """Trigger for a blocking compaction right before an LLM call."""
        return None

    def during_tools(self, ctx_tokens: int, predicted_wait_s: float,
                     pressure: float | None) -> str | None:
        """Trigger for a compaction hidden behind the tool calls about to run."""
        return None


class NoCompaction(CompactionPolicy):
    pass


@dataclass
class BlockingCompaction(CompactionPolicy):
    name: str = "blocking"

    def before_call(self, ctx_tokens, pressure):
        return "budget" if ctx_tokens > self.budget_tokens and self.grown(ctx_tokens) else None


@dataclass
class ShadowCompaction(CompactionPolicy):
    name: str = "shadow"
    warmup: bool = True
    soft_ratio: float = 0.6           # compact early, at 60% of the budget, if a wait allows
    min_wait_s: float = 2.0           # only waits at least this long are worth using
    pressure_threshold: float = 0.85  # KV usage that counts as memory pressure
    min_pressure_tokens: int = 4_000  # tiny contexts are not worth compacting

    def during_tools(self, ctx_tokens, predicted_wait_s, pressure):
        if predicted_wait_s < self.min_wait_s or not self.grown(ctx_tokens):
            return None
        if ctx_tokens >= self.soft_ratio * self.budget_tokens:
            return "budget_soft"
        if pressure is not None and pressure >= self.pressure_threshold \
                and ctx_tokens >= self.min_pressure_tokens:
            return "pressure"
        return None

    def before_call(self, ctx_tokens, pressure):
        # No wait came along in time: fall back to a blocking compaction.
        return "budget_hard" if ctx_tokens > self.budget_tokens and self.grown(ctx_tokens) else None


def make_policy(name: str, **kw) -> CompactionPolicy:
    """'none' | 'blocking' | 'shadow' | 'shadow_nowarm' (ablation: no cache pre-fill)."""
    if name == "none":
        return NoCompaction(**kw)
    if name == "blocking":
        return BlockingCompaction(**kw)
    if name == "shadow":
        return ShadowCompaction(**kw)
    if name == "shadow_nowarm":
        return ShadowCompaction(name="shadow_nowarm", warmup=False, **kw)
    raise ValueError(f"unknown compaction policy: {name}")
