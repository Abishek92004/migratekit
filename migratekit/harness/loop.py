"""The agent loop: call model, run tools, feed results back, repeat.

Optionally compacts the context (see compaction.py). With ShadowCompaction the
compaction and the cache pre-fill run in a background thread while the tools run.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from migratekit.tracing import CompactionEvent, LLMCallEvent, ToolCallEvent, Tracer

from .compaction import CompactionPolicy, compact_messages, estimate_tokens, summary_request
from .llm import LLMClient, LLMResponse
from .tools import ToolRegistry

FINAL_NOTE = (
    "\n\nThis is your final step. Do not call any tools. "
    "Give your best final answer now, using what you have learned."
)
# Small open models can get stuck sending the same tool call over and over (seen
# in the Kaggle pilot: one failing edit 51 times in a row). From the second repeat
# the result carries this note; at stuck_limit repeats the run stops as "stuck".
REPEAT_NOTE = (
    "\n\n[harness] You have made this exact call {n} times in a row. It will give the "
    "same result again. Do something different: read_file to see the file's current "
    "text, then edit what is actually there, or use write_file for the whole file."
)


@dataclass
class RunResult:
    final_text: str
    steps: int
    stop_reason: str            # "done" | "max_steps" | "token_budget" | "stuck"
    total_input_tokens: int
    total_output_tokens: int
    messages: list[dict[str, Any]]
    compactions: int = 0


def _hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()[:12]

def _flatten(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn the whole conversation into one plain-text message.

    Used on the final step so the model sees no tool-call structure to imitate.
    """
    lines: list[str] = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            lines.append(f"[{m['role']}] {content}")
            continue
        for b in content:
            if b["type"] == "text":
                lines.append(f"[assistant] {b['text']}")
            elif b["type"] == "tool_use":
                lines.append(f"[tool call] {b['name']}({json.dumps(b['input'])})")
            elif b["type"] == "tool_result":
                lines.append(f"[tool result] {b['content']}")
    transcript = "\n".join(lines)
    return [{
        "role": "user",
        "content": (
            "Here is the work done so far:\n\n" + transcript +
            "\n\nNow give your final answer in plain text. Do not call any tools."
        ),
    }]


def _is_retryable(e: Exception) -> bool:
    """Retry rate limits, server errors and network problems. Not 401/404.
    Also retry a rejected tool call (Groq: tool_use_failed, e.g. an invented tool
    name): it is a bad sample from the model, and a new sample is usually fine."""
    if "tool_use_failed" in str(e):
        return True
    status = getattr(e, "status_code", None)
    if status is None:
        return True
    return status == 429 or status >= 500


class _Background(threading.Thread):
    """Runs one function and keeps its result or exception."""

    def __init__(self, fn: Callable[[], Any]):
        super().__init__(daemon=True, name="shadow-compaction")
        self._fn = fn
        self.result: Any = None
        self.error: Exception | None = None

    def run(self) -> None:
        try:
            self.result = self._fn()
        except Exception as e:  # noqa: BLE001 - reported by the loop
            self.error = e


class AgentLoop:
    def __init__(
        self,
        client: LLMClient,
        tools: ToolRegistry,
        tracer: Tracer,
        run_id: str,
        agent_id: str,
        system: str,
        parent_agent_id: str | None = None,
        max_steps: int = 20,
        max_total_tokens: int = 200_000,
        checkpoint_path: str | Path | None = None,
        max_llm_retries: int = 3,
        retry_base_delay_s: float = 2.0,
        compaction: CompactionPolicy | None = None,
        pressure_fn: Callable[[], float | None] | None = None,
        repeat_warn: int = 2,
        stuck_limit: int = 6,
        finish_check: Callable[[], str | None] | None = None,
        max_finish_checks: int = 3,
    ):
        self.client = client
        self.tools = tools
        self.tracer = tracer
        self.run_id = run_id
        self.agent_id = agent_id
        self.system = system
        self.parent_agent_id = parent_agent_id
        self.max_steps = max_steps
        self.max_total_tokens = max_total_tokens
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.max_llm_retries = max_llm_retries
        self.retry_base_delay_s = retry_base_delay_s
        self.compaction = compaction
        self.pressure_fn = pressure_fn or (lambda: None)
        self._prev_prompt_tokens: int | None = None
        self._last_prompt_tokens: int | None = None  # size of the latest step prompt
        self._mark = 0                               # len(messages) at the latest step call
        self._extra_in = self._extra_out = 0         # tokens spent on warm-up/summary calls
        self.repeat_warn = repeat_warn
        self.stuck_limit = stuck_limit
        self._last_call: tuple[str, str] | None = None
        self._repeats = 0                            # identical tool calls in a row
        # Called when the agent stops on its own: None accepts the stop, a string is
        # sent back as a user message and the agent continues (at most
        # max_finish_checks times). The 8B pilot agents stopped after one module.
        self.finish_check = finish_check
        self.max_finish_checks = max_finish_checks
        self._finish_checks = 0

    # ---- checkpoints -------------------------------------------------
    def _save(self, messages: list[dict[str, Any]]) -> None:
        if not self.checkpoint_path:
            return
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.checkpoint_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(messages), encoding="utf-8")
        os.replace(tmp, self.checkpoint_path)  # atomic: never a half-written file

    def _load(self) -> list[dict[str, Any]] | None:
        if self.checkpoint_path and self.checkpoint_path.exists():
            return json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        return None

    # ---- one model request, with retries and tracing -----------------
    def _request(
        self, system: str, send: list[dict[str, Any]], tool_specs: list[dict[str, Any]],
        step: int, purpose: str = "step", max_tokens: int = 2048,
        shared_prefix: int | None = None,
    ) -> LLMResponse:
        last_err: Exception | None = None
        for attempt in range(self.max_llm_retries):
            start = time.time()
            try:
                resp = self.client.complete(system, send, tool_specs, max_tokens=max_tokens)
            except Exception as e:  # noqa: BLE001
                last_err = e
                self.tracer.emit(LLMCallEvent(
                    run_id=self.run_id, agent_id=self.agent_id,
                    parent_agent_id=self.parent_agent_id, step=step,
                    start_ts=start, end_ts=time.time(), success=False, error=str(e),
                    model=self.client.model, backend=self.client.backend,
                    prompt_tokens=0, completion_tokens=0, purpose=purpose,
                ))
                print(f"[{self.agent_id}] step {step}: LLM call failed "
                      f"({type(e).__name__}: {str(e)[:150]})", flush=True)
                if not _is_retryable(e):
                    raise
                time.sleep(self.retry_base_delay_s * (2 ** attempt))
                continue

            self.tracer.emit(LLMCallEvent(
                run_id=self.run_id, agent_id=self.agent_id,
                parent_agent_id=self.parent_agent_id, step=step,
                start_ts=start, end_ts=time.time(),
                model=self.client.model, backend=self.client.backend,
                prompt_tokens=resp.input_tokens,
                completion_tokens=resp.output_tokens,
                shared_prefix_tokens=shared_prefix,
                ttft_s=resp.ttft_s,
                cached_tokens=resp.cached_tokens,
                purpose=purpose,
                segment_hashes={
                    "system": _hash(system),
                    "tools": _hash(tool_specs),
                    "history": _hash(send),
                },
            ))
            return resp
        raise RuntimeError(f"LLM call failed after retries: {last_err}")

    def _call_llm(
        self, messages: list[dict[str, Any]], step: int, final: bool = False
    ) -> LLMResponse:
        # On the final step: no tools, plain-text history, explicit instruction.
        system = self.system + FINAL_NOTE if final else self.system
        tool_specs = [] if final else self.tools.specs()
        send = _flatten(messages) if final else messages
        # In an append-only loop, the whole previous prompt is the start of
        # this prompt, so those tokens are cache-reusable in principle.
        # (The flattened final step breaks that, so we record it as unshared.)
        resp = self._request(system, send, tool_specs, step,
                             shared_prefix=None if final else self._prev_prompt_tokens)
        self._prev_prompt_tokens = resp.input_tokens
        self._last_prompt_tokens = resp.input_tokens
        self._mark = len(messages)
        return resp

    # ---- compaction --------------------------------------------------
    def _ctx_tokens(self, messages: list[dict[str, Any]]) -> int:
        """Tokens the next prompt will have: the last measured prompt plus an
        estimate of what was appended since."""
        if self._last_prompt_tokens is None or self._mark > len(messages):
            return estimate_tokens(self.system) + estimate_tokens(self.tools.specs()) \
                + estimate_tokens(messages)
        return self._last_prompt_tokens + estimate_tokens(messages[self._mark:])

    def _compacted(self, messages: list[dict[str, Any]], step: int) -> list[dict[str, Any]] | None:
        policy = self.compaction
        if policy.strategy == "llm":
            req = summary_request(messages, policy.keep_last_turns)
            if req is None:
                return None
            resp = self._request(req[0], req[1], [], step, purpose="summary", max_tokens=600)
            self._extra_in += resp.input_tokens
            self._extra_out += resp.output_tokens
            return compact_messages(messages, policy.keep_last_turns, resp.text.strip() or None)
        return compact_messages(messages, policy.keep_last_turns)

    def _warm(self, compacted: list[dict[str, Any]], step: int) -> int:
        """Pre-fill the compacted context into the server's prefix cache. It uses the
        same system prompt and tools as the next step, so that call can reuse it."""
        resp = self._request(self.system, compacted, self.tools.specs(), step,
                             purpose="warmup", max_tokens=1)
        self._extra_in += resp.input_tokens
        self._extra_out += resp.output_tokens
        return resp.input_tokens

    def _emit_compaction(self, step: int, start: float, trigger: str, before: int,
                         after: int, overlapped: bool, warmed: bool, bg_s: float,
                         stall_s: float) -> None:
        self.compaction.last_after_tokens = after   # the next one waits for growth
        self.tracer.emit(CompactionEvent(
            run_id=self.run_id, agent_id=self.agent_id,
            parent_agent_id=self.parent_agent_id, step=step,
            start_ts=start, end_ts=time.time(),
            strategy=self.compaction.strategy, tokens_before=before, tokens_after=after,
            policy=self.compaction.name, trigger=trigger, overlapped=overlapped,
            warmed=warmed, bg_s=bg_s, stall_s=stall_s,
        ))

    def _maybe_blocking_compaction(self, messages, step):
        trigger = self.compaction.before_call(self._ctx_tokens(messages), self.pressure_fn())
        if not trigger:
            return messages, False
        before = self._ctx_tokens(messages)
        t0 = time.time()
        new = self._compacted(messages, step)
        if new is None:
            return messages, False
        dt = time.time() - t0
        self._emit_compaction(step, t0, trigger, before, estimate_tokens(self.system)
                              + estimate_tokens(self.tools.specs()) + estimate_tokens(new),
                              overlapped=False, warmed=False, bg_s=dt, stall_s=dt)
        self._prev_prompt_tokens = None   # the next prompt shares only system+tools+task
        self._last_prompt_tokens = None
        return new, True

    def _start_shadow(self, messages, calls, step) -> tuple[_Background, int, str] | None:
        policy = self.compaction
        wait = max(policy.predictor.predict(c.name) for c in calls)
        before = self._ctx_tokens(messages)
        trigger = policy.during_tools(before, wait, self.pressure_fn())
        if not trigger:
            return None
        snapshot = list(messages[:-1])    # everything before the pending tool calls

        def work():
            t0 = time.time()
            new = self._compacted(snapshot, step)
            warm = self._warm(new, step) if (new is not None and policy.warmup) else None
            return new, warm, t0, time.time() - t0

        bg = _Background(work)
        bg.start()
        return bg, before, trigger

    def _check_finish(self, step: int) -> dict[str, Any] | None:
        """The user message that sends the agent back to work, or None to let it stop.
        Traced like a tool call, since it takes time the job is charged for."""
        if self.finish_check is None or self._finish_checks >= self.max_finish_checks:
            return None
        t0 = time.time()
        text = self.finish_check()
        self.tracer.emit(ToolCallEvent(
            run_id=self.run_id, agent_id=self.agent_id,
            parent_agent_id=self.parent_agent_id, step=step,
            start_ts=t0, end_ts=time.time(), success=text is None,
            tool="finish_check", result_bytes=len((text or "").encode()),
        ))
        if text is None:
            return None
        self._finish_checks += 1
        return {"role": "user", "content": text}

    # ---- the loop ----------------------------------------------------
    def run(self, task: str) -> RunResult:
        messages = self._load() or [{"role": "user", "content": task}]
        # On resume, count earlier assistant turns so step numbers continue.
        step = sum(1 for m in messages if m["role"] == "assistant")
        total_in = total_out = 0
        compactions = 0
        final_text = ""

        def result(reason: str) -> RunResult:
            return RunResult(final_text, step, reason, total_in + self._extra_in,
                             total_out + self._extra_out, messages, compactions)

        while True:
            if step >= self.max_steps:
                return result("max_steps")
            if total_in + total_out >= self.max_total_tokens:
                return result("token_budget")

            final = step == self.max_steps - 1
            if self.compaction and not final:
                messages, did = self._maybe_blocking_compaction(messages, step)
                compactions += did

            resp = self._call_llm(messages, step, final=final)
            total_in += resp.input_tokens
            total_out += resp.output_tokens
            if not resp.tool_calls and not resp.text.strip():
                # Empty reply (seen with some open models): ask once more,
                # with tools hidden and a plain-text request. Some models call a
                # tool anyway and the server rejects it (Groq: tool_use_failed);
                # then ask again normally, with the tools available.
                try:
                    resp = self._call_llm(messages, step, final=True)
                except Exception as e:  # noqa: BLE001
                    if "tool_use_failed" not in str(e):
                        raise
                    resp = self._call_llm(messages, step)
                total_in += resp.input_tokens
                total_out += resp.output_tokens
            step += 1
            final_text = resp.text
            messages.append({"role": "assistant", "content": resp.content})

            if not resp.tool_calls:
                note = None if final else self._check_finish(step)
                self._save(messages if note is None else messages + [note])
                if note is None:
                    return result("max_steps" if final else "done")
                messages.append(note)
                continue

            shadow = None
            if self.compaction and step < self.max_steps - 1:
                shadow = self._start_shadow(messages, resp.tool_calls, step)

            results = []
            for call in resp.tool_calls:
                t0 = time.time()
                output, ok = self.tools.execute(call.name, call.input)
                t1 = time.time()
                key = (call.name, _hash(call.input))
                self._repeats = self._repeats + 1 if key == self._last_call else 1
                self._last_call = key
                if self._repeats >= self.repeat_warn:
                    output += REPEAT_NOTE.format(n=self._repeats)
                if self.compaction:
                    self.compaction.predictor.observe(call.name, t1 - t0)
                self.tracer.emit(ToolCallEvent(
                    run_id=self.run_id, agent_id=self.agent_id,
                    parent_agent_id=self.parent_agent_id, step=step,
                    start_ts=t0, end_ts=t1, success=ok,
                    error=None if ok else output,
                    tool=call.name,
                    arg_bytes=len(json.dumps(call.input).encode()),
                    result_bytes=len(output.encode()),
                ))
                results.append({
                    "type": "tool_result", "tool_use_id": call.id,
                    "content": output, "is_error": not ok,
                })
            results_msg = {"role": "user", "content": results}
            stuck = self._repeats >= self.stuck_limit

            if shadow is not None:
                bg, before, trigger = shadow
                w0 = time.time()
                bg.join()                       # any work left now is real stall
                stall = time.time() - w0
                if bg.error is None and bg.result[0] is not None:
                    new, warm, bg_start, bg_s = bg.result
                    after = warm if warm is not None else (
                        estimate_tokens(self.system) + estimate_tokens(self.tools.specs())
                        + estimate_tokens(new))
                    self._emit_compaction(step, bg_start, trigger, before, after, overlapped=True,
                                          warmed=warm is not None, bg_s=bg_s, stall_s=stall)
                    messages = new + [messages[-1], results_msg]
                    # The warmed context is the cached start of the next prompt.
                    self._prev_prompt_tokens = warm
                    self._last_prompt_tokens = warm
                    self._mark = len(new)
                    compactions += 1
                    self._save(messages)
                    if stuck:
                        return result("stuck")
                    continue
                if bg.error is not None:
                    print(f"[{self.agent_id}] step {step}: shadow compaction failed "
                          f"({type(bg.error).__name__}: {str(bg.error)[:150]})", flush=True)
            messages.append(results_msg)
            self._save(messages)
            if stuck:
                return result("stuck")
