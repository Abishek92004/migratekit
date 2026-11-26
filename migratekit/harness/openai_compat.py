"""OpenAI-compatible client. Works with Groq now and vLLM/SGLang later.

Our loop stores messages in Anthropic-style blocks. This file translates
to and from the OpenAI chat format at the boundary, so the loop is unchanged.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from .llm import LLMResponse, ToolCall


def to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            out.append({"role": m["role"], "content": content})
        elif m["role"] == "assistant":
            text = "\n".join(b["text"] for b in content if b["type"] == "text")
            calls = [
                {
                    "id": b["id"],
                    "type": "function",
                    "function": {"name": b["name"], "arguments": json.dumps(b["input"])},
                }
                for b in content
                if b["type"] == "tool_use"
            ]
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:  # user turn holding tool results
            for b in content:
                if b["type"] == "tool_result":
                    out.append(
                        {"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]}
                    )
    return out


def to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


def cached_tokens_of(usage: Any) -> int | None:
    """Prompt tokens served from the prefix cache, if the server reports them."""
    details = getattr(usage, "prompt_tokens_details", None)
    value = getattr(details, "cached_tokens", None) if details is not None else None
    return int(value) if value is not None else None


def build_response(
    text: str, raw_calls: list[tuple[str, str, str]], usage: Any,
    finish_reason: str, ttft_s: float | None = None,
) -> LLMResponse:
    """raw_calls: (id, name, JSON arguments) for each tool call."""
    content: list[dict[str, Any]] = []
    calls: list[ToolCall] = []
    if text:
        content.append({"type": "text", "text": text})
    for call_id, name, arguments in raw_calls:
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            # Malformed arguments: pass them on so the tool errors and the
            # model sees the failure and can correct itself.
            args = {"_raw_arguments": arguments}
        content.append({"type": "tool_use", "id": call_id, "name": name, "input": args})
        calls.append(ToolCall(call_id, name, args))
    return LLMResponse(
        text=text,
        tool_calls=calls,
        content=content,
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        stop_reason=finish_reason or "",
        ttft_s=ttft_s,
        cached_tokens=cached_tokens_of(usage),
    )


def collect_stream(chunks, t0: float) -> LLMResponse:
    """Assemble a streamed chat completion; TTFT is the first token of any kind."""
    ttft = None
    text: list[str] = []
    slots: dict[int, dict[str, str]] = {}
    usage = None
    finish = ""
    for chunk in chunks:
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
        if ttft is None and (delta.content or delta.tool_calls or reasoning):
            ttft = time.time() - t0
        if delta.content:
            text.append(delta.content)
        for tc in delta.tool_calls or []:
            slot = slots.setdefault(tc.index, {"id": "", "name": "", "args": ""})
            if tc.id:
                slot["id"] = tc.id
            fn = tc.function
            if fn is not None and fn.name and not slot["name"]:
                slot["name"] = fn.name
            if fn is not None and fn.arguments:
                slot["args"] += fn.arguments
        if choice.finish_reason:
            finish = choice.finish_reason
    raw = [(s["id"] or f"call_{i}", s["name"], s["args"]) for i, s in sorted(slots.items())]
    return build_response("".join(text), raw, usage, finish, ttft)


class OpenAICompatClient:
    def __init__(self, model: str, base_url: str, api_key: str, backend: str = "api",
                 stream: bool = False, extra_body: dict[str, Any] | None = None):
        from openai import OpenAI

        self.model = model
        self.backend = backend
        self.stream = stream  # streaming gives a real time-to-first-token
        self.extra_body = extra_body  # server-specific request fields
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def complete(self, system, messages, tools, max_tokens=2048) -> LLMResponse:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=to_openai_messages(system, messages),
            max_tokens=max_tokens,
        )
        if tools:
            kwargs["tools"] = to_openai_tools(tools)
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        if self.stream:
            t0 = time.time()
            chunks = self._client.chat.completions.create(
                **kwargs, stream=True, stream_options={"include_usage": True}
            )
            return collect_stream(chunks, t0)

        resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        raw = [(tc.id, tc.function.name, tc.function.arguments) for tc in msg.tool_calls or []]
        return build_response(msg.content or "", raw, resp.usage, choice.finish_reason or "")


def GroqClient(model: str = "openai/gpt-oss-120b") -> OpenAICompatClient:
    return OpenAICompatClient(
        model=model,
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
        backend="groq",
    )


# Qwen3 without thinking, with the sampling Qwen recommends for that mode, plus the
# mild repetition penalty Qwen2.5 ships with. A strong presence penalty would hurt
# code, which must repeat names. Other models ignore chat_template_kwargs they lack.
DEFAULT_VLLM_BODY = {
    "chat_template_kwargs": {"enable_thinking": False},
    "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05,
}


def VLLMClient(model: str, base_url: str | None = None, stream: bool = True) -> OpenAICompatClient:
    """A self-hosted vLLM (or SGLang) server. Start vLLM with prefix caching on and
    --enable-prompt-tokens-details so responses report cached prompt tokens.

    Every request carries DEFAULT_VLLM_BODY, or MIGRATEKIT_VLLM_EXTRA_BODY (JSON)
    instead when it is set ('{}' sends nothing extra)."""
    extra = os.getenv("MIGRATEKIT_VLLM_EXTRA_BODY") or json.dumps(DEFAULT_VLLM_BODY)
    return OpenAICompatClient(
        model=model,
        base_url=base_url or os.getenv("MIGRATEKIT_VLLM_URL", "http://localhost:8000/v1"),
        api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
        backend="vllm",
        stream=stream,
        extra_body=json.loads(extra) if extra else None,
    )


def client_from_env(model: str) -> OpenAICompatClient:
    """MIGRATEKIT_BACKEND=groq (default) or vllm. With vllm, MIGRATEKIT_VLLM_MODEL
    replaces the per-role Groq model names, since one server serves one model."""
    if os.getenv("MIGRATEKIT_BACKEND", "groq").lower() == "vllm":
        return VLLMClient(os.getenv("MIGRATEKIT_VLLM_MODEL", model))
    return GroqClient(model)