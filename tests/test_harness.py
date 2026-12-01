from migratekit.harness import (
    AgentLoop, FakeClient, LLMResponse, Tool, ToolCall, ToolRegistry,
)
from migratekit.tracing import Tracer, read_events

ADD_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
    "required": ["a", "b"],
}


def resp(text="", calls=(), inp=100, out=20):
    content = []
    if text:
        content.append({"type": "text", "text": text})
    for c in calls:
        content.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input})
    return LLMResponse(text=text, tool_calls=list(calls), content=content,
                       input_tokens=inp, output_tokens=out)


def make_loop(tmp_path, script, tools, **kw):
    return AgentLoop(
        client=FakeClient(script), tools=ToolRegistry(tools),
        tracer=Tracer(tmp_path / "trace.jsonl"),
        run_id="r1", agent_id="worker_1", system="You are a test agent.",
        retry_base_delay_s=0, **kw,
    )


def test_tool_call_then_final_answer(tmp_path):
    add = Tool("add", "Add two numbers", ADD_SCHEMA, lambda a, b: a + b)
    loop = make_loop(tmp_path, [
        resp(calls=[ToolCall("t1", "add", {"a": 2, "b": 3})], inp=100),
        resp(text="The answer is 5", inp=150),
    ], [add])
    result = loop.run("What is 2+3?")

    assert result.stop_reason == "done"
    assert result.steps == 2
    assert result.final_text == "The answer is 5"
    events = list(read_events(tmp_path / "trace.jsonl"))
    assert [e.type for e in events] == ["llm_call", "tool_call", "llm_call"]
    assert events[0].shared_prefix_tokens is None
    assert events[2].shared_prefix_tokens == 100   # previous prompt reused


def test_tool_error_goes_back_to_model(tmp_path):
    def boom(a, b):
        raise ValueError("nope")

    bad = Tool("add", "Add", ADD_SCHEMA, boom)
    loop = make_loop(tmp_path, [
        resp(calls=[ToolCall("t1", "add", {"a": 1, "b": 2})]),
        resp(text="Sorry, the tool failed"),
    ], [bad])
    result = loop.run("add")

    tool_result = result.messages[2]["content"][0]
    assert tool_result["is_error"] is True
    assert "nope" in tool_result["content"]
    assert result.stop_reason == "done"


def test_max_steps_stops_runaway_agent(tmp_path):
    add = Tool("add", "Add", ADD_SCHEMA, lambda a, b: a + b)
    endless = [resp(calls=[ToolCall(f"t{i}", "add", {"a": 1, "b": 1})]) for i in range(10)]
    result = make_loop(tmp_path, endless, [add], max_steps=3).run("loop forever")
    assert result.stop_reason == "max_steps"
    assert result.steps == 3


def test_checkpoint_and_resume(tmp_path):
    add = Tool("add", "Add", ADD_SCHEMA, lambda a, b: a + b)
    ckpt = tmp_path / "ckpt.json"

    first = make_loop(tmp_path, [
        resp(calls=[ToolCall("t1", "add", {"a": 2, "b": 3})]),
    ], [add], max_steps=1, checkpoint_path=ckpt)
    assert first.run("2+3?").stop_reason == "max_steps"
    assert ckpt.exists()

    second = make_loop(tmp_path, [resp(text="5")], [add], checkpoint_path=ckpt)
    result = second.run("2+3?")        # resumes from the checkpoint
    assert result.stop_reason == "done"
    assert result.steps == 2           # 1 step before the crash + 1 after

def test_repeated_call_gets_a_note_then_stops_as_stuck(tmp_path):
    def fail(a, b):
        raise ValueError("no match")

    bad = Tool("add", "Add", ADD_SCHEMA, fail)
    same = [resp(calls=[ToolCall(f"t{i}", "add", {"a": 1, "b": 1})]) for i in range(20)]
    result = make_loop(tmp_path, same, [bad], max_steps=30, stuck_limit=4).run("loop")
    assert result.stop_reason == "stuck" and result.steps == 4
    outputs = [m["content"][0]["content"] for m in result.messages if m["role"] == "user"
               and isinstance(m["content"], list)]
    assert "[harness]" not in outputs[0] and "3 times in a row" in outputs[2]


def test_different_calls_reset_the_repeat_count(tmp_path):
    add = Tool("add", "Add", ADD_SCHEMA, lambda a, b: a + b)
    calls = [resp(calls=[ToolCall(f"t{i}", "add", {"a": i % 2, "b": 1})]) for i in range(6)]
    result = make_loop(tmp_path, calls + [resp(text="ok")], [add], stuck_limit=2).run("x")
    assert result.stop_reason == "done"


def test_forced_final_step_reports_max_steps(tmp_path):
    result = make_loop(tmp_path, [resp(text="best effort")], [], max_steps=1).run("x")
    assert result.stop_reason == "max_steps"


def test_finish_check_sends_agent_back_until_it_passes(tmp_path):
    answers = iter(["Tests still fail: tests/test_b.py", None])
    loop = make_loop(tmp_path, [resp(text="done early"), resp(text="done now")], [],
                     finish_check=lambda: next(answers))
    result = loop.run("x")
    assert result.stop_reason == "done" and result.steps == 2
    assert {"role": "user", "content": "Tests still fail: tests/test_b.py"} in result.messages
    checks = [e for e in read_events(tmp_path / "trace.jsonl")
              if e.type == "tool_call" and e.tool == "finish_check"]
    assert [c.success for c in checks] == [False, True]


def test_finish_check_gives_up_after_its_limit(tmp_path):
    loop = make_loop(tmp_path, [resp(text="a"), resp(text="b"), resp(text="c")], [],
                     finish_check=lambda: "still failing", max_finish_checks=2)
    result = loop.run("x")
    assert result.stop_reason == "done" and result.steps == 3
