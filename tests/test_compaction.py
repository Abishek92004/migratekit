import time

from migratekit.harness import AgentLoop, FakeClient, LLMResponse, Tool, ToolCall, ToolRegistry
from migratekit.harness.compaction import (
    NOTE_PREFIX, BlockingCompaction, ShadowCompaction, ToolDurationPredictor,
    compact_messages, make_policy,
)
from migratekit.tracing import Tracer, read_events

EMPTY = {"type": "object", "properties": {}}


def resp(text="", calls=(), inp=100, out=20):
    content = [{"type": "text", "text": text}] if text else []
    content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls]
    return LLMResponse(text=text, tool_calls=list(calls), content=content,
                       input_tokens=inp, output_tokens=out)


def history(turns):
    msgs = [{"role": "user", "content": "the task"}]
    for i in range(turns):
        msgs.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": f"c{i}", "name": "read_file", "input": {"path": f"f{i}.py"}}]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"c{i}", "content": "x" * 2000, "is_error": False}]})
    return msgs


def test_compaction_keeps_task_and_recent_turns_intact():
    msgs = history(4)
    new = compact_messages(msgs, keep_last_turns=2)
    assert new[0] == msgs[0]                       # cached prefix untouched
    assert new[1]["content"].startswith(NOTE_PREFIX)
    assert new[2:] == msgs[-4:]                    # last two call/result pairs verbatim
    assert "read_file" in new[1]["content"] and len(new[1]["content"]) < 1500
    assert compact_messages(history(2), keep_last_turns=2) is None


def test_compaction_skips_when_not_smaller_and_caps_notes():
    # Mostly an earlier note plus tiny turns: folding again would not shrink it.
    tiny = history(2)
    for m in tiny[1:]:
        if m["role"] == "user":
            m["content"][0]["content"] = "ok"
    tiny.insert(1, {"role": "user", "content": NOTE_PREFIX + "earlier work\n" * 150})
    assert compact_messages(tiny, keep_last_turns=1) is None
    big = [history(1)[0], {"role": "user", "content": NOTE_PREFIX + "n" * 10_000}] + history(4)[1:]
    new = compact_messages(big, keep_last_turns=1)
    assert len(new[1]["content"]) < 3200 and "older notes dropped" in new[1]["content"]


def test_no_recompaction_until_context_grows():
    p = BlockingCompaction(budget_tokens=1000)
    assert p.before_call(1500, None) == "budget"
    p.last_after_tokens = 1400                        # compaction could not get below budget
    assert p.before_call(1500, None) is None          # so it must not fire again right away
    assert p.before_call(1800, None) == "budget"      # until the context has grown 25%
    s = ShadowCompaction(budget_tokens=1000, last_after_tokens=900)
    assert s.during_tools(950, 5, None) is None and s.during_tools(1200, 5, None) == "budget_soft"


def test_policy_triggers():
    blocking = BlockingCompaction(budget_tokens=1000)
    assert blocking.before_call(1500, None) == "budget"
    assert blocking.before_call(500, None) is None
    shadow = ShadowCompaction(budget_tokens=1000)
    assert shadow.during_tools(700, predicted_wait_s=5, pressure=None) == "budget_soft"
    assert shadow.during_tools(700, predicted_wait_s=0.1, pressure=None) is None  # wait too short
    assert shadow.during_tools(5000 // 10, 5, pressure=0.95) is None              # context too small
    assert ShadowCompaction(budget_tokens=100_000).during_tools(5000, 5, 0.95) == "pressure"
    assert shadow.before_call(1200, None) == "budget_hard"
    assert make_policy("shadow_nowarm").warmup is False


def test_empty_reply_recovers_when_server_rejects_tool_call_without_tools(tmp_path):
    class Client(FakeClient):
        def complete(self, system, messages, tools, max_tokens=2048):
            self.calls += 1
            if self.calls == 1:
                return resp("")                                   # empty reply
            if self.calls == 2:
                assert tools == []                                # the plain-text re-ask
                raise RuntimeError("Error code: 400 ... 'code': 'tool_use_failed'")
            return resp("final answer")

    loop = AgentLoop(client=Client([]), tools=ToolRegistry([]), tracer=Tracer(tmp_path / "t.jsonl"),
                     run_id="r", agent_id="a", system="s", max_llm_retries=1, retry_base_delay_s=0)
    result = loop.run("task")
    assert result.stop_reason == "done" and result.final_text == "final answer"


def test_tool_duration_predictor():
    p = ToolDurationPredictor(priors={}, default_s=0.1)
    assert p.predict("run_tests") == 0.1
    p.observe("run_tests", 10)
    p.observe("run_tests", 20)
    assert p.predict("run_tests") == 15


def make_loop(tmp_path, script, tools, policy):
    return AgentLoop(
        client=FakeClient(script), tools=ToolRegistry(tools),
        tracer=Tracer(tmp_path / "t.jsonl"), run_id="r", agent_id="a",
        system="sys", retry_base_delay_s=0, compaction=policy,
    )


def test_blocking_compaction_happens_before_the_call(tmp_path):
    tool = Tool("look", "look", EMPTY, lambda: "y" * 4000)
    c = lambda i: ToolCall(f"c{i}", "look", {})
    loop = make_loop(tmp_path, [resp(calls=[c(1)]), resp(calls=[c(2)]), resp("done")],
                     [tool], BlockingCompaction(budget_tokens=1, keep_last_turns=1))
    result = loop.run("task")
    assert result.stop_reason == "done" and result.compactions == 1
    ev = [e for e in read_events(tmp_path / "t.jsonl") if e.type == "compaction"]
    assert len(ev) == 1 and ev[0].overlapped is False and ev[0].policy == "blocking"


def test_shadow_compaction_runs_during_tool_wait_and_warms_cache(tmp_path):
    def slow():
        time.sleep(0.2)
        return "z" * 4000
    tool = Tool("slow", "slow tool", EMPTY, slow)
    c = lambda i: ToolCall(f"c{i}", "slow", {})
    policy = ShadowCompaction(budget_tokens=10_000, soft_ratio=1e-6, min_wait_s=0.1,
                              keep_last_turns=1, predictor=ToolDurationPredictor({"slow": 1.0}))
    script = [resp(calls=[c(1)]), resp(calls=[c(2)]), resp(calls=[c(3)]),
              resp(inp=321, out=1),                # the warm-up request
              resp("done")]
    loop = make_loop(tmp_path, script, [tool], policy)
    result = loop.run("task")

    assert result.stop_reason == "done" and result.compactions == 1
    assert loop.client.calls == 5
    events = list(read_events(tmp_path / "t.jsonl"))
    comp = [e for e in events if e.type == "compaction"]
    assert len(comp) == 1
    assert comp[0].overlapped and comp[0].warmed and comp[0].tokens_after == 321
    assert comp[0].stall_s < comp[0].bg_s + 0.2
    assert [e.purpose for e in events if e.type == "llm_call"].count("warmup") == 1
    # The history the last call saw: task, note, then the last two turns verbatim.
    assert result.messages[1]["content"].startswith(NOTE_PREFIX)
    assert result.messages[0]["content"] == "task"
