import json
from pathlib import Path
from types import SimpleNamespace as NS

from migratekit.analysis.summarize import mean_ci, summarize_experiment
from migratekit.harness import FakeClient, LLMResponse, ToolCall
from migratekit.harness.openai_compat import collect_stream
from migratekit.repo_map import analyze_repo
from migratekit.repo_tools import LocalRunner, RepoTools
from migratekit.serving.vllm_metrics import metrics_url, parse_prometheus, sample_from_metrics
from migratekit.workloads.load import JobSpec, LoadConfig, run_load
from migratekit.workloads.longrepo import generate, reference
from migratekit.workloads.replay import ReplayCall, Trajectory, next_prompt, replay
from migratekit.workloads.shop_reference import REFERENCE_V2

METRICS = """# HELP vllm:kv_cache_usage_perc KV-cache usage.
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.42
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:prefix_cache_queries_total{engine="0",model_name="m"} 1000.0
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 750.0
"""


def test_prometheus_parsing():
    s = sample_from_metrics(parse_prometheus(METRICS), ts=1.0)
    assert s.kv_usage == 0.42 and s.running == 3 and s.prefix_hits == 750
    assert s.waiting is None
    assert metrics_url("http://h:8000/v1") == "http://h:8000/metrics"


def test_stream_assembly_with_tool_call_and_cached_tokens():
    def chunk(content=None, calls=None, finish=None, usage=None):
        delta = NS(content=content, tool_calls=calls, reasoning_content=None)
        return NS(choices=[NS(delta=delta, finish_reason=finish)] if usage is None else [],
                  usage=usage)
    tc = lambda **kw: NS(index=0, id=kw.get("id"), function=NS(name=kw.get("name"),
                                                                arguments=kw.get("args")))
    usage = NS(prompt_tokens=900, completion_tokens=12,
               prompt_tokens_details=NS(cached_tokens=640))
    r = collect_stream([
        chunk(content="Reading"),
        chunk(calls=[tc(id="c1", name="read_file", args='{"pa')]),
        chunk(calls=[tc(args='th": "a.py"}')], finish="tool_calls"),
        chunk(usage=usage),
    ], t0=0.0)
    assert r.text == "Reading" and r.tool_calls[0].input == {"path": "a.py"}
    assert r.cached_tokens == 640 and r.input_tokens == 900 and r.ttft_s is not None


def test_local_runner_and_long_repo_generator(tmp_path):
    root = generate(tmp_path / "long", 2)
    assert len(analyze_repo(root).modules) == 8
    rt = RepoTools(root, runner=LocalRunner())
    assert rt.run_tests("").startswith("FAILED")
    for rel, text in reference(2).items():
        rt.write_file(rel, text)
    assert rt.run_tests("").startswith("PASSED")


def test_replay_reuses_prefix_and_records_rows(tmp_path):
    traj = Trajectory("a", [ReplayCall(100, 5, 0, 0.0), ReplayCall(150, 5, 100, 0.0)])
    sent = []

    class Completions:
        def create(self, model, prompt, max_tokens, **kw):
            sent.append(prompt)
            usage = NS(prompt_tokens=len(prompt), completion_tokens=max_tokens,
                       prompt_tokens_details=NS(cached_tokens=len(sent[0]) if len(sent) > 1 else 0))
            return [NS(choices=[NS(text="x")], usage=None), NS(choices=[], usage=usage)]

    rows = replay([traj], NS(completions=Completions()), "m", 1, tmp_path / "r.jsonl", time_scale=0)
    assert len(sent) == 2 and sent[1][:100] == sent[0][:100] and len(sent[1]) == 150
    calls = [r for r in rows if "call" in r]
    assert all(r["ok"] for r in calls) and calls[1]["cached_tokens"] == 100
    import random
    assert len(next_prompt([1] * 10, ReplayCall(5, 1, 50, 0), random.Random(0))) == 5


def test_load_generator_end_to_end_with_fake_model(tmp_path):
    """Two jobs with a scripted model that writes the reference migration."""
    repo = Path("samples/pydantic_v1_shop")
    writes = [ToolCall(f"w{i}", "write_file", {"path": p, "content": c})
              for i, (p, c) in enumerate(REFERENCE_V2.items())]

    def client():
        return FakeClient([
            LLMResponse("", writes, [{"type": "tool_use", "id": w.id, "name": w.name,
                                      "input": w.input} for w in writes], 500, 400),
            LLMResponse("Done.", [], [{"type": "text", "text": "Done."}], 900, 10),
        ])

    out = tmp_path / "exp" / "shadow_r1"
    cfg = LoadConfig(repo=repo, out_dir=out, task="migrate", client_factory=client,
                     runner_factory=LocalRunner, max_steps=6, retry_delay_s=0)
    results = run_load([JobSpec("j1", "shadow", 1), JobSpec("j2", "shadow", 1)], cfg,
                       concurrency=2, run_id="r", log=lambda m: None)
    assert all(r.success for r in results), [r.error for r in results]
    table = summarize_experiment(tmp_path / "exp")
    assert "| shadow | 2 | 2/2 (100%)" in table


def test_mean_ci():
    m, ci = mean_ci([10, 12, 14])
    assert m == 12 and 4.9 < ci < 5.0


def test_vllm_client_default_body_and_override(monkeypatch):
    from migratekit.harness.openai_compat import DEFAULT_VLLM_BODY, VLLMClient
    monkeypatch.delenv("MIGRATEKIT_VLLM_EXTRA_BODY", raising=False)
    assert VLLMClient("m").extra_body == DEFAULT_VLLM_BODY
    monkeypatch.setenv("MIGRATEKIT_VLLM_EXTRA_BODY", "{}")
    assert VLLMClient("m").extra_body is None or VLLMClient("m").extra_body == {}
