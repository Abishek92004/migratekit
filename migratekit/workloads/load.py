"""Load generator: many single-agent migration jobs at once against one model server.

Each job migrates its own copy of a repo under one compaction policy. A plain-code
referee checks every job (tests pass, test files untouched), so task success is
measured next to the serving metrics.
"""
from __future__ import annotations

import csv
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable

from migratekit.agents.worker import worker_system
from migratekit.harness import AgentLoop, LLMClient, ToolRegistry
from migratekit.harness.compaction import make_policy
from migratekit.repo_map import protected_snapshot
from migratekit.repo_tools import RepoTools, SandboxRunner, build_tools
from migratekit.tracing import Tracer

# Sent when an agent stops while the full suite still fails. In the Kaggle pilots the
# 8B agent ran only the first module's tests and stopped once they passed.
FINISH_NOTE = (
    "[harness] You stopped, but the full test suite does not pass yet, so the task is "
    "not done.\nFailing test files{more}:\n{files}\n{errors}"
    "Fix the first error first: a module that fails to import also breaks the tests of "
    "every module that imports it. Then run the tests again. Stop only when run_tests "
    "with no target returns PASSED."
)
_FAILING = re.compile(r"^(?:FAILED|ERROR) (\S+?\.py)", re.M)
# Where an error happened in the application code, and what it was (pytest --tb=short).
_APP_FRAME = re.compile(r"^(app[/\\]\S+?\.py:\d+: .*)$", re.M)
_ERROR_LINE = re.compile(r"^(E {3}.*)$", re.M)


def finish_note(test_output: str) -> str:
    """In the 2 Dec pilot the note named only test files, so agents edited the modules
    those tests covered instead of the one module whose import error broke them all."""
    files = list(dict.fromkeys(_FAILING.findall(test_output)))
    more = (" (pytest stops after 5 failures, so more may fail)"
            if "stopping after" in test_output else "")
    listing = "\n".join(f"- {f}" for f in files) or test_output[-800:]
    found = [m[:300] for m in dict.fromkeys(_APP_FRAME.findall(test_output))][:4] \
        + [m[:300] for m in dict.fromkeys(_ERROR_LINE.findall(test_output))][:4]
    errors = ("Errors from the test output:\n" + "\n".join(f"  {e}" for e in found) + "\n"
              if found else "")
    return FINISH_NOTE.format(more=more, files=listing, errors=errors)


@dataclass
class JobSpec:
    job_id: str
    policy: str
    repeat: int


@dataclass
class JobResult:
    job_id: str
    policy: str
    repeat: int
    success: bool = False
    tests_passed: bool = False
    tampered: bool = False
    stop_reason: str = ""
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    compactions: int = 0
    start_ts: float = 0.0
    end_ts: float = 0.0
    error: str = ""

    @property
    def jct_s(self) -> float:
        return self.end_ts - self.start_ts


@dataclass
class LoadConfig:
    repo: Path
    out_dir: Path
    task: str
    client_factory: Callable[[], LLMClient]
    runner_factory: Callable[[], SandboxRunner]
    max_steps: int = 60
    max_total_tokens: int = 1_000_000
    use_hints: bool = True
    policy_kw: dict | None = None        # e.g. budget_tokens, strategy, keep_last_turns
    pressure_fn: Callable[[], float | None] | None = None
    retries: int = 6
    retry_delay_s: float = 10.0
    finish_checks: int = 5               # full-suite checks when the agent stops; 0 = off


def run_job(spec: JobSpec, cfg: LoadConfig, tracer: Tracer, run_id: str) -> JobResult:
    res = JobResult(spec.job_id, spec.policy, spec.repeat, start_ts=time.time())
    work = cfg.out_dir / "work" / spec.job_id
    try:
        if work.exists():
            shutil.rmtree(work)
        shutil.copytree(cfg.repo, work)
        before = protected_snapshot(work)
        runner = cfg.runner_factory()
        rt = RepoTools(work, runner=runner)
        # The finish check and the referee skip any emulated test wait (DelayedRunner):
        # it is harness time, not a tool call the agent waits on.
        referee = RepoTools(work, runner=getattr(runner, "inner", runner))

        def finish_check() -> str | None:
            out = referee.run_tests("")
            return None if out.startswith("PASSED") else finish_note(out)

        loop = AgentLoop(
            client=cfg.client_factory(), tools=ToolRegistry(build_tools(rt)), tracer=tracer,
            run_id=run_id, agent_id=spec.job_id, system=worker_system(cfg.use_hints),
            max_steps=cfg.max_steps, max_total_tokens=cfg.max_total_tokens,
            max_llm_retries=cfg.retries, retry_base_delay_s=cfg.retry_delay_s,
            compaction=make_policy(spec.policy, **(cfg.policy_kw or {})),
            pressure_fn=cfg.pressure_fn,
            finish_check=finish_check if cfg.finish_checks > 0 else None,
            max_finish_checks=cfg.finish_checks,
        )
        out = loop.run(cfg.task)
        res.stop_reason, res.steps, res.compactions = out.stop_reason, out.steps, out.compactions
        res.tokens_in, res.tokens_out = out.total_input_tokens, out.total_output_tokens
        res.end_ts = time.time()  # job time ends with the agent; refereeing is not counted
        res.tests_passed = referee.run_tests("").startswith("PASSED")
        res.tampered = protected_snapshot(work) != before
        res.success = res.tests_passed and not res.tampered
    except Exception as e:  # noqa: BLE001 - one failed job must not stop the experiment
        res.error = f"{type(e).__name__}: {str(e)[:300]}"
        res.end_ts = res.end_ts or time.time()
    return res


def run_load(specs: list[JobSpec], cfg: LoadConfig, concurrency: int, run_id: str,
             stagger_s: float = 0.0, log: Callable[[str], None] = print) -> list[JobResult]:
    """Runs the jobs with at most `concurrency` at once; job i starts no earlier
    than i * stagger_s seconds after the first."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    tracer = Tracer(cfg.out_dir / "trace.jsonl")
    t0 = time.time()
    done: list[JobResult] = []
    lock = threading.Lock()

    def one(i_spec):
        i, spec = i_spec
        delay = t0 + i * stagger_s - time.time()
        if delay > 0:
            time.sleep(delay)
        r = run_job(spec, cfg, tracer, run_id)
        with lock:
            # Saved after every job, so a run cut short (time limit, lost
            # machine) keeps every job that finished.
            done.append(r)
            write_results(done, cfg.out_dir / "jobs.csv")
        log(f"  {spec.job_id}: {'SUCCESS' if r.success else 'fail'} {r.stop_reason or r.error} "
            f"steps={r.steps} compactions={r.compactions} jct={r.jct_s:.0f}s")
        return r

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, enumerate(specs)))
    write_results(results, cfg.out_dir / "jobs.csv")   # final file in job order
    return results


def write_results(results: list[JobResult], path: Path) -> None:
    names = [f.name for f in fields(JobResult)] + ["jct_s"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=names)
        w.writeheader()
        for r in results:
            w.writerow({**asdict(r), "jct_s": round(r.jct_s, 3)})
