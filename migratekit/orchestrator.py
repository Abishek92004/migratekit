"""Orchestrator: plain code (not an LLM) that runs the agent team.

planner -> waves of parallel workers (one git worktree each) -> merge -> integrator.
Every agent logs to the same trace file, tagged with its agent_id and parent.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from migratekit.agents.integrator import (
    SUMMARY_SYSTEM, integrator_system, integrator_task, summary_task,
)
from migratekit.agents.planner import (
    PLANNER_SYSTEM, Plan, PlanError, Task, fallback_plan, parse_plan, planner_prompt,
)
from migratekit.agents.worker import team_worker_system, team_worker_task
from migratekit.config import model_for
from migratekit.harness import AgentLoop, LLMClient, ToolRegistry, client_from_env
from migratekit.harness.mcp_client import MCPToolHost, repo_server_params
from migratekit.repo_map import RepoMap, analyze_repo
from migratekit.repo_tools import RepoTools
from migratekit.tracing import Tracer

GIT_ID = ["-c", "user.name=MigrateKit", "-c", "user.email=agents@migratekit.local"]


@dataclass
class AgentReport:
    agent_id: str
    role: str                   # planner | worker | integrator
    model: str
    files: list[str] = field(default_factory=list)
    stop_reason: str = ""
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    wall_s: float = 0.0
    final_text: str = ""
    own_tests: dict[str, str] = field(default_factory=dict)   # test -> PASSED/FAILED


@dataclass
class TeamResult:
    run_id: str
    work: Path                  # the integrated repository (a git repo)
    repo_map: RepoMap
    plan: Plan
    reports: list[AgentReport]
    tests_before_fix: str       # full suite right after merging
    final_tests: str            # full suite at the end
    pr_summary: str
    trace_path: Path


class LoggingRegistry(ToolRegistry):
    """A ToolRegistry that prints each tool call, so the demo shows live progress."""

    def __init__(self, tools, label: str, log: Callable[[str], None]):
        super().__init__(tools)
        self._label = label
        self._log = log

    def execute(self, name, args):
        output, ok = super().execute(name, args)
        shown = args.get("path") or args.get("target") or args.get("pattern") or ""
        first = output.strip().splitlines()[0] if output.strip() else ""
        self._log(f"  [{self._label}] {name}({shown}) -> {'ok' if ok else 'ERROR'}: {first[:110]}")
        return output, ok


def _git(cwd: Path, *args: str) -> str:
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip() or p.stdout.strip()}")
    return p.stdout


def _first_line(text: str) -> str:
    return text.strip().splitlines()[0] if text.strip() else ""


class TeamOrchestrator:
    def __init__(
        self,
        repo_src: str | Path,
        client_factory: Callable[[str], LLMClient] = client_from_env,
        max_worker_steps: int = 14,
        max_integrator_steps: int = 12,
        max_parallel: int = 4,
        use_hints: bool = True,
        trace_dir: str | Path = "traces",
        log: Callable[[str], None] | None = None,
    ):
        self.repo_src = Path(repo_src)
        self.client_factory = client_factory
        self.max_worker_steps = max_worker_steps
        self.max_integrator_steps = max_integrator_steps
        self.max_parallel = max_parallel
        self.use_hints = use_hints
        self.run_id = uuid.uuid4().hex[:8]
        self.trace_path = Path(trace_dir) / f"{self.run_id}.jsonl"
        self.tracer = Tracer(self.trace_path)
        self._print_lock = threading.Lock()
        self._log_fn = log or print

    def log(self, msg: str) -> None:
        with self._print_lock:
            self._log_fn(msg)

    # ---- helpers -----------------------------------------------------
    def _loop(self, role: str, agent_id: str, system: str, tools: ToolRegistry,
              max_steps: int, parent: str | None) -> AgentLoop:
        return AgentLoop(
            client=self.client_factory(model_for(role)),
            tools=tools,
            tracer=self.tracer,
            run_id=self.run_id,
            agent_id=agent_id,
            parent_agent_id=parent,
            system=system,
            max_steps=max_steps,
            max_total_tokens=150_000,
            max_llm_retries=6,
            retry_base_delay_s=10,
        )

    def _setup_workspace(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix=f"migratekit_team_{self.run_id}_"))
        main = root / "main"
        shutil.copytree(self.repo_src, main)
        _git(main, "init", "-q", "-b", "main")
        _git(main, "config", "core.autocrlf", "false")  # keep files byte-identical
        _git(main, "add", "-A")
        _git(main, *GIT_ID, "commit", "-q", "-m", "baseline: Pydantic v1 code")
        return main

    @staticmethod
    def _baseline(main: Path) -> str:
        return _git(main, "rev-list", "--max-parents=0", "HEAD").strip()

    # ---- planner -----------------------------------------------------
    def _plan(self, repo_map: RepoMap, reports: list[AgentReport]) -> Plan:
        model = model_for("planner")
        loop = self._loop("planner", "planner", PLANNER_SYSTEM, ToolRegistry([]), 2, None)
        t0 = time.time()
        warnings: list[str] = []
        text = ""
        try:
            res = loop.run(planner_prompt(repo_map))
            text = res.final_text
            reports.append(AgentReport("planner", "planner", model, stop_reason=res.stop_reason,
                                       steps=res.steps, tokens_in=res.total_input_tokens,
                                       tokens_out=res.total_output_tokens,
                                       wall_s=time.time() - t0, final_text=text))
            return parse_plan(text, repo_map)
        except PlanError as e:
            warnings.append(f"planner reply rejected ({e}); using the import-graph plan")
        except Exception as e:  # noqa: BLE001 - a failed planner must not stop the demo
            warnings.append(f"planner failed ({type(e).__name__}: {e}); using the import-graph plan")
            reports.append(AgentReport("planner", "planner", model, stop_reason="error",
                                       wall_s=time.time() - t0))
        return fallback_plan(repo_map, warnings)

    # ---- one worker in its own worktree ------------------------------
    def _run_worker(self, main: Path, task: Task) -> tuple[AgentReport, str]:
        agent_id = f"worker_{task.id}"
        branch = f"agent/{task.id}"
        wt = main.parent / f"wt_{task.id}"
        _git(main, "worktree", "add", "-q", "-b", branch, str(wt))
        model = model_for("worker")
        report = AgentReport(agent_id, "worker", model, files=list(task.files))
        t0 = time.time()
        self.log(f"  [{agent_id}] started on branch {branch}: owns {', '.join(task.files)}; "
                 f"tests {', '.join(task.tests) or '(none)'}")
        try:
            with MCPToolHost(repo_server_params(wt, writable=task.files)) as host:
                loop = self._loop(
                    "worker", agent_id,
                    team_worker_system(agent_id, task.files, task.tests, task.notes, self.use_hints),
                    LoggingRegistry(host.tools, agent_id, self.log),
                    self.max_worker_steps, "planner",
                )
                res = loop.run(team_worker_task(task.files))
            report.stop_reason, report.steps = res.stop_reason, res.steps
            report.tokens_in, report.tokens_out = res.total_input_tokens, res.total_output_tokens
            report.final_text = res.final_text
        except Exception as e:  # noqa: BLE001 - keep the other workers going
            report.stop_reason = f"error: {type(e).__name__}: {str(e)[:200]}"
        report.wall_s = time.time() - t0

        # Plain-code check of the worker's own tests, in its own worktree.
        rt = RepoTools(wt)
        for test in task.tests:
            report.own_tests[test] = _first_line(rt.run_tests(test))

        if _git(wt, "status", "--porcelain").strip():
            _git(wt, "add", "-A")
            _git(wt, *GIT_ID, "commit", "-q", "-m", f"{agent_id}: migrate {', '.join(task.files)}")
        self.log(f"  [{agent_id}] finished: {report.stop_reason}, {report.steps} steps, "
                 f"{report.wall_s:.0f}s, own tests: "
                 + (", ".join(f"{k.rsplit('/', 1)[-1]} {v.split()[0]}" for k, v in report.own_tests.items())
                    or "-"))
        return report, branch

    # ---- integrator --------------------------------------------------
    def _integrate(self, main: Path, reports: list[AgentReport]) -> tuple[str, str]:
        before = RepoTools(main).run_tests("")
        self.log(f"  full suite after merging: {_first_line(before)}")
        final = before
        if not before.startswith("PASSED"):
            self.log("  integrator is fixing the merged branch...")
            model = model_for("integrator")
            report = AgentReport("integrator", "integrator", model)
            t0 = time.time()
            try:
                with MCPToolHost(repo_server_params(main)) as host:
                    loop = self._loop("integrator", "integrator", integrator_system(self.use_hints),
                                      LoggingRegistry(host.tools, "integrator", self.log),
                                      self.max_integrator_steps, "planner")
                    res = loop.run(integrator_task(before))
                report.stop_reason, report.steps = res.stop_reason, res.steps
                report.tokens_in, report.tokens_out = res.total_input_tokens, res.total_output_tokens
                report.final_text = res.final_text
            except Exception as e:  # noqa: BLE001
                report.stop_reason = f"error: {type(e).__name__}: {str(e)[:200]}"
            report.wall_s = time.time() - t0
            reports.append(report)
            if _git(main, "status", "--porcelain").strip():
                _git(main, "add", "-A")
                _git(main, *GIT_ID, "commit", "-q", "-m", "integrator: fix the merged branch")
            final = RepoTools(main).run_tests("")
            self.log(f"  full suite after integrator: {_first_line(final)}")
        return before, final

    def _summary(self, main: Path, reports: list[AgentReport], final: str) -> str:
        workers = {r.agent_id: r.final_text or r.stop_reason for r in reports if r.role != "planner"}
        diffstat = _git(main, "diff", "--stat", self._baseline(main), "HEAD")
        loop = self._loop("integrator", "integrator_summary", SUMMARY_SYSTEM, ToolRegistry([]), 2, "planner")
        try:
            return loop.run(summary_task(workers, diffstat, _first_line(final))).final_text.strip()
        except Exception as e:  # noqa: BLE001 - the summary is a nice-to-have
            return f"(summary unavailable: {type(e).__name__})"

    # ---- the whole run -----------------------------------------------
    def run(self) -> TeamResult:
        reports: list[AgentReport] = []
        main = self._setup_workspace()
        self.log(f"run_id={self.run_id}  workspace={main}")

        self.log("\n=== 1. REPO ANALYSIS (plain code) ===")
        repo_map = analyze_repo(main)
        self.log(repo_map.describe())

        self.log(f"\n=== 2. PLANNER ({model_for('planner')}) ===")
        plan = self._plan(repo_map, reports)
        for w in plan.warnings:
            self.log(f"  note: {w}")
        self.log(f"  plan source: {plan.source}")
        for i, wave in enumerate(plan.waves, 1):
            self.log(f"  wave {i}: " + " | ".join(
                f"{t.id} {t.files} after {t.depends_on or '-'}" for t in wave))
            for t in wave:
                self.log(f"     {t.id} notes: {t.notes}")

        for i, wave in enumerate(plan.waves, 1):
            self.log(f"\n=== 3.{i} WAVE {i}: {len(wave)} worker(s) in parallel "
                     f"({model_for('worker')}) ===")
            with ThreadPoolExecutor(max_workers=self.max_parallel) as pool:
                results = list(pool.map(lambda t: self._run_worker(main, t), wave))
            for report, branch in results:
                reports.append(report)
                if _git(main, "rev-list", "--count", f"main..{branch}").strip() != "0":
                    _git(main, *GIT_ID, "merge", "-q", "--no-ff", "-m",
                         f"merge {branch}", branch)
                    self.log(f"  merged {branch} into main")
                else:
                    self.log(f"  {branch} has no changes to merge")
                _git(main, "worktree", "remove", "--force", str(main.parent / f"wt_{branch.split('/')[1]}"))

        self.log(f"\n=== 4. INTEGRATOR ({model_for('integrator')}) ===")
        before, final = self._integrate(main, reports)
        pr = self._summary(main, reports, final)
        return TeamResult(self.run_id, main, repo_map, plan, reports, before, final, pr,
                          self.trace_path)


def plan_as_json(plan: Plan) -> str:
    return json.dumps(
        {"source": plan.source,
         "tasks": [{"id": t.id, "files": t.files, "depends_on": t.depends_on,
                    "tests": t.tests, "notes": t.notes} for t in plan.tasks]},
        indent=2,
    )
