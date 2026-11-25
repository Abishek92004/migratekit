"""Planner agent: turns the repo map into an ordered set of worker tasks.

The LLM proposes the grouping and short per-task notes. Plain code then checks the
plan, adds any missing import dependencies, and assigns tests. If the LLM's plan
is unusable, a plan is built from the import graph alone.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from migratekit.repo_map import RepoMap

PLANNER_SYSTEM = """You are the planner of a team of code migration agents. The team migrates a Python repository from Pydantic v1 to Pydantic v2.

You receive a map of the modules that need migration: their imports, the v1 constructs found in them, and their tests. Split the work into tasks for parallel workers.

Rules:
- Every listed module must be in exactly one task. Do not invent files.
- Usually one module per task, so workers can run in parallel.
- A module that imports another listed module must come after it: list the earlier task's id in depends_on.
- notes: one or two short sentences telling the worker which v1 constructs to convert.

Reply with JSON only, no prose and no code fences, in this shape:
{"tasks": [{"id": "t1", "files": ["app/x.py"], "depends_on": [], "notes": "..."}]}
"""


class PlanError(ValueError):
    pass


@dataclass
class Task:
    id: str
    files: list[str]
    depends_on: list[str] = field(default_factory=list)
    notes: str = ""
    tests: list[str] = field(default_factory=list)


@dataclass
class Plan:
    tasks: list[Task]
    source: str                      # "llm" or "fallback"
    waves: list[list[Task]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def planner_prompt(repo_map: RepoMap) -> str:
    return "Modules that need migration:\n" + repo_map.describe()


def _extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise PlanError("no JSON object in the planner's reply")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise PlanError(f"invalid JSON: {e}") from None


def _finish(tasks: list[Task], repo_map: RepoMap, source: str, warnings: list[str]) -> Plan:
    """Add import dependencies, order tasks into waves, assign tests."""
    owner = {f: t.id for t in tasks for f in t.files}
    by_id = {t.id: t for t in tasks}
    for t in tasks:
        for f in t.files:
            for dep in repo_map.modules[f].imports:
                d = owner[dep]
                if d != t.id and d not in t.depends_on:
                    t.depends_on.append(d)
                    if source == "llm":
                        warnings.append(f"added missing dependency {t.id} -> {d} ({f} imports {dep})")
        unknown = [d for d in t.depends_on if d not in by_id]
        if unknown:
            raise PlanError(f"task {t.id} depends on unknown tasks {unknown}")

    waves: list[list[Task]] = []
    done: set[str] = set()
    while len(done) < len(tasks):
        ready = [t for t in tasks if t.id not in done and set(t.depends_on) <= done]
        if not ready:
            raise PlanError("the task dependencies contain a cycle")
        waves.append(ready)
        done.update(t.id for t in ready)

    # A worker runs the tests whose migrated imports are all finished once its
    # task is done. Each test goes to the earliest task where that is true.
    # (A test needing two tasks of the same wave is left to the integrator's full run.)
    finished: set[str] = set()
    for wave in waves:
        wave_files = {f for t in wave for f in t.files}
        for t in wave:
            before = finished | set(t.files)
            t.tests = sorted(
                test for test, deps in repo_map.test_deps.items()
                if deps and set(deps) <= before and not set(deps) <= finished
                and set(deps) & set(t.files)
            )
        finished |= wave_files
    return Plan(tasks=tasks, source=source, waves=waves, warnings=warnings)


def parse_plan(text: str, repo_map: RepoMap) -> Plan:
    data = _extract_json(text)
    raw = data.get("tasks")
    if not isinstance(raw, list) or not raw:
        raise PlanError("'tasks' must be a non-empty list")
    tasks: list[Task] = []
    seen: dict[str, str] = {}
    for i, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise PlanError("each task must be an object")
        tid = re.sub(r"[^A-Za-z0-9_-]", "_", str(item.get("id") or f"t{i}"))
        files = item.get("files") or []
        if not isinstance(files, list) or not files:
            raise PlanError(f"task {tid} has no files")
        for f in files:
            if f not in repo_map.modules:
                raise PlanError(f"task {tid} names an unknown file: {f}")
            if f in seen:
                raise PlanError(f"{f} is in both {seen[f]} and {tid}")
            seen[f] = tid
        deps = [str(d) for d in item.get("depends_on") or []]
        tasks.append(Task(tid, list(files), deps, str(item.get("notes") or "")))
    missing = set(repo_map.modules) - set(seen)
    if missing:
        raise PlanError(f"the plan leaves out {sorted(missing)}")
    return _finish(tasks, repo_map, "llm", [])


def fallback_plan(repo_map: RepoMap, warnings: list[str] | None = None) -> Plan:
    """One task per module, ordered by the import graph."""
    tasks = [
        Task(
            id="t_" + re.sub(r"[^A-Za-z0-9]+", "_", m.path.removesuffix(".py")),
            files=[m.path],
            notes="Convert: " + ", ".join(sorted({h.split(": ", 1)[1] for h in m.v1})),
        )
        for m in repo_map.modules.values()
    ]
    return _finish(tasks, repo_map, "fallback", list(warnings or []))
