"""Multi-agent demo: planner -> parallel workers (git worktrees) -> integrator.

Run from the project root (Docker engine running, GROQ_API_KEY in .env):
    python -m scripts.demo_team
    python -m scripts.demo_team --repo samples/pydantic_v1_demo --no-hints
"""
import argparse
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

from migratekit.orchestrator import TeamOrchestrator, _git
from migratekit.repo_map import protected_snapshot, v1_hits
from migratekit.tracing import read_events


def docker_engine_up() -> bool:
    try:
        p = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                           capture_output=True, text=True, timeout=20)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return p.returncode == 0 and bool(p.stdout.strip())


def agent_table(trace: Path) -> list[str]:
    stats = defaultdict(lambda: defaultdict(float))
    models = {}
    for e in read_events(trace):
        s = stats[e.agent_id]
        if e.type == "llm_call":
            models[e.agent_id] = e.model
            s["llm"] += 1
            s["llm_fail"] += not e.success
            s["tok_in"] += e.prompt_tokens
            s["tok_out"] += e.completion_tokens
            s["llm_s"] += e.duration_s
        elif e.type == "tool_call":
            s["tools"] += 1
            s["tool_fail"] += not e.success
            s["invented"] += (e.error or "").startswith("Unknown tool")
            s["tool_s"] += e.duration_s
    rows = [f"{'agent':<22}{'model':<26}{'LLM':>5}{'retry':>6}{'tools':>6}{'fail':>5}"
            f"{'invent':>7}{'tok_in':>9}{'tok_out':>8}{'LLM s':>7}{'tool s':>7}"]
    for agent, s in stats.items():
        rows.append(f"{agent:<22}{models.get(agent, '-'):<26}{int(s['llm']):>5}{int(s['llm_fail']):>6}"
                    f"{int(s['tools']):>6}{int(s['tool_fail']):>5}{int(s['invented']):>7}"
                    f"{int(s['tok_in']):>9}{int(s['tok_out']):>8}{s['llm_s']:>7.0f}{s['tool_s']:>7.0f}")
    return rows


def main() -> None:
    # Model text can contain characters the Windows console code page cannot show.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="samples/pydantic_v1_shop")
    ap.add_argument("--max-steps", type=int, default=14, help="step budget per worker")
    ap.add_argument("--parallel", type=int, default=4, help="max workers at once")
    ap.add_argument("--no-hints", action="store_true", help="leave the v1->v2 cheat sheet out")
    args = ap.parse_args()

    src = Path(args.repo)
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY not found. Add it to the .env file in the project root.")
    if not src.is_dir():
        sys.exit(f"Repo not found: {src}. Run from the project root.")
    if not docker_engine_up():
        sys.exit("Docker engine is not running. Start Docker Desktop and wait for 'Engine running'.")

    orch = TeamOrchestrator(src, max_worker_steps=args.max_steps, max_parallel=args.parallel,
                            use_hints=not args.no_hints, log=lambda m: print(m, flush=True))
    result = orch.run()
    work = result.work

    # ---- referee: plain code, trusts no agent ----
    print("\n=== 5. REFEREE (plain code) ===")
    passed = result.final_tests.startswith("PASSED")
    print("Full test suite:", result.final_tests.strip().splitlines()[0],
          "|", result.final_tests.strip().splitlines()[-1])
    if not passed:
        print("\n".join(result.final_tests.splitlines()[1:15]))
    before, after = protected_snapshot(src), protected_snapshot(work)
    tampered = sorted(k for k in before if after.get(k) != before[k])
    print("Test files untouched:", "yes" if not tampered else f"NO -> {tampered}")
    left = [f"{m}:{h}" for m in result.repo_map.modules
            for h in v1_hits((work / m).read_text(encoding="utf-8"))]
    print("Leftover v1 constructs:", "none" if not left else "")
    for item in left:
        print("   " + item)
    fixed_by_integrator = not result.tests_before_fix.startswith("PASSED")
    print("Integrator had to fix the merge:", "yes" if fixed_by_integrator else "no")

    print("\nGit history of the integrated repo:")
    print(_git(work, "log", "--graph", "--oneline", "--all").rstrip())

    print("\n=== 6. PER-AGENT TRACE SUMMARY ===")
    for row in agent_table(result.trace_path):
        print(row)
    total_wall = sum(r.wall_s for r in result.reports if r.role == "worker")
    print(f"\nWorker time if run one after another: {total_wall:.0f}s "
          f"(they ran in {len(result.plan.waves)} parallel waves)")
    print(f"Trace: {result.trace_path}")

    print("\n=== 7. PULL-REQUEST SUMMARY (integrator) ===")
    print(result.pr_summary)

    ok = passed and not tampered and not left
    print("\nVERDICT:", "SUCCESS" if ok else "NOT YET (still useful data)")
    print(f"Integrated repo left in {work} for inspection "
          f"(try: git -C {work} log --stat).")


if __name__ == "__main__":
    main()
