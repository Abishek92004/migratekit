"""Step 4: a single worker agent migrates the sample repo through MCP tools.

Run from the project root (Docker engine running, GROQ_API_KEY in .env):
    python -m scripts.run_step4
    python -m scripts.run_step4 --no-hints --max-steps 20
"""
import argparse
import difflib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

from migratekit.agents.worker import WORKER_TASK, worker_system
from migratekit.config import model_for
from migratekit.harness import AgentLoop, GroqClient, ToolRegistry
from migratekit.harness.mcp_client import MCPToolHost, repo_server_params
from migratekit.repo_tools import RepoTools
from migratekit.tracing import Tracer, read_events
from scripts.check_step3a import MODELS_V2, SERVICE_V2

SAMPLE = Path("samples/pydantic_v1_demo")

OLD_PATTERNS = {
    "@validator": r"@validator\b",
    "@root_validator": r"@root_validator\b",
    "class Config": r"^\s*class Config\b",
    ".dict(": r"\.dict\(",
    ".json(": r"\.json\(",
    "parse_obj": r"\bparse_obj\b",
    "parse_raw": r"\bparse_raw\b",
}


def docker_engine_up() -> bool:
    try:
        p = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True, text=True, timeout=20,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return p.returncode == 0 and bool(p.stdout.strip())


def protected_snapshot(root: Path) -> dict[str, bytes]:
    files = [root / "pytest.ini"] + sorted((root / "tests").rglob("*"))
    return {
        f.relative_to(root).as_posix(): f.read_bytes()
        for f in files if f.is_file()
    }


def leftovers(root: Path) -> list[str]:
    found = []
    for f in sorted((root / "app").rglob("*.py")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for label, rx in OLD_PATTERNS.items():
                if re.search(rx, line):
                    found.append(f"{f.relative_to(root).as_posix()}:{n}: {label}")
    return found


def compare_with_reference(root: Path) -> None:
    for rel, ref in (("app/models.py", MODELS_V2), ("app/service.py", SERVICE_V2)):
        got = (root / rel).read_text(encoding="utf-8")
        if got.strip() == ref.strip():
            print(f"   {rel}: identical to the scripted reference")
            continue
        diff = list(difflib.unified_diff(
            ref.splitlines(), got.splitlines(), "reference", "agent", lineterm="", n=1,
        ))
        print(f"   {rel}: differs from the reference (not necessarily wrong):")
        for line in diff[:30]:
            print("     " + line)
        if len(diff) > 30:
            print(f"     ...[{len(diff) - 30} more diff lines]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=150_000)
    ap.add_argument("--no-hints", action="store_true",
                    help="leave the v1->v2 cheat sheet out of the prompt")
    args = ap.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY not found. Add it to the .env file in the project root.")
    if not SAMPLE.is_dir():
        sys.exit(f"Sample repo not found at {SAMPLE}. Run from the project root.")
    if not docker_engine_up():
        sys.exit("Docker engine is not running. Start Docker Desktop, wait for "
                 "'Engine running', then try again.")

    work = Path(tempfile.mkdtemp(prefix="migratekit_")) / "repo"
    shutil.copytree(SAMPLE, work)
    before = protected_snapshot(work)

    run_id = uuid.uuid4().hex[:8]
    trace_path = Path("traces") / f"{run_id}.jsonl"
    model = model_for("worker")
    print(f"run_id={run_id}  model={model}  hints={'off' if args.no_hints else 'on'}")
    print(f"Working copy: {work}\n")

    with MCPToolHost(repo_server_params(work)) as host:
        loop = AgentLoop(
            client=GroqClient(model),
            tools=ToolRegistry(host.tools),
            tracer=Tracer(trace_path),
            run_id=run_id,
            agent_id="worker_1",
            system=worker_system(use_hints=not args.no_hints),
            max_steps=args.max_steps,
            max_total_tokens=args.max_tokens,
            max_llm_retries=6,
            retry_base_delay_s=10,
            checkpoint_path=Path("traces") / f"{run_id}.ckpt.json",
        )
        result = loop.run(WORKER_TASK)

    print("=== AGENT'S FINAL ANSWER ===")
    print(result.final_text or "(empty)")
    print(f"\nsteps={result.steps}  stop={result.stop_reason}  "
          f"tokens_in={result.total_input_tokens}  tokens_out={result.total_output_tokens}")

    # ---- referee: plain code, does not trust the agent ----
    print("\n=== REFEREE ===")
    tests_out = RepoTools(work).run_tests("")
    passed = tests_out.startswith("PASSED")
    print("Tests:", tests_out.splitlines()[0])
    if not passed:
        print("\n".join(tests_out.splitlines()[1:12]))

    after = protected_snapshot(work)
    tampered = sorted(k for k in before if after.get(k) != before[k])
    print("Test files untouched:", "yes" if not tampered else f"NO -> {tampered}")

    left = leftovers(work)
    print("Leftover v1 constructs:", "none" if not left else "")
    for item in left:
        print("   " + item)

    print("\nComparison with the scripted reference migration:")
    compare_with_reference(work)

    # ---- trace summary: raw material for the paper's metrics ----
    events = list(read_events(trace_path))
    llm = [e for e in events if e.type == "llm_call"]
    tool = [e for e in events if e.type == "tool_call"]
    by_tool = Counter(e.tool for e in tool)
    failed = [e for e in tool if not e.success]
    unknown = sum(1 for e in failed if (e.error or "").startswith("Unknown tool"))
    print("\n=== TRACE SUMMARY ===")
    print(f"LLM calls: {len(llm)} ({sum(not e.success for e in llm)} failed/retried)")
    print(f"Tool calls: {len(tool)} -> {dict(by_tool)}")
    print(f"Failed tool calls: {len(failed)} (invented tool names: {unknown})")
    print(f"Time in LLM calls: {sum(e.duration_s for e in llm):.1f}s")
    print(f"Trace: {trace_path}")

    ok = passed and not tampered and not left
    print("\nVERDICT:", "SUCCESS" if ok else "NOT YET (this is still useful data)")
    print(f"Result left in {work} for inspection.")


if __name__ == "__main__":
    main()
