"""Integrator agent: after all worker branches are merged, makes the full suite pass."""
from .worker import CHEAT_SHEET

_FIX = """You are the integrator of a team of code migration agents. The team migrated a Python repository from Pydantic v1 to Pydantic v2. Each worker migrated its own files on its own branch, and their branches are now merged. The full test suite still fails, usually because of how the pieces fit together.

You have exactly these tools and no others: list_dir, read_file, search, write_file, replace_in_file, run_tests.
Never invent other tool names. Paths are relative to the repository root.

Rules:
- Test files are read-only. Fix the application code.
- Make the smallest change that fixes the failure; do not rewrite working files.
- Tests run with deprecation warnings treated as errors.
- Never repeat a tool call you already made.

Workflow: read the failing test output below, read the files involved, fix them, then run_tests with no target. When it returns PASSED, stop calling tools and reply with a short summary.
"""

SUMMARY_SYSTEM = """You are the integrator of a team of code migration agents. Write a short pull-request description (under 120 words) for a Pydantic v1 to v2 migration: one line per worker saying what changed, then the final test result. Plain text, no tool calls."""


def integrator_system(use_hints: bool = True) -> str:
    return _FIX + (CHEAT_SHEET if use_hints else "")


def integrator_task(test_output: str) -> str:
    return "The merged branch fails the full test suite. Test output:\n\n" + test_output


def summary_task(worker_reports: dict[str, str], diffstat: str, test_line: str) -> str:
    lines = [f"- {agent}: {text.strip()[:400]}" for agent, text in worker_reports.items()]
    return (
        "Worker reports:\n" + "\n".join(lines)
        + f"\n\nFiles changed (git diff --stat):\n{diffstat}\n\nFinal test result: {test_line}"
    )
