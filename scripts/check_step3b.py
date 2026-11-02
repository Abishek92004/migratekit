"""Step 3b check: the 3a flow, but through MCP servers. No LLM involved.

Run from the project root:
    python -m scripts.check_step3b
"""
import shutil
import tempfile
from pathlib import Path

from migratekit.harness.mcp_client import MCPToolHost, repo_server_params
from migratekit.harness.tools import ToolRegistry
from scripts.check_step3a import MODELS_V2, SERVICE_V2, head

SAMPLE = Path("samples/pydantic_v1_demo")


def main() -> None:
    if not SAMPLE.is_dir():
        raise SystemExit(f"Sample repo not found at {SAMPLE}. Run from the project root.")

    work = Path(tempfile.mkdtemp(prefix="migratekit_")) / "repo"
    shutil.copytree(SAMPLE, work)
    (work / ".env").write_text("SECRET=1\n")
    print(f"Working copy: {work}\n")

    with MCPToolHost(repo_server_params(work)) as host:
        reg = ToolRegistry(host.tools)
        print("Tools discovered over MCP:", ", ".join(t.name for t in host.tools))

        print("\n1) list_dir:")
        out, ok = reg.execute("list_dir", {"path": "."})
        assert ok, out
        print(out)

        print("\n2) Tests BEFORE migration (should FAIL):")
        out, ok = reg.execute("run_tests", {})
        print(head(out))
        assert out.startswith("FAILED"), "baseline should fail on Pydantic v2"

        print("\n3) Guardrails through MCP (each must be blocked):")
        attempts = {
            "read outside the repo": ("read_file", {"path": "../../../etc/passwd"}),
            "read .env": ("read_file", {"path": ".env"}),
            "edit a test file": ("write_file", {"path": "tests/test_models.py", "content": "x = 1\n"}),
            "write invalid Python": ("write_file", {"path": "app/bad.py", "content": "def (:\n"}),
        }
        for label, (tool, args) in attempts.items():
            out, ok = reg.execute(tool, args)
            if ok:
                raise SystemExit(f"GUARDRAIL FAILURE: allowed to {label}")
            print(f"   blocked: {label} -> {out}")

        print("\n4) Applying the hand-written v2 migration through MCP...")
        for path, content in (("app/models.py", MODELS_V2), ("app/service.py", SERVICE_V2)):
            out, ok = reg.execute("write_file", {"path": path, "content": content})
            assert ok, out
            print("  ", out)

        print("\n5) Tests AFTER migration (should PASS):")
        out, ok = reg.execute("run_tests", {})
        print(head(out))
        assert out.startswith("PASSED"), "migrated code should pass"

    shutil.rmtree(work.parent, ignore_errors=True)
    print("\nStep 3b check complete: MCP servers, adapter, guardrails and sandbox work together.")


if __name__ == "__main__":
    main()
