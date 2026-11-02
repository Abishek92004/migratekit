from pathlib import Path

import pytest

pytest.importorskip("mcp")

from migratekit.harness.mcp_client import MCPToolHost, repo_server_params
from migratekit.harness.tools import ToolRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def env(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "a.py").write_text("x = 1\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("def test_a():\n    assert True\n")
    host = MCPToolHost(repo_server_params(tmp_path, project_root=PROJECT_ROOT))
    host.start()
    yield tmp_path, ToolRegistry(host.tools)
    host.close()


def test_tools_are_listed(env):
    _, reg = env
    names = {s["name"] for s in reg.specs()}
    assert names == {"list_dir", "read_file", "search", "write_file", "replace_in_file", "run_tests"}


def test_read_and_write_work(env):
    repo, reg = env
    out, ok = reg.execute("read_file", {"path": "app/a.py"})
    assert ok and "x = 1" in out
    out, ok = reg.execute("write_file", {"path": "app/b.py", "content": "y = 2\n"})
    assert ok and (repo / "app" / "b.py").read_text() == "y = 2\n"


@pytest.mark.parametrize("name,args,fragment", [
    ("read_file", {"path": "../../etc/passwd"}, "outside"),
    ("write_file", {"path": "tests/test_a.py", "content": "x = 1\n"}, "read-only"),
    ("write_file", {"path": "app/bad.py", "content": "def (:\n"}, "invalid Python"),
])
def test_guardrails_surface_as_errors(env, name, args, fragment):
    _, reg = env
    out, ok = reg.execute(name, args)
    assert not ok
    assert fragment in out


def test_test_file_is_unchanged_after_blocked_write(env):
    repo, reg = env
    reg.execute("write_file", {"path": "tests/test_a.py", "content": "x = 1\n"})
    assert "assert True" in (repo / "tests" / "test_a.py").read_text()
