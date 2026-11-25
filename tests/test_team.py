import json

import pytest

from migratekit.agents.planner import PlanError, fallback_plan, parse_plan
from migratekit.repo_map import analyze_repo
from migratekit.repo_tools import GuardrailError, RepoTools

SHOP = "samples/pydantic_v1_shop"


class NoRunner:
    def run(self, repo_root, target):
        return 0, ""


def test_repo_map_finds_modules_imports_and_tests():
    m = analyze_repo(SHOP)
    assert set(m.modules) == {"app/user.py", "app/product.py", "app/order.py", "app/report.py"}
    assert m.modules["app/order.py"].imports == ["app/product.py", "app/user.py"]
    assert m.test_deps["tests/test_report.py"] == ["app/product.py", "app/report.py"]


def test_fallback_plan_orders_waves_by_imports():
    plan = fallback_plan(analyze_repo(SHOP))
    waves = [sorted(f for t in w for f in t.files) for w in plan.waves]
    assert waves == [["app/product.py", "app/user.py"], ["app/order.py", "app/report.py"]]
    tests = {t.files[0]: t.tests for t in plan.tasks}
    assert tests["app/user.py"] == ["tests/test_user.py"]
    assert tests["app/order.py"] == ["tests/test_order.py"]


def test_llm_plan_gets_missing_dependencies_added():
    reply = json.dumps({"tasks": [
        {"id": "a", "files": ["app/user.py", "app/product.py"], "depends_on": []},
        {"id": "b", "files": ["app/order.py"], "depends_on": []},
        {"id": "c", "files": ["app/report.py"]},
    ]})
    plan = parse_plan("```json\n" + reply + "\n```", analyze_repo(SHOP))
    assert [[t.id for t in w] for w in plan.waves] == [["a"], ["b", "c"]]
    assert plan.warnings  # the dependencies it forgot were reported


@pytest.mark.parametrize("reply", [
    "no json here",
    json.dumps({"tasks": [{"id": "a", "files": ["app/user.py"]}]}),           # leaves files out
    json.dumps({"tasks": [{"id": "a", "files": ["app/nope.py"]}]}),           # invented file
    json.dumps({"tasks": [{"id": "a", "files": ["app/user.py", "app/user.py"]}]}),
])
def test_bad_plans_are_rejected(reply):
    with pytest.raises(PlanError):
        parse_plan(reply, analyze_repo(SHOP))


def test_worker_can_only_write_its_own_files(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "a.py").write_text("x = 1\n")
    (tmp_path / "app" / "b.py").write_text("y = 1\n")
    rt = RepoTools(tmp_path, runner=NoRunner(), writable=["app/a.py"])
    rt.write_file("app/a.py", "x = 2\n")
    with pytest.raises(GuardrailError, match="assigned files"):
        rt.write_file("app/b.py", "y = 2\n")
    with pytest.raises(GuardrailError, match="assigned files"):
        rt.replace_in_file("app/b.py", "y = 1", "y = 3")
