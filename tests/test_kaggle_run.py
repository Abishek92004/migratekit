import shlex
import subprocess
import sys

from scripts.kaggle_run import PRESETS


def _load_commands():
    for preset, lanes in PRESETS.items():
        for cmds in lanes:
            for c in cmds:
                if "scripts.run_load" in c:
                    yield preset, shlex.split(c)


def test_each_session_fits_two_gpus_and_names_are_unique():
    assert all(1 <= len(lanes) <= 2 for lanes in PRESETS.values())
    names = [args[args.index("--name") + 1] for _, args in _load_commands()]
    assert len(names) == len(set(names)), "two experiments would write the same folder"


def test_every_experiment_sets_budget_steps_and_test_wait():
    for preset, args in _load_commands():
        for flag in ("--budget", "--max-steps", "--test-latency", "--policies"):
            assert flag in args, (preset, flag)


def test_dry_run_prints_the_plan():
    out = subprocess.run([sys.executable, "-m", "scripts.kaggle_run", "--preset", "s2",
                          "--dry-run"], capture_output=True, text=True, check=True).stdout
    assert "lane 0 (GPU 0, port 8000)" in out and "lane 1 (GPU 1, port 8001)" in out
    assert "--name e2" in out and "--name wait_30s" in out
