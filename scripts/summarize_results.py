"""Print (and save) the result tables for an experiment or for replay files.

  python -m scripts.summarize_results results/<exp>
  python -m scripts.summarize_results --replay results/replay_c4.jsonl results/replay_c16.jsonl
"""
import argparse
import sys
from pathlib import Path

from migratekit.analysis.summarize import summarize_experiment, summarize_replay


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--replay", action="store_true", help="paths are replay JSONL files")
    args = ap.parse_args()
    if args.replay:
        print(summarize_replay(args.paths))
        return
    for exp in args.paths:
        text = summarize_experiment(exp)
        (Path(exp) / "summary.md").write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
