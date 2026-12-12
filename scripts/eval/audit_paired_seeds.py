#!/usr/bin/env python3
"""Audit one or more matched runs, each exported with build_paired_report.py."""

import argparse
import csv
import json
from pathlib import Path

from mugen.evaluation.seed_audit import audit_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runs = []
    for path in args.pairs:
        with path.open(encoding="utf-8", newline="") as handle:
            runs.append(list(csv.DictReader(handle)))
    report = json.dumps(audit_runs(runs), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
