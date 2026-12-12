#!/usr/bin/env python3
"""Export matched VBench videos and recompute the release statistics from the public CSV."""

import argparse
import csv
import json
from pathlib import Path

from mugen.evaluation.paired_report import FIELDS, pair_scores, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-csv", type=Path)
    source.add_argument("--baseline", type=Path)
    parser.add_argument("--mugen", type=Path)
    parser.add_argument("--generation-seed", type=int, default=42)
    parser.add_argument("--condition-scale", type=float, default=0.05)
    parser.add_argument("--pairs-output", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.from_csv:
        if args.mugen or args.pairs_output:
            parser.error("--mugen and --pairs-output are only valid with --baseline")
        with args.from_csv.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        if not args.mugen or not args.pairs_output:
            parser.error("--baseline requires --mugen and --pairs-output")
        rows = pair_scores(args.baseline, args.mugen, args.generation_seed)
    report = summarize(rows, args.condition_scale)
    if args.pairs_output:
        args.pairs_output.parent.mkdir(parents=True, exist_ok=True)
        with args.pairs_output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
