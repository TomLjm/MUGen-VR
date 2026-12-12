#!/usr/bin/env python3
"""Select a fixed held-out evaluation set and representative comparison cases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from mugen.data.manifest import read_jsonl, write_jsonl


def select_rows(rows, sample_count, generation_seed, split="test"):
    candidates = [
        row for row in rows if row.get("split") == split and row.get("status") == "ok"
    ]
    if split not in {"val", "test"} or sample_count < 2:
        raise ValueError("select at least two validation or test videos")
    if len(candidates) < sample_count:
        raise ValueError(f"only {len(candidates)} valid held-out rows")
    ranked = sorted(
        candidates,
        key=lambda row: hashlib.sha256(str(row["video_id"]).encode()).hexdigest(),
    )[:sample_count]
    return [
        {
            "pair_id": row["sample_id"],
            "sample_id": row["sample_id"],
            "video_id": row["video_id"],
            "caption": row["caption"],
            "image_path": row["keyframe_path"],
            "input_audio_path": row["audio_path"],
            "reference_video_path": row["video_path"],
            "generation_seed": generation_seed,
        }
        for row in ranked
    ]


def select_cases(rows, case_count):
    if not 6 <= case_count <= 10:
        raise ValueError("side-by-side case count must be 6-10")
    positions = [round(index * (len(rows) - 1) / (case_count - 1)) for index in range(case_count)]
    return [
        {
            "pair_id": rows[position]["pair_id"],
            "caption": rows[position]["caption"],
            "generation_seed": rows[position]["generation_seed"],
            "selection": "deterministic coverage sample",
        }
        for position in positions
    ]


def main():
    parser = argparse.ArgumentParser(description="Build practical MUGen project evaluation manifests")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--media-manifest")
    source.add_argument("--feature-store", type=Path, help="Use only rows with cached features.")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output", default="data/msrvtt/project_eval_40.jsonl")
    parser.add_argument("--case-output", default="data/msrvtt/project_cases_8.jsonl")
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--pairs-csv", help="Restrict candidates to the exact published video IDs.")
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--generation-seed", type=int, default=42)
    args = parser.parse_args()
    if args.feature_store:
        manifest = json.loads((args.feature_store / "manifest.json").read_bytes())
        rows = [
            row for shard in manifest["shards"]
            for row in read_jsonl(args.feature_store / shard["metadata"])
        ]
        if len(rows) != manifest["rows"] or manifest["feature_source"] != "real":
            raise ValueError("expected a complete real feature store")
    else:
        rows = read_jsonl(args.media_manifest)
    if args.pairs_csv:
        if args.split != "test":
            parser.error("--pairs-csv is reserved for test IDs")
        with open(args.pairs_csv, encoding="utf-8", newline="") as handle:
            video_ids = {row["video_id"] for row in csv.DictReader(handle)}
        rows = [row for row in rows if row["video_id"] in video_ids]
        valid = [row["video_id"] for row in rows if row.get("status") == "ok" and row["split"] == "test"]
        missing = sorted(video_ids - set(valid))
        if missing or len(valid) != args.samples or len(valid) != len(video_ids):
            raise ValueError(f"expected {args.samples} unique matched test videos, missing: {missing}")
    selected = select_rows(rows, args.samples, args.generation_seed, args.split)
    cases = select_cases(selected, args.cases) if len(selected) >= args.cases else selected
    write_jsonl(selected, args.output)
    write_jsonl(cases, args.case_output)
    print(
        {
            "evaluation_manifest": args.output,
            "samples": len(selected),
            "case_manifest": args.case_output,
            "cases": len(cases),
            "generation_seed": args.generation_seed,
        }
    )


if __name__ == "__main__":
    main()
