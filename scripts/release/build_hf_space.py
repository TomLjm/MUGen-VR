#!/usr/bin/env python3
"""Build the static Hugging Face Space from verified project evaluation artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

from mugen.evaluation.paired_report import validate_report


def load_jsonl(paths):
    rows = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def summarize_gates(gates):
    if gates is None:
        return []
    values = np.asarray(gates, dtype=np.float64)
    if values.ndim < 1:
        return []
    means = values.reshape(-1, values.shape[-1]).mean(axis=0)
    return [round(float(value), 6) for value in means]


def build_space(ablation_rows, report, cases, output_dir, existing_results):
    output_dir = Path(output_dir)
    assets = output_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    by_key = {(str(row["pair_id"]), row["variant"]): row for row in ablation_rows}
    built_cases = []
    for case in cases:
        pair_id = str(case["pair_id"])
        b0 = by_key.get((pair_id, "B0"))
        b3 = by_key.get((pair_id, "B3"))
        if b0 is None or b3 is None:
            raise ValueError(f"missing B0/B3 generated pair for showcase case: {pair_id}")
        safe_id = "".join(character if character.isalnum() else "-" for character in pair_id)
        relative_b0 = Path("assets") / f"{safe_id}-b0.mp4"
        relative_b3 = Path("assets") / f"{safe_id}-b3.mp4"
        shutil.copy2(b0["generated_video_path"], output_dir / relative_b0)
        shutil.copy2(b3["generated_video_path"], output_dir / relative_b3)
        built_cases.append(
            {
                "pair_id": pair_id,
                "caption": case["caption"],
                "generation_seed": case["generation_seed"],
                "b0_video": relative_b0.as_posix(),
                "b3_video": relative_b3.as_posix(),
                "b0_seconds": b0["metrics"]["latency_seconds"],
                "b3_seconds": b3["metrics"]["latency_seconds"],
                "references": [item["sample_id"] for item in b3.get("references", [])],
                "reference_captions": {
                    item["sample_id"]: item["caption"]
                    for item in b3.get("references", []) if item.get("caption")
                },
                "gates": summarize_gates(b3.get("gates")),
                "note": case.get("selection", "Fixed held-out pair."),
                "subject_consistency_change": case.get("subject_consistency_change"),
            }
        )
    active = {case[key] for case in built_cases for key in ("b0_video", "b3_video")}
    for stale_video in assets.glob("*.mp4"):
        if stale_video.relative_to(output_dir).as_posix() not in active:
            stale_video.unlink()
    payload = {
        **existing_results,
        "status": "held-out-evaluation-complete",
        "evaluation": report["protocol"],
        "metrics": report["metrics"],
        "cases": built_cases,
    }
    (output_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def parse_args():
    parser = argparse.ArgumentParser(description="Build static MUGen Hugging Face Space")
    parser.add_argument("--ablation-input", nargs="+", required=True)
    parser.add_argument("--final-report", required=True)
    parser.add_argument("--case-manifest", required=True)
    parser.add_argument("--pairs-csv", type=Path, help="Defaults to pairs.csv in the Space directory.")
    parser.add_argument("--output-dir", default="hf_space")
    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    report = json.loads(Path(args.final_report).read_text(encoding="utf-8"))
    source = args.pairs_csv or output_dir / "pairs.csv"
    with source.open(encoding="utf-8", newline="") as handle:
        validate_report(list(csv.DictReader(handle)), report)
    results_path = output_dir / "results.json"
    payload = build_space(
        load_jsonl(args.ablation_input),
        report,
        load_jsonl([args.case_manifest]),
        output_dir,
        json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {},
    )
    target = output_dir / "pairs.csv"
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    print(json.dumps({"output": str(output_dir), "cases": len(payload["cases"])}))


if __name__ == "__main__":
    main()
