"""Export matched VBench videos and recompute the release statistics from the public CSV."""

import json
import math
import re
from pathlib import Path

from .statistics import paired_bootstrap_delta


DIMENSIONS = (
    "subject_consistency",
    "motion_smoothness",
    "temporal_flickering",
    "aesthetic_quality",
    "imaging_quality",
)
FIELDS = ["video_id", "generation_seed"] + [
    f"{metric}_{column}" for metric in DIMENSIONS for column in ("b0", "b3", "delta")
]


def read_vbench(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {}
    for metric in DIMENSIONS:
        aggregate, videos = raw[metric]
        # VBench reports per-video MUSIQ in points, but its aggregate on a 0–1 scale.
        divisor = 100 if metric == "imaging_quality" else 1
        scores = {}
        for video in videos:
            video_id = Path(video["video_path"].replace("\\", "/")).stem
            if video_id in scores:
                raise ValueError(f"duplicate {metric} video: {video_id}")
            scores[video_id] = float(video["video_results"]) / divisor
        if not scores or not math.isclose(
            math.fsum(scores.values()) / len(scores), float(aggregate), abs_tol=1e-6
        ):
            raise ValueError(f"{metric}: per-video mean disagrees with aggregate in {path}")
        result[metric] = scores
    return result


def pair_scores(baseline, mugen, seed):
    b0, b3 = read_vbench(baseline), read_vbench(mugen)
    ids = set(b0[DIMENSIONS[0]])
    for scores in (b0, b3):
        for metric, values in scores.items():
            if set(values) != ids:
                raise ValueError(f"unmatched video IDs for {metric}")
    rows = []
    for video_id in sorted(ids):
        row = {"video_id": video_id, "generation_seed": seed}
        for metric in DIMENSIONS:
            before, after = b0[metric][video_id], b3[metric][video_id]
            row[f"{metric}_b0"] = before
            row[f"{metric}_b3"] = after
            row[f"{metric}_delta"] = after - before
        rows.append(row)
    return rows


def validate_pairs(rows):
    ids = [row["video_id"] for row in rows]
    if len(set(ids)) != len(rows) or len(rows) < 2:
        raise ValueError("expected at least two distinct videos and one row per video")
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", key) for key in ids):
        raise ValueError("video_id must be a plain identifier")
    seeds = {int(row["generation_seed"]) for row in rows}
    if len(seeds) != 1:
        raise ValueError("expected one generation seed")
    rows = sorted(rows, key=lambda row: row["video_id"])
    for metric in DIMENSIONS:
        before = [float(row[f"{metric}_b0"]) for row in rows]
        after = [float(row[f"{metric}_b3"]) for row in rows]
        for row, b0, b3 in zip(rows, before, after):
            if not math.isfinite(b0) or not math.isfinite(b3) or not math.isclose(
                float(row[f"{metric}_delta"]), b3 - b0, abs_tol=1e-12
            ):
                raise ValueError(f"invalid {metric} scores for {row['video_id']}")
    return rows, seeds.pop()


def summarize(rows, condition_scale, bootstrap_seed=42):
    rows, generation_seed = validate_pairs(rows)
    if not math.isfinite(condition_scale):
        raise ValueError("expected a finite condition scale")
    metrics = []
    for metric in DIMENSIONS:
        before = [float(row[f"{metric}_b0"]) for row in rows]
        after = [float(row[f"{metric}_b3"]) for row in rows]
        stats = paired_bootstrap_delta(after, before, seed=bootstrap_seed)
        metrics.append({
            "name": metric,
            "baseline": math.fsum(before) / len(rows),
            "mugen": math.fsum(after) / len(rows),
            "absolute_change": stats["delta"],
            "ci_lower": stats["ci_lower"],
            "ci_upper": stats["ci_upper"],
            "improved": sum(b3 > b0 for b0, b3 in zip(before, after)),
            "tied": sum(b3 == b0 for b0, b3 in zip(before, after)),
        })
    return {
        "schema_version": 2,
        "title": "Paired MSR-VTT evaluation",
        "protocol": {
            "samples": len(rows),
            "generation_seed": generation_seed,
            "backbone": "frozen AnyFlow-FAR 1.3B",
            "condition_scale": condition_scale,
            "bootstrap": {
                "unit": "video_id",
                "method": "paired percentile",
                "samples": stats["bootstrap_samples"],
                "confidence": stats["confidence"],
                "seed": bootstrap_seed,
            },
        },
        "metrics": metrics,
    }


def validate_report(rows, report):
    """Compare exported scores with tolerances for platform-dependent float rounding."""
    expected = summarize(rows, report["protocol"]["condition_scale"])
    if expected["protocol"] != report["protocol"] or len(report["metrics"]) != len(DIMENSIONS):
        raise ValueError("paired CSV and report protocols differ")
    for computed, saved in zip(expected["metrics"], report["metrics"]):
        if computed["name"] != saved["name"] or any(
            not math.isclose(computed[key], saved[key], rel_tol=0.0, abs_tol=1e-12)
            for key in computed if key != "name"
        ):
            raise ValueError(f"paired CSV and report differ for {computed['name']}")
