import csv
import json
from pathlib import Path

import pytest

from mugen.evaluation.paired_report import DIMENSIONS, pair_scores, summarize


ROOT = Path(__file__).resolve().parents[1]


def test_public_csv_reproduces_report_and_gallery():
    with (ROOT / "hf_space/pairs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    report = json.loads((ROOT / "reports/project-final/final-report.json").read_text(encoding="utf-8"))
    space = json.loads((ROOT / "hf_space/results.json").read_text(encoding="utf-8"))
    actual = summarize(rows, report["protocol"]["condition_scale"])
    assert len(rows) == 40
    assert actual["protocol"] == report["protocol"] == space["evaluation"]
    assert len(report["metrics"]) == len(DIMENSIONS)
    assert space["metrics"] == report["metrics"]
    for computed, saved in zip(actual["metrics"], report["metrics"]):
        assert computed["name"] == saved["name"]
        for key in ("baseline", "mugen", "absolute_change", "ci_lower", "ci_upper", "improved", "tied"):
            assert computed[key] == pytest.approx(saved[key], abs=1e-12)
    ranked = sorted(rows, key=lambda row: float(row["subject_consistency_delta"]), reverse=True)
    assert len(space["cases"]) == 8
    for case, row in zip(space["cases"], ranked):
        assert case["pair_id"] == "test:" + row["video_id"]
        assert case["subject_consistency_change"] == pytest.approx(float(row["subject_consistency_delta"]))


def test_raw_scores_are_matched_by_id_and_imaging_units_are_normalized(tmp_path):
    def write(variant, ids):
        path = tmp_path / f"{variant}.json"
        data = {}
        for metric in DIMENSIONS:
            scale = 100 if metric == "imaging_quality" else 1
            data[metric] = [0.5, [
                {"video_path": f"{variant}/{key}.mp4", "video_results": value * scale}
                for key, value in zip(ids, [0.4, 0.6])
            ]]
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    b0 = write("B0", ["a", "b"])
    rows = pair_scores(b0, write("B3", ["b", "a"]), 42)
    assert rows[0]["imaging_quality_delta"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="unmatched"):
        pair_scores(b0, write("B3", ["a", "c"]), 42)
    with pytest.raises(ValueError, match="duplicate"):
        pair_scores(b0, write("B3", ["a", "a"]), 42)
