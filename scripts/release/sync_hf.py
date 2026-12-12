#!/usr/bin/env python3
"""Sync the public model documentation and Space without uploading weights or media."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from mugen.evaluation.paired_report import validate_report


ROOT = Path(__file__).resolve().parents[2]
MODEL = "TomLjm/MUGen-VR-AnyFlow-Conditioner"
SPACE = "TomLjm/MUGen-VR-Evaluation"


def prepare_updates(api):
    viewer = ROOT / "hf_space"
    report = (ROOT / "reports/project-final/final-report.json").read_bytes()
    results = json.loads((viewer / "results.json").read_bytes())
    with (viewer / "pairs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads(report)
    validate_report(rows, summary)
    if summary["metrics"] != results["metrics"]:
        raise ValueError("Space, CSV and evaluation report must agree")
    if summary["protocol"] != results["evaluation"]:
        raise ValueError("Space and report protocols differ")

    model_info = api.model_info(MODEL)
    space_info = api.space_info(SPACE)
    assets = {item.rfilename for item in space_info.siblings}
    for case in results["cases"]:
        for field in ("b0_video", "b3_video"):
            if case[field] not in assets:
                raise ValueError(f"missing hosted example: {case[field]}")

    model_files = {"README.md": (ROOT / "MODEL_CARD.md").read_bytes(), "evaluation.json": report}
    manifest_path = hf_hub_download(MODEL, "MANIFEST.json", revision=model_info.sha)
    manifest = json.loads(Path(manifest_path).read_bytes())
    listed = {item["name"]: item for item in manifest["files"]}
    for name, content in model_files.items():
        listed[name].update(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
    model_files["MANIFEST.json"] = json.dumps(manifest, indent=2).encode("utf-8")
    space_files = {
        name: (viewer / name).read_bytes()
        for name in ("README.md", "index.html", "results.json", "pairs.csv")
    }
    return [
        ("model", MODEL, model_info.sha, model_files),
        ("space", SPACE, space_info.sha, space_files),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Commit the verified updates to the Hub.")
    args = parser.parse_args()
    api = HfApi()
    for kind, repo, revision, files in prepare_updates(api):
        existing = set(api.list_repo_files(repo, repo_type=kind, revision=revision))
        changes = []
        for name, content in files.items():
            if name in existing:
                old = hf_hub_download(repo, name, repo_type=kind, revision=revision)
                if Path(old).read_bytes() == content:
                    continue
            changes.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=content))
        print(repo, [op.path_in_repo for op in changes])
        if args.publish and changes:
            commit = api.create_commit(
                repo_id=repo,
                repo_type=kind,
                parent_commit=revision,
                operations=changes,
                commit_message="Document the conditioner and publish all 40 paired VBench scores",
            )
            for op in changes:
                remote = hf_hub_download(repo, op.path_in_repo, repo_type=kind, revision=commit.oid)
                if Path(remote).read_bytes() != files[op.path_in_repo]:
                    raise RuntimeError(f"Hub verification failed for {repo}/{op.path_in_repo}")
            print(commit.commit_url)


if __name__ == "__main__":
    main()
