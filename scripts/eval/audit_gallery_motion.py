#!/usr/bin/env python3
"""Measure pixel change in the selected Space videos with FFmpeg and NumPy."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


def decode(path, ffmpeg):
    command = [
        ffmpeg, "-v", "error", "-nostdin", "-i", str(path), "-vf", "scale=224:128:flags=area",
        "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ]
    raw = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 128, 224)
    if len(frames) < 2:
        raise ValueError(f"Too few frames in {path}")
    return frames.astype(np.float32) / 255


def measure(baseline, conditioned):
    if baseline.shape != conditioned.shape:
        raise ValueError("Both videos must have the same frame count and spatial size")
    return {
        "frames": len(baseline),
        "b0_change": float(np.abs(np.diff(baseline, axis=0)).mean()),
        "b3_change": float(np.abs(np.diff(conditioned, axis=0)).mean()),
        "pair_difference": float(np.abs(conditioned - baseline).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space", type=Path, default=Path("hf_space"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    cases = json.loads((args.space / "results.json").read_bytes())["cases"]
    rows = {}
    for case in cases:
        videos = [decode(args.space / case[key], args.ffmpeg) for key in ("b0_video", "b3_video")]
        rows[Path(case["b0_video"]).stem.removesuffix("-b0")] = measure(*videos)
    print(json.dumps({
        "scope": "Selected gallery only. Frame differences include motion, cuts and flicker.",
        "lower_frame_change": sum(v["b3_change"] < v["b0_change"] for v in rows.values()),
        "pairs": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
