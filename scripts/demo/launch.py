#!/usr/bin/env python3
"""Use the models, dependencies and feature store from an existing MUGen-VR checkout."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


CODE = Path(__file__).resolve().parents[2]
ANYFLOW = "nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers"


def resolve_resources(root):
    """Prefer packaged weights over legacy optimizer checkpoints. Never modify the asset tree."""
    hub = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get(
        "HF_HOME", Path.home() / ".cache/huggingface")) / "hub")).expanduser()

    def snapshots(repo):
        return sorted((hub / ("models--" + repo.replace("/", "--")) / "snapshots").glob("*"))

    def choose(key, candidates, check):
        if os.getenv(key):
            path = Path(os.environ[key]).expanduser()
            if not path.is_absolute():
                path = root / path
            if not check(path):
                raise ValueError(f"Check {key}={path}")
            return path
        return next((path for path in candidates if check(path)), None)

    control = choose("MUGEN_CKPT", [
        root / "release/hf_model", root / "checkpoints/conditioner", root / "hf_model",
        *snapshots("TomLjm/MUGen-VR-AnyFlow-Conditioner"),
        root / "outputs/lora-project-v4-quality-preserving/checkpoint-10",
    ], lambda p: (p / "conditioner.safetensors.index.json").is_file()
       or (p / "conditioner.pt").is_file())
    model = choose("ANYFLOW_MODEL", [
        root / "models/anyflow-local", *snapshots(ANYFLOW),
    ], lambda p: (p / "model_index.json").is_file())
    store = choose("MUGEN_STORE", [
        root / "cache/features/msrvtt-real-temporal-v2",
    ], lambda p: (p / "manifest.json").is_file())
    imagebind = choose("IMAGEBIND_CKPT", [
        root / "third_party/ImageBind/.checkpoints/imagebind_huge.pth",
        root / "checkpoints/imagebind_huge.pth",
    ], Path.is_file)
    ivname = "InternVideo2-stage2_1b-224p-f4.pt"
    video = choose("INTERNVIDEO_CKPT", [
        root / "checkpoints" / ivname, root / "models" / ivname,
        *(p / ivname for p in snapshots("OpenGVLab/InternVideo2-Stage2_1B-224p-f4")),
    ], Path.is_file)
    return {"conditioner": control, "model": model, "store": store,
            "imagebind": imagebind, "internvideo": video}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--assets", type=Path, default=Path.cwd(),
                        help="Old checkout containing data, models and third_party.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Only list available resources.")
    modes.add_argument("--probe", action="store_true", help="Run the CPU probe on real cached rows.")
    modes.add_argument("--pilot", action="store_true", help="Render nine controlled variants of one validation row.")
    modes.add_argument("--example", action="store_true", help="Run the demo with one validation item.")
    args, extra = parser.parse_known_args()
    if (args.pilot or args.example or args.check or args.probe) and extra:
        parser.error("extra options are only accepted in custom demo mode")
    root = args.assets.expanduser().resolve(strict=True)
    found = resolve_resources(root)
    print(json.dumps(found, default=str, indent=2), flush=True)
    if args.check:
        return
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(CODE / "src"), env.get("PYTHONPATH", "")])

    def run(script, *params):
        command = [sys.executable, str(CODE / "scripts" / script), *map(str, params)]
        subprocess.run(command, check=True, cwd=root, env=env)

    def need(name, key):
        if not found[name]:
            parser.error(f"Missing {name}. Set {key} to its local path.")
        return found[name]

    checkpoint = need("conditioner", "MUGEN_CKPT")
    if args.probe or args.pilot or args.example:
        store = need("store", "MUGEN_STORE")
    if args.probe:
        run("infer/probe_conditioner.py", "--checkpoint", checkpoint,
            "--feature-store", store, "--count", 64)
        return
    model = need("model", "ANYFLOW_MODEL")
    base = ["--checkpoint", checkpoint, "--model", model]
    if found["store"]:
        base += ["--feature-store", found["store"]]
    if args.pilot or args.example:
        output = CODE / "outputs"
        output.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=output, prefix="pilot-" if args.pilot else "example-"))
        print(f"Output: {folder}", flush=True)
        manifest = folder / "validation.jsonl"
        run("eval/build_project_eval_manifest.py", "--feature-store", store, "--split", "val",
            "--samples", 8, "--output", manifest, "--case-output", folder / "cases.jsonl")
        if args.pilot:
            run("eval/generate_project_ablation.py", *base, "--eval-manifest", manifest,
                "--variants", "B0", "B3", "ZERO15", "NO_REF", "RANDOM_REF", "MEAN_REF",
                "SWAP_AUDIO", "SHIFT_TIME", "RANK_REF", "--limit", 1, "--seed", 42, "--output-dir", folder)
            return
        row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
        extra = ["--prompt", row["caption"], "--image", row["image_path"],
                 "--audio", row["input_audio_path"], "--output-dir", folder]
    base += ["--imagebind-checkpoint", need("imagebind", "IMAGEBIND_CKPT")]
    if found["internvideo"]:
        base += ["--internvideo-checkpoint", found["internvideo"]]
    run("demo/gradio_app.py", *base, *extra)


if __name__ == "__main__":
    main()
