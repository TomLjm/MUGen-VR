#!/usr/bin/env python3
"""Generate the fixed B0-B3 project ablation set with real MUGen checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from mugen.common.interfaces import ConditionBundle
from mugen.data.manifest import read_jsonl
from mugen.evaluation.condition_controls import CONTROLS, build_controls, validate_gallery
from mugen.generation.checkpoints import load_conditioner
from mugen.generation.generators.anyflow_generator import AnyFlowVideoGenerator


VARIANTS = ("B0", "B1", "B2", "B3")
TOKEN_GROUPS = ("full", "no-reference", "no-temporal")


def variant_uses_lora(variant, enable_token_lora=False):
    if variant not in VARIANTS + CONTROLS:
        raise ValueError(f"unknown ablation variant: {variant}")
    return variant in ("B2", "B3", *CONTROLS) and enable_token_lora


def select_condition_token_groups(bundles, selection):
    if selection not in TOKEN_GROUPS:
        raise ValueError(f"unknown condition token selection: {selection}")
    if selection == "full":
        return bundles
    tokens = bundles["B3"].condition_tokens
    if tokens.shape[1] != 15:
        raise ValueError(f"B3 token-group diagnostics require 15 tokens, got {tokens.shape[1]}")
    if selection == "no-reference":
        bundles["B3"].condition_tokens = torch.cat([tokens[:, :3], tokens[:, 7:]], dim=1)
    else:
        bundles["B3"].condition_tokens = tokens[:, :7]
    bundles["B3"].metadata["condition_token_groups"] = selection
    return bundles


def rewrite_prompt(caption, references):
    reference_caption = references[0]["caption"] if references else "retrieved visual reference"
    return (
        f"{caption}, reference-guided composition: {reference_caption}, "
        "audio-reactive rhythmic motion, high temporal consistency, realistic motion, "
        "cinematic natural lighting"
    )


def save_video(frames, path, fps=8):
    import imageio.v3 as iio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = frames.permute(0, 2, 3, 1).mul(255).byte().numpy()
    iio.imwrite(path, array, fps=fps, codec="libx264")


def gather_reference_embeddings(gallery, indices):
    """Keep the reference-adapter contract as [batch, top_k, feature_dim]."""
    references = gallery[indices]
    if references.ndim == 2:
        references = references.unsqueeze(0)
    if references.ndim != 3:
        raise ValueError(f"expected 3D reference embeddings, got {tuple(references.shape)}")
    return references


def apply_condition_scale(bundles, scale):
    for variant in ("B2", "B3", *CONTROLS):
        if variant not in bundles:
            continue
        tokens = bundles[variant].condition_tokens
        budget = min(1.0, 7.0 / tokens.shape[1])
        bundles[variant].condition_tokens = tokens * float(scale) * budget
        bundles[variant].metadata["condition_scale"] = float(scale)
        bundles[variant].metadata["effective_condition_scale"] = float(scale) * budget
    return bundles


def shifted_condition_row(rows, index, offset):
    if not rows:
        raise ValueError("cannot shift conditions for an empty manifest")
    return rows[(index + int(offset)) % len(rows)]


class AblationGenerator:
    def __init__(self, args):
        from mugen.data.feature_store import load_feature_store

        self.args = args
        self.tensors, self.records, self.feature_manifest = load_feature_store(args.feature_store)
        self.by_sample_id = {row["sample_id"]: index for index, row in enumerate(self.records)}
        validate_gallery(self.records)
        self.generator = AnyFlowVideoGenerator(
            model_id=args.model,
            num_frames=args.frames,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
        )
        if self.generator.pipeline is None:
            raise RuntimeError(f"AnyFlow could not load: {self.generator.load_error}")
        self.conditioner = load_conditioner(args.checkpoint, self.generator.device)
        if self.conditioner.num_temporal_audio_tokens and "audio_temporal" not in self.tensors:
            raise ValueError("Run augment_temporal_audio_features.py and use its output store.")
        if args.enable_token_lora:
            self.generator.pipeline.load_lora_weights(
                args.checkpoint,
                weight_name="pytorch_lora_weights.safetensors",
                adapter_name="mugen",
            )
        self.gallery_indices = [
            i for i, record in enumerate(self.records) if record["split"] == "train"
        ]
        if not self.gallery_indices:
            raise ValueError("the reference gallery requires at least one train row")
        self.gallery = self.tensors["video"][self.gallery_indices].to(self.generator.device)

    def conditions(self, row, condition_row=None, donor_row=None):
        condition_row = condition_row or row
        index = self.by_sample_id.get(row["sample_id"])
        if index is None:
            raise KeyError(f"evaluation sample is absent from feature store: {row['sample_id']}")
        if index in self.gallery_indices:
            raise ValueError("evaluation video overlaps the train gallery")
        if self.records[index].get("video_id") not in (None, row.get("video_id")):
            raise ValueError("manifest and feature store disagree on video ID")
        condition_index = self.by_sample_id.get(condition_row["sample_id"])
        if condition_index is None:
            raise KeyError(
                f"condition source is absent from feature store: {condition_row['sample_id']}"
            )
        device = self.generator.device
        embeddings = {
            name: self.tensors[name][index].unsqueeze(0).to(device)
            for name in ["text", "image", "audio"]
        }
        source_embeddings = {
            name: self.tensors[name][condition_index].unsqueeze(0).to(device)
            for name in ["text", "image", "audio"]
        }
        image = Image.open(row["image_path"]).convert("RGB")
        with torch.no_grad():
            full_embeddings = {**embeddings, "audio": source_embeddings["audio"]}
            full = self.conditioner(
                prompt=row["caption"],
                image_condition=image,
                modality_embeddings=full_embeddings,
                temporal_audio_embeddings=(
                    self.tensors["audio_temporal"][condition_index].unsqueeze(0).to(device)
                    if self.conditioner.num_temporal_audio_tokens
                    else None
                ),
                reference_gallery=self.gallery,
                retrieval_modality_embeddings=source_embeddings,
                reference_top_k=self.args.top_k,
                reference_exclude_indices=torch.tensor([-1], device=device),
                metadata={
                    "sample_id": row["sample_id"],
                    "condition_source_sample_id": condition_row["sample_id"],
                },
            )
            no_audio_reference = self.conditioner(
                prompt=row["caption"],
                image_condition=image,
                modality_embeddings={"text": embeddings["text"], "image": embeddings["image"]},
                reference_embeddings=None,
                reference_scores=None,
                metadata={"sample_id": row["sample_id"]},
            )
        reference_metadata = self.reference_rows(full)
        no_audio_reference.condition_tokens = no_audio_reference.condition_tokens[:, :3]
        baseline = ConditionBundle(prompt=row["caption"], image=image)
        rewritten = ConditionBundle(prompt=rewrite_prompt(row["caption"], reference_metadata), image=image)
        bundles = {"B0": baseline, "B1": rewritten, "B2": no_audio_reference, "B3": full}
        controls = [v for v in getattr(self.args, "variants", []) if v in CONTROLS]
        if controls:
            donor = donor_id = None
            if "SWAP_AUDIO" in controls:
                donor_id = donor_row["sample_id"]
                donor_index = self.by_sample_id[donor_id]
                donor = tuple(
                    self.tensors[k][donor_index].unsqueeze(0).to(device)
                    for k in ("audio", "audio_temporal")
                )
            bundles.update(build_controls(
                self.conditioner, full, embeddings,
                self.tensors["audio_temporal"][index].unsqueeze(0).to(device),
                self.gallery, controls, donor, donor_id,
            ))
        full.metadata["conditioning_audio_path"] = condition_row.get("input_audio_path")
        for name in controls:
            if name != "ZERO15":
                source = donor_row if name == "SWAP_AUDIO" else row
                bundles[name].metadata["conditioning_audio_path"] = source.get("input_audio_path")
        return bundles, reference_metadata

    def reference_rows(self, bundle):
        indices = bundle.metadata.get("reference_indices")
        if indices is None:
            return []
        rows = [self.records[self.gallery_indices[int(i)]] for i in indices[0]]
        return [{"sample_id": r["sample_id"], "caption": r["caption"]} for r in rows]

    def run_variant(self, row, variant, bundle, references, output_dir):
        lora_enabled = variant_uses_lora(variant, self.args.enable_token_lora)
        if lora_enabled:
            self.generator.pipeline.enable_lora()
        elif self.args.enable_token_lora:
            self.generator.pipeline.disable_lora()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = self.generator.generate(bundle, seed=int(row["generation_seed"]))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        # Measure the generated frames directly. Lossy MP4s can magnify tiny changes.
        frames = result.video_frames[1:].float().cpu()
        if getattr(self, "_pair", None) != row["pair_id"]:
            self._pair, self._anchors = row["pair_id"], {}
        distances = {
            f"mae_vs_{key}_255": (frames - anchor).abs().mean().item() * 255
            for key, anchor in self._anchors.items()
        }
        if variant in {"B0", "B3", "ZERO15"}:
            self._anchors[variant] = frames
        video_path = output_dir / variant / f"{row['video_id']}.mp4"
        save_video(result.video_frames, video_path)
        gates = bundle.metadata.get("gate_weights")
        return {
            "pair_id": row["pair_id"],
            "sample_id": row["sample_id"],
            "variant": variant,
            "lora_enabled": lora_enabled,
            "generation_seed": int(row["generation_seed"]),
            "condition_scale": float(bundle.metadata.get("condition_scale", 1.0)),
            "condition_token_groups": bundle.metadata.get("condition_token_groups", "full"),
            "effective_condition_scale": float(
                bundle.metadata.get("effective_condition_scale", 1.0)
            ),
            "condition_source_sample_id": bundle.metadata.get(
                "condition_source_sample_id", row["sample_id"]
            ),
            "caption": row["caption"],
            "input_audio_path": row["input_audio_path"],
            "conditioning_audio_path": bundle.metadata.get("conditioning_audio_path"),
            "generated_video_path": str(video_path),
            "references": self.reference_rows(bundle) if variant in CONTROLS else (
                references if variant in {"B1", "B3"} else []
            ),
            "temporal_shift_windows": 4 if variant == "SHIFT_TIME" else 0,
            "reference_weights_source": "matched_rank" if variant == "RANDOM_REF" else None,
            "gates": gates.tolist() if isinstance(gates, torch.Tensor) else None,
            "metrics": {
                **distances,
                "latency_seconds": seconds,
                "generated_fps": float(result.video_frames.shape[0] / seconds),
                "peak_vram_gib": float(torch.cuda.max_memory_allocated() / 2**30),
            },
        }


def parse_args():
    parser = argparse.ArgumentParser(description="Generate fixed MUGen B0-B3 ablations")
    parser.add_argument("--eval-manifest", required=True)
    parser.add_argument("--feature-store", required=True)
    parser.add_argument("--checkpoint", "--lora-checkpoint", required=True)
    parser.add_argument("--limit", type=int, help="Generate only the first N manifest rows.")
    parser.add_argument("--output-dir", default="outputs/project-ablation")
    parser.add_argument("--model", default="nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers")
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--condition-scale", type=float, default=0.05)
    parser.add_argument(
        "--enable-token-lora",
        action="store_true",
        help="Enable the legacy B2/B3 LoRA ablation; frozen AnyFlow is the default.",
    )
    parser.add_argument(
        "--condition-token-groups",
        choices=TOKEN_GROUPS,
        default="full",
        help="Select B3 token groups for attribution tests.",
    )
    parser.add_argument(
        "--shuffle-audio-reference-offset",
        type=int,
        default=0,
        help="Rotate audio and retrieved-reference sources for B3 counterfactual diagnosis.",
    )
    parser.add_argument("--variants", nargs="+", choices=VARIANTS + CONTROLS, default=list(VARIANTS))
    parser.add_argument("--seed", type=int, help="Override all manifest seeds in this run.")
    parser.add_argument("--num-partitions", type=int, default=1)
    parser.add_argument("--partition-index", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_partitions < 1 or not 0 <= args.partition_index < args.num_partitions:
        raise ValueError("partition-index must be in [0, num-partitions)")
    if len(set(args.variants)) != len(args.variants):
        raise ValueError("variants must be unique")
    if "RANK_REF" in args.variants and args.top_k != 3:
        raise ValueError("RANK_REF requires --top-k 3")
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    manifest = read_jsonl(args.eval_manifest)
    if args.seed is not None:
        manifest = [dict(row, generation_seed=args.seed) for row in manifest]
    if set(args.variants).intersection(CONTROLS):
        if args.shuffle_audio_reference_offset or args.condition_token_groups != "full":
            raise ValueError("controls require matched B3 with full token groups")
        if "SWAP_AUDIO" in args.variants and len(manifest) < 2:
            raise ValueError("SWAP_AUDIO requires at least two manifest rows")
    for key in ("pair_id", "video_id", "sample_id"):
        if len({row[key] for row in manifest}) != len(manifest):
            raise ValueError(f"duplicate {key} in evaluation manifest")
    rows = manifest[: args.limit]
    if not rows:
        raise ValueError("the evaluation manifest is empty")
    row_numbers = range(args.partition_index, len(rows), args.num_partitions)
    if args.shuffle_audio_reference_offset and args.shuffle_audio_reference_offset % len(manifest) == 0:
        raise ValueError("shuffle offset must change the condition source")
    if args.shuffle_audio_reference_offset and args.variants != ["B3"]:
        raise ValueError("shuffled-condition diagnosis must be generated with --variants B3")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Limit and worker index can change when resuming. Donors use the full manifest.
    settings = {k: v for k, v in vars(args).items() if k not in {"limit", "partition_index", "variants"}}
    settings["manifest_hash"] = hashlib.sha256(Path(args.eval_manifest).read_bytes()).hexdigest()
    run_config = output_dir / "run.json"
    if run_config.exists():
        if json.loads(run_config.read_bytes()) != settings:
            raise ValueError("generation settings changed, use a fresh output directory")
    elif any(output_dir.glob("results-part-*.jsonl")):
        raise ValueError("unversioned results found, use a fresh output directory")
    else:
        temporary = output_dir / f"run-{args.partition_index}.tmp"
        temporary.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        temporary.replace(run_config)
    result_path = output_dir / f"results-part-{args.partition_index}.jsonl"
    complete = set()
    if result_path.exists():
        with result_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    if not Path(record["generated_video_path"]).is_file():
                        raise ValueError("result log points to missing media, use a fresh directory")
                    complete.add((record["pair_id"], record["variant"]))
    backend = AblationGenerator(args)
    with result_path.open("a", encoding="utf-8") as handle:
        for row_index in row_numbers:
            row = manifest[row_index]
            condition_row = shifted_condition_row(
                manifest, row_index, args.shuffle_audio_reference_offset
            )
            donor = shifted_condition_row(manifest, row_index, 1)
            bundles, references = backend.conditions(row, condition_row=condition_row, donor_row=donor)
            bundles = apply_condition_scale(bundles, args.condition_scale)
            bundles = select_condition_token_groups(bundles, args.condition_token_groups)
            for variant in args.variants:
                if (row["pair_id"], variant) in complete:
                    continue
                result = backend.run_variant(row, variant, bundles[variant], references, output_dir)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                print({"pair_id": row["pair_id"], "variant": variant, **result["metrics"]})


if __name__ == "__main__":
    main()
