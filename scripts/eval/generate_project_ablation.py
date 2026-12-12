#!/usr/bin/env python3
"""Generate the fixed B0-B3 project ablation set with real MUGen checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from mugen.common.interfaces import ConditionBundle
from mugen.data.manifest import read_jsonl
from mugen.generation.checkpoints import load_conditioner
from mugen.generation.generators.anyflow_generator import AnyFlowVideoGenerator


VARIANTS = ("B0", "B1", "B2", "B3")
TOKEN_GROUPS = ("full", "no-reference", "no-temporal")


def variant_uses_lora(variant, enable_token_lora=False):
    if variant not in VARIANTS:
        raise ValueError(f"unknown ablation variant: {variant}")
    return variant in {"B2", "B3"} and enable_token_lora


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
    for variant in ("B2", "B3"):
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

    def conditions(self, row, condition_row=None):
        condition_row = condition_row or row
        index = self.by_sample_id.get(row["sample_id"])
        if index is None:
            raise KeyError(f"evaluation sample is absent from feature store: {row['sample_id']}")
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
        retrieved = full.metadata.get("reference_indices")
        reference_metadata = []
        if isinstance(retrieved, torch.Tensor):
            reference_metadata = [
                {
                    "sample_id": self.records[self.gallery_indices[int(reference_index)]]["sample_id"],
                    "caption": self.records[self.gallery_indices[int(reference_index)]]["caption"],
                }
                for reference_index in retrieved[0]
            ]
        no_audio_reference.condition_tokens = no_audio_reference.condition_tokens[:, :3]
        baseline = ConditionBundle(prompt=row["caption"], image=image)
        rewritten = ConditionBundle(prompt=rewrite_prompt(row["caption"], reference_metadata), image=image)
        return {
            "B0": baseline,
            "B1": rewritten,
            "B2": no_audio_reference,
            "B3": full,
        }, reference_metadata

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
            "generated_video_path": str(video_path),
            "references": references if variant == "B3" else [],
            "gates": gates.tolist() if isinstance(gates, torch.Tensor) else None,
            "metrics": {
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
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--num-partitions", type=int, default=1)
    parser.add_argument("--partition-index", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_partitions < 1 or not 0 <= args.partition_index < args.num_partitions:
        raise ValueError("partition-index must be in [0, num-partitions)")
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    rows = read_jsonl(args.eval_manifest)[: args.limit]
    if not rows:
        raise ValueError("the evaluation manifest is empty")
    rows = rows[args.partition_index :: args.num_partitions]
    if args.shuffle_audio_reference_offset and args.variants != ["B3"]:
        raise ValueError("shuffled-condition diagnosis must be generated with --variants B3")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"results-part-{args.partition_index}.jsonl"
    complete = set()
    if result_path.exists():
        with result_path.open("r", encoding="utf-8") as handle:
            complete = {
                (row["pair_id"], row["variant"])
                for line in handle
                if line.strip()
                for row in [json.loads(line)]
            }
    backend = AblationGenerator(args)
    with result_path.open("a", encoding="utf-8") as handle:
        for row_index, row in enumerate(rows):
            condition_row = shifted_condition_row(
                rows, row_index, args.shuffle_audio_reference_offset
            )
            bundles, references = backend.conditions(row, condition_row=condition_row)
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
