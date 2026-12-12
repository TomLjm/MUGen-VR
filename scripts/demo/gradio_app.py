#!/usr/bin/env python3
"""Local GPU demo for side-by-side AnyFlow B0 and full MUGen B3 generation."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from mugen.common.interfaces import ConditionBundle
from mugen.generation.checkpoints import load_conditioner
from mugen.generation.demo_media import FPS, prepare_inputs, save_comparison
from mugen.generation.generators.anyflow_generator import AnyFlowVideoGenerator


def apply_condition_scale(bundle, scale):
    budget = min(1.0, 7.0 / bundle.condition_tokens.shape[1])
    bundle.condition_tokens = bundle.condition_tokens * float(scale) * budget
    bundle.metadata["condition_scale"] = float(scale)
    bundle.metadata["effective_condition_scale"] = float(scale) * budget
    return bundle


@contextmanager
def active_encoder(encoder, device, offload):
    """Stage at most one auxiliary encoder on the GPU alongside AnyFlow."""
    if not offload:
        yield
        return
    try:
        encoder.model.to(device)
        yield
    finally:
        encoder.model.cpu()
        torch.cuda.empty_cache()


class MUGenDemo:
    def __init__(self, args):
        from mugen.data.feature_store import load_feature_store
        from mugen.encoders import ImageBindEncoder

        if not torch.cuda.is_available():
            raise RuntimeError("the full MUGen demo requires a CUDA GPU")
        self.args = args
        self.video_encoder = None
        self.gallery, self.records = None, []
        self.imagebind = ImageBindEncoder(checkpoint_path=args.imagebind_checkpoint)
        # Keep ImageBind and InternVideo2 off GPU between requests on 24 GiB cards.
        self.offload = torch.cuda.get_device_properties(0).total_memory <= 25 * 2**30
        if self.offload:
            self.imagebind.model.cpu()
            torch.cuda.empty_cache()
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
        if args.feature_store:
            tensors, records, _ = load_feature_store(args.feature_store)
            indices = [i for i, row in enumerate(records) if row.get("split") == "train"]
            if not indices:
                raise ValueError("the reference gallery requires at least one train row")
            self.gallery = tensors["video"][indices].to(self.generator.device)
            self.records = [records[i] for i in indices]
        if args.enable_lora:
            self.generator.pipeline.load_lora_weights(
                args.checkpoint,
                weight_name="pytorch_lora_weights.safetensors",
                adapter_name="mugen",
            )

    def _features(self, text, image_path, audio_path):
        features = {
            "text": self.imagebind.encode_text(text).embedding,
            "image": self.imagebind.encode_image(image_path).embedding,
        }
        if audio_path:
            features["audio"] = self.imagebind.encode_audio(audio_path).embedding
        return features

    def _custom_reference(self, path):
        from mugen.encoders import InternVideoEncoder

        if not self.args.internvideo_checkpoint:
            raise ValueError("Set INTERNVIDEO_CKPT or pass --internvideo-checkpoint for custom video.")
        if self.video_encoder is None:
            self.video_encoder = InternVideoEncoder(self.args.internvideo_checkpoint)
        with active_encoder(self.video_encoder, self.generator.device, getattr(self, "offload", False)):
            feature = self.video_encoder.encode_video(path).embedding.to(self.generator.device)
        expected = self.conditioner.reference_to_hidden.in_features
        if feature.shape != (1, expected):
            raise ValueError(f"Expected one {expected}-dimensional reference, got {feature.shape}")
        return feature.unsqueeze(1), None, [{"rank": 1, "source": "uploaded", "file": Path(path).name}]

    def _retrieve(self, embeddings):
        device = self.generator.device
        inputs = {name: (value.to(device), None) for name, value in embeddings.items()}
        with torch.no_grad():
            query = self.conditioner.fusion(inputs)
        gallery = self.gallery
        scores = F.normalize(query.float(), dim=-1) @ F.normalize(gallery.float(), dim=-1).T
        values, indices = scores[0].topk(min(self.args.top_k, len(self.records)))
        references = gallery[indices].unsqueeze(0)
        metadata = [
            {
                "rank": rank + 1,
                "score": float(values[rank]),
                "sample_id": self.records[int(index)]["sample_id"],
                "caption": self.records[int(index)]["caption"],
                "source": "gallery",
            }
            for rank, index in enumerate(indices)
        ]
        return references, values.unsqueeze(0), metadata

    def _render(self, bundle, seed, with_lora):
        if self.args.enable_lora:
            if with_lora:
                self.generator.pipeline.enable_lora()
            else:
                self.generator.pipeline.disable_lora()
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = self.generator.generate(bundle, seed=int(seed))
        torch.cuda.synchronize()
        return result.video_frames, time.perf_counter() - start

    @torch.no_grad()
    def generate(self, text, image_path, audio_path, seed, reference_video=None,
                 audio_from_video=False, directory=None):
        from mugen.encoders import extract_temporal_audio_features

        if not text or not text.strip():
            raise ValueError("Enter a text prompt.")
        if reference_video and not self.args.internvideo_checkpoint:
            raise ValueError("Custom video needs --internvideo-checkpoint or INTERNVIDEO_CKPT.")
        directory = Path(directory) if directory else Path(tempfile.mkdtemp(prefix="mugen-demo-"))
        directory.mkdir(parents=True, exist_ok=True)
        if any((directory / f).exists() for f in
               ("baseline.mp4", "mugen.mp4", "comparison.mp4", "generation.json",
                "first.bmp", "condition.wav")):
            raise FileExistsError("Choose a new output directory to keep the previous run.")
        torch.cuda.reset_peak_memory_stats()
        first, waveform = prepare_inputs(
            directory, image_path, audio_path, reference_video, audio_from_video, self.args.frames
        )
        image = Image.open(first).convert("RGB")
        with active_encoder(self.imagebind, self.generator.device, getattr(self, "offload", False)):
            embeddings = self._features(text, first, waveform)
        if reference_video:
            references, scores, metadata = self._custom_reference(reference_video)
            mode = "custom"
        elif self.gallery is not None:
            references, scores, metadata = self._retrieve(embeddings)
            mode = "retrieved"
        else:
            references, scores, metadata = None, None, []
            mode = "none"
        temporal = None
        if waveform and self.conditioner.num_temporal_audio_tokens:
            temporal = extract_temporal_audio_features(waveform).reshape(1, -1).to(self.generator.device)
        bundle = self.conditioner(
            prompt=text, image_condition=image,
            modality_embeddings={k: v.to(self.generator.device) for k, v in embeddings.items()},
            reference_embeddings=references, reference_scores=scores,
            temporal_audio_embeddings=temporal,
        )
        apply_condition_scale(bundle, self.args.condition_scale)
        b0 = ConditionBundle(prompt=text, image=image)
        baseline, seconds0 = self._render(b0, seed, False)
        full, seconds1 = self._render(bundle, seed, True)
        save_comparison(directory, baseline, full, waveform)
        runtime = {
            "generation_seed": int(seed), "offload_encoders": getattr(self, "offload", False),
            "baseline_seconds": seconds0, "full_seconds": seconds1,
            "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
            "condition_tokens": bundle.condition_tokens.shape[1],
            "condition_scale": float(self.args.condition_scale),
            "effective_scale": bundle.metadata["effective_condition_scale"],
            "frames": len(full), "fps": FPS, "steps": self.args.steps,
            "width": self.args.width, "height": self.args.height,
            "lora": self.args.enable_lora,
        }
        gates = {"modalities": self.conditioner.modalities,
                 "weights": bundle.metadata["gate_weights"].tolist()}
        paths = [str(directory / name) for name in ("baseline.mp4", "mugen.mp4", "comparison.mp4")]
        report = {
            "prompt": text, "baseline": paths[0], "mugen": paths[1], "comparison": paths[2],
            "reference_mode": mode, "references": metadata,
            "image_source": "image" if image_path else "reference_first_frame",
            "audio_source": "video" if audio_from_video else ("file" if waveform else "none"),
            "preview_uses_input_audio": waveform is not None,
            "modalities": bundle.modality_mask, "gates": gates, "runtime": runtime,
        }
        output = directory / "generation.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return paths[2], paths[0], paths[1], str(output), {
            "mode": mode, "references": metadata, "modalities": bundle.modality_mask,
            "gates": gates, "runtime": runtime,
        }


def parse_args():
    parser = argparse.ArgumentParser(description="Launch the local MUGen B0/B3 GPU demo")
    parser.add_argument("--feature-store", help="Optional cached gallery for automatic retrieval.")
    parser.add_argument("--imagebind-checkpoint", default=os.getenv("IMAGEBIND_CKPT"))
    parser.add_argument("--internvideo-checkpoint", default=os.getenv("INTERNVIDEO_CKPT"))
    parser.add_argument("--reference-video", "--video", type=Path,
                        help="Use this video in place of automatic retrieval.")
    parser.add_argument("--audio-from-video", action="store_true",
                        help="Use the reference video's soundtrack instead of an audio file.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--enable-lora",
        action="store_true",
        help="Enable a legacy LoRA ablation when the checkpoint includes LoRA weights.",
    )
    parser.add_argument("--model", default="nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers")
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--condition-scale", type=float, default=0.05)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--prompt")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if any((args.prompt, args.image, args.audio, args.reference_video, args.audio_from_video, args.output_dir)):
        if not (args.prompt and args.prompt.strip() and (args.image or args.reference_video) and args.output_dir):
            parser.error("batch mode requires --prompt, --output-dir and either --image or --video")
        if args.audio_from_video and (not args.reference_video or args.audio):
            parser.error("--audio-from-video needs --video and no --audio")
        if args.reference_video and not args.internvideo_checkpoint:
            parser.error("set INTERNVIDEO_CKPT or --internvideo-checkpoint to use --video")
        for path in (args.image, args.audio, args.reference_video):
            if path is not None and not path.is_file():
                parser.error(f"input does not exist: {path}")
    if args.top_k < 1 or args.steps < 1 or args.frames < 5 or (args.frames - 1) % 4:
        parser.error("positive --top-k and --steps, plus --frames of the form 4n+1, are required")
    return args


def main():
    args = parse_args()
    if args.output_dir:
        result = MUGenDemo(args).generate(
            args.prompt, args.image, args.audio, args.seed, args.reference_video,
            args.audio_from_video, args.output_dir,
        )
        print(f"Comparison: {result[0]}\nRun details: {result[3]}")
        return
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("install Gradio 5.50 in your inference environment") from exc
    backend = MUGenDemo(args)
    default_mode = "Retrieve from the training gallery" if args.feature_store else "No reference"
    with gr.Blocks(title="MUGen-VR | Compare") as demo:
        gr.Markdown("# MUGen-VR\nUse the same first frame, prompt and seed for both renders.")
        text = gr.Textbox(label="Prompt", lines=2, placeholder="A violinist moves the bow in quick strokes.")
        with gr.Row():
            image = gr.Image(label="First frame", type="filepath")
            video = gr.Video(label="Reference video (optional)")
        gr.Markdown(f"**Without a video** · {default_mode}. An uploaded video replaces retrieval. "
                    "Leave the image empty to use its first frame.")
        with gr.Row():
            audio = gr.Audio(label="Audio (optional)", type="filepath")
            with gr.Column():
                audio_from_video = gr.Checkbox(label="Use reference soundtrack instead", value=False)
                seed = gr.Number(label="Seed", value=args.seed, precision=0)
                run = gr.Button("Generate comparison", variant="primary")
        preview = gr.Video(label="B0 on the left · MUGen-VR on the right")
        gr.Markdown("The preview plays the input audio. Both individual renders are silent.")
        with gr.Row():
            baseline = gr.Video(label="B0 · Frozen AnyFlow")
            full = gr.Video(label="MUGen-VR · Conditioned")
        details = gr.File(label="Download generation.json")
        diagnostics = gr.JSON(label="Reference selection, gates and timings")
        run.click(backend.generate, inputs=[text, image, audio, seed, video, audio_from_video],
                  outputs=[preview, baseline, full, details, diagnostics])
    demo.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
