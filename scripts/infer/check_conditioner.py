#!/usr/bin/env python3
"""Exercise the public conditioner on CPU with synthetic features and a tiny gallery."""

import argparse

import torch

from mugen.generation.checkpoints import load_conditioner


@torch.inference_mode()
def check_release(checkpoint):
    model = load_conditioner(checkpoint)
    rng = torch.Generator().manual_seed(42)
    bundle = model(
        prompt="conditioner smoke test",
        image_condition=None,
        modality_embeddings={
            name: torch.randn(1, 1024, generator=rng) for name in ("text", "image", "audio")
        },
        reference_gallery=torch.randn(5, 768, generator=rng),
        reference_top_k=3,
        temporal_audio_embeddings=torch.randn(1, 8 * 66, generator=rng),
    )
    merged = bundle.merged_prompt_embeds(torch.zeros(1, 512, 4096))
    tokens = bundle.condition_tokens
    if tokens.shape != (1, 15, 4096) or not torch.isfinite(tokens).all():
        raise ValueError("expected 15 finite 4096-dimensional condition tokens")
    if merged.shape != (1, 527, 4096) or not torch.equal(merged[:, 512:], tokens):
        raise ValueError("prompt embedding concatenation failed")
    if bundle.metadata["reference_indices"].shape != (1, 3):
        raise ValueError("expected three retrieved references")
    print(f"condition_tokens={tuple(tokens.shape)} merged_prompt={tuple(merged.shape)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    check_release(parser.parse_args().checkpoint)
