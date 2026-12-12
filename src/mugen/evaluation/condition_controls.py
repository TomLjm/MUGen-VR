"""Single-query, equal-length counterfactuals for the released conditioner."""

import hashlib

import torch

from mugen.common.interfaces import ConditionBundle


CONTROLS = ("NO_REF", "RANDOM_REF", "MEAN_REF", "SWAP_AUDIO", "SHIFT_TIME", "ZERO15", "RANK_REF")


def validate_gallery(records):
    """Block exact duplicate video IDs or media hashes before retrieval."""
    for key in ("sample_id", "video_id", "media_sha256"):
        seen = {}
        for row in records:
            value = row.get(key)
            if not value:
                continue
            if value in seen:
                raise ValueError(f"duplicate {key} in {seen[value]} and {row['sample_id']}")
            seen[value] = row["sample_id"]


def disjoint_indices(indices, gallery_size, sample_id):
    """Keep control choices fixed across generator seeds, devices and partitions."""
    blocked = set(indices.flatten().tolist())
    pool = [i for i in range(gallery_size) if i not in blocked]
    count = indices.numel()
    if len(pool) < count:
        raise ValueError("RANDOM_REF needs at least 2 * top_k distinct gallery rows")
    seed = int.from_bytes(hashlib.sha256(sample_id.encode()).digest()[:8], "big")
    order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))[:count]
    return torch.tensor([[pool[i] for i in order.tolist()]])


@torch.no_grad()
def build_controls(model, matched, embeddings, temporal, gallery, names,
                   donor=None, donor_id=None):
    """Pin matched retrieval and scores, intervening before either fusion route."""
    if model.training or matched.condition_tokens.shape[:2] != (1, 15):
        raise ValueError("controls require a single 15-token sample in eval mode")
    sample_id = matched.metadata["sample_id"]
    selected = matched.metadata["reference_indices"]
    scores = matched.metadata["reference_scores"]
    output = {}
    for name in names:
        if name not in CONTROLS:
            raise ValueError(f"unknown control {name}")
        inputs = dict(embeddings)
        windows = temporal
        indices = selected
        audio_id = sample_id
        if name == "ZERO15":
            output[name] = ConditionBundle(
                prompt=matched.prompt, image=matched.image,
                condition_tokens=torch.zeros_like(matched.condition_tokens),
                metadata={"sample_id": sample_id, "condition_token_count": 15},
            )
            continue
        if name == "NO_REF":
            indices = None
        elif name == "RANDOM_REF":
            indices = disjoint_indices(selected, len(gallery), sample_id)
        elif name == "SWAP_AUDIO":
            if donor is None or not donor_id or donor_id == sample_id:
                raise ValueError("SWAP_AUDIO requires a distinct audio donor")
            inputs["audio"], windows = donor
            audio_id = donor_id
        elif name == "SHIFT_TIME":
            # Rotate whole windows, preserving global audio, retrieval and window contents.
            windows = temporal.reshape(1, 8, -1).roll(4, dims=1).reshape_as(temporal)

        bundle = model(
            prompt=matched.prompt, image_condition=matched.image, modality_embeddings=inputs,
            temporal_audio_embeddings=windows,
            reference_embeddings=None if indices is None else gallery[indices.to(gallery.device)],
            reference_scores=None if indices is None else scores.to(gallery.device),
            metadata={"sample_id": sample_id, "condition_source_sample_id": audio_id},
            pool_reference_tokens=name == "MEAN_REF",
            ranked_reference_tokens=name == "RANK_REF",
        )
        bundle.metadata["reference_indices"] = indices
        output[name] = bundle
    return output
