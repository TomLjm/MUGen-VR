#!/usr/bin/env python3
"""Probe routing with real conditioner weights and synthetic or cached CPU inputs."""

import argparse
import json

import torch
import torch.nn.functional as F

from mugen.evaluation.condition_controls import CONTROLS, build_controls, validate_gallery
from mugen.generation.checkpoints import load_conditioner


def inputs(store, count):
    if store:
        from mugen.data.feature_store import load_feature_store

        tensors, records, _ = load_feature_store(store)
        validate_gallery(records)
        train = [i for i, row in enumerate(records) if row["split"] == "train"]
        queries = [i for i, row in enumerate(records) if row["split"] == "val"]
        if len(queries) < 2 or len(train) < 6:
            raise ValueError("need two validation rows and six gallery rows")
        ids = [row["sample_id"] for row in records]
        return tensors, ids, queries, tensors["video"][train]

    rng = torch.Generator().manual_seed(42)
    n = max(count, 2)
    tensors = {
        k: F.normalize(torch.randn(n, 1024, generator=rng), dim=-1)
        for k in ("text", "image", "audio")
    }
    tensors["audio_temporal"] = torch.randn(n, 8 * 66, generator=rng)
    gallery = F.normalize(torch.randn(128, 768, generator=rng), dim=-1)
    return tensors, [f"synthetic:{i}" for i in range(n)], list(range(n)), gallery


def pairwise_cosine(tokens):
    x = F.normalize(tokens.double(), dim=-1)
    i, j = torch.triu_indices(x.shape[1], x.shape[1], offset=1)
    return float((x[:, i] * x[:, j]).sum(-1).mean())


@torch.no_grad()
def probe(model, store=None, count=16):
    if count < 1:
        raise ValueError("count must be positive")
    tensors, ids, queries, gallery = inputs(store, count)
    rows = []
    for pos, i in enumerate(queries[:count]):
        j = queries[(pos + 1) % len(queries)]
        emb = {k: tensors[k][i:i+1] for k in ("text", "image", "audio")}
        temporal = tensors["audio_temporal"][i:i+1]
        matched = model(
            prompt="CPU diagnostic", image_condition=None, modality_embeddings=emb,
            temporal_audio_embeddings=temporal, reference_gallery=gallery,
            reference_top_k=3, metadata={"sample_id": ids[i]},
        )
        controls = build_controls(
            model, matched, emb, temporal, gallery, CONTROLS,
            (tensors["audio"][j:j+1], tensors["audio_temporal"][j:j+1]), ids[j],
        )
        refs = gallery[matched.metadata["reference_indices"]]
        adapted = model.reference_adapter(refs, matched.metadata["reference_scores"])
        base = matched.condition_tokens
        row = {
            "reference_input_cosine": pairwise_cosine(refs),
            "adapter_output_cosine": pairwise_cosine(adapted),
            "projected_ref_cosine": pairwise_cosine(base[:, 3:7]),
            "ranked_ref_cosine": pairwise_cosine(controls["RANK_REF"].condition_tokens[:, 3:7]),
        }
        for name, bundle in controls.items():
            delta = (bundle.condition_tokens - base) * (0.05 * 7 / 15)
            if not torch.isfinite(delta).all():
                raise ValueError(f"non-finite delta for {name}")
            for group, sl in (("fusion", slice(0, 3)), ("ref", slice(3, 7)), ("time", slice(7, 15))):
                row[f"{name}_{group}_rms"] = float(delta[:, sl].square().mean().sqrt())
        rows.append(row)
    return {
        "input": "cached validation features" if store else "synthetic normalized embeddings",
        "queries": len(rows), "gallery_rows": len(gallery),
        "mean": {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--feature-store", help="Use cached validation rows and the train gallery.")
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(probe(load_conditioner(args.checkpoint), args.feature_store, args.count),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
