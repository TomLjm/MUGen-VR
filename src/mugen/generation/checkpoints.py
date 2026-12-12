"""Load project-owned conditioner weights from training or HF release formats."""

from __future__ import annotations

import json
from pathlib import Path

import torch


INDEX_FILE = "conditioner.safetensors.index.json"


def load_conditioner_state(path, device="cpu"):
    path = Path(path)
    checkpoint = path / "conditioner.pt" if path.is_dir() else path
    if checkpoint.is_file() and checkpoint.suffix in {".pt", ".pth", ".bin"}:
        return torch.load(checkpoint, map_location=device, weights_only=True)

    from safetensors.torch import load_file

    if checkpoint.is_file() and checkpoint.suffix == ".safetensors":
        return load_file(str(checkpoint), device=str(device))
    root = path if path.is_dir() else path.parent
    index_path = root / INDEX_FILE
    if not path.exists() or not index_path.is_file():
        raise FileNotFoundError(f"conditioner weights not found under: {path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    state = {}
    for filename in sorted(set(index["weight_map"].values())):
        shard = root / filename
        if Path(filename).name != filename or filename in {".", ".."}:
            raise ValueError(f"invalid conditioner shard path: {filename}")
        tensors = load_file(str(shard), device=str(device))
        if any(index["weight_map"].get(name) != filename for name in tensors):
            raise ValueError(f"conditioner shard does not match index: {filename}")
        state.update(tensors)
    missing = set(index["weight_map"]) - set(state)
    if missing:
        raise ValueError(f"conditioner shards are missing tensors: {sorted(missing)}")
    return state


def load_conditioner(path, device="cpu"):
    """Reconstruct either the seven-token or the temporal conditioner from its weights."""
    from .conditioner import MultimodalConditioner

    state = load_conditioner_state(path)
    dims = {
        name: state[f"fusion.projectors.{name}.net.0.weight"].shape[1]
        for name in ("text", "image", "audio", "reference")
    }
    temporal_dim = None
    temporal_count = 0
    if "temporal_position_embeddings" in state:
        temporal_count = state["temporal_position_embeddings"].shape[0]
        temporal_dim = temporal_count * state["temporal_audio_projector.0.weight"].numel()
    conditioner = MultimodalConditioner(
        dims=dims,
        hidden_dim=state["type_embeddings"].shape[1],
        generator_dim=state["token_projector.1.weight"].shape[0],
        num_reference_tokens=state["reference_adapter.token_queries"].shape[0],
        temporal_audio_dim=temporal_dim,
        num_temporal_audio_tokens=temporal_count,
    )
    conditioner.load_state_dict(state, strict=True)
    return conditioner.to(device).eval()
