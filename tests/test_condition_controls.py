import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from mugen.evaluation.condition_controls import CONTROLS, disjoint_indices
from mugen.evaluation.seed_audit import audit_runs, sign_test
from mugen.generation.conditioner import MultimodalConditioner


ROOT = Path(__file__).resolve().parents[1]


def script(path):
    spec = importlib.util.spec_from_file_location("tested_script", ROOT / "scripts" / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture():
    rng = torch.Generator().manual_seed(31)
    dims = {"text": 8, "image": 8, "audio": 8, "reference": 8}
    model = MultimodalConditioner(dims, 8, 16, temporal_audio_dim=48).eval()
    tensors = {k: torch.randn(10, 8, generator=rng) for k in ("text", "image", "audio", "video")}
    tensors["audio_temporal"] = torch.randn(10, 48, generator=rng)
    records = [{"sample_id": str(i), "caption": f"clip {i}"} for i in range(10)]
    return model, tensors, records


def test_equal_length_interventions_and_metadata(tmp_path):
    gen = script("eval/generate_project_ablation.py")
    model, t, records = fixture()
    backend = gen.AblationGenerator.__new__(gen.AblationGenerator)
    backend.generator = SimpleNamespace(device="cpu")
    backend.args = SimpleNamespace(variants=CONTROLS, top_k=3)
    backend.conditioner = model
    backend.tensors, backend.records = t, records
    backend.by_sample_id = {str(i): i for i in range(10)}
    backend.gallery_indices = list(range(8))
    backend.gallery = t["video"][:8]
    image_path = tmp_path / "frame.png"
    Image.new("RGB", (4, 4)).save(image_path)
    target = dict(records[8], image_path=image_path)
    bundles, refs = backend.conditions(target, donor_row=records[9])
    gen.apply_condition_scale(bundles, 0.05)
    assert bundles["B0"].condition_tokens is None
    assert bundles["B2"].condition_tokens.shape[1] == 3
    for name in CONTROLS:
        b = bundles[name]
        assert b.prompt == target["caption"] and b.image is bundles["B3"].image
        assert b.condition_tokens.shape == (1, 15, 16)
        assert b.metadata["effective_condition_scale"] == pytest.approx(0.05 * 7 / 15)
    assert not bundles["ZERO15"].condition_tokens.count_nonzero()
    assert not bundles["NO_REF"].modality_mask["reference"]
    assert backend.reference_rows(bundles["NO_REF"]) == []
    random_refs = backend.reference_rows(bundles["RANDOM_REF"])
    assert len(random_refs) == 3 and all(r not in refs for r in random_refs)
    assert torch.equal(bundles["RANDOM_REF"].metadata["reference_scores"],
                       bundles["B3"].metadata["reference_scores"])
    assert bundles["SWAP_AUDIO"].metadata["condition_source_sample_id"] == "9"
    for name in ("SHIFT_TIME", "SWAP_AUDIO", "MEAN_REF", "RANK_REF"):
        assert backend.reference_rows(bundles[name]) == refs
    base = bundles["B3"].condition_tokens
    for name, slices in {
        "MEAN_REF": (False, True, False), "RANK_REF": (False, True, False),
        "SHIFT_TIME": (False, False, True), "SWAP_AUDIO": (True, False, True),
        "RANDOM_REF": (True, True, False), "NO_REF": (True, True, False),
    }.items():
        delta = bundles[name].condition_tokens - base
        assert tuple(bool(x.count_nonzero()) for x in delta.split((3, 4, 8), 1)) == slices
    with pytest.raises(ValueError, match="distinct audio donor"):
        backend.conditions(target, donor_row=target)


def test_reference_exclusion_and_candidate_limits():
    model, t, _ = fixture()
    inputs = {k: t[k][:1] for k in ("text", "image", "audio")}
    bundle = model("prompt", None, inputs, reference_gallery=t["video"][:3],
                   reference_exclude_indices=torch.tensor([[0, 1]]))
    assert bundle.metadata["reference_indices"].tolist() == [[2]]
    with pytest.raises(ValueError, match="no eligible"):
        model("prompt", None, inputs, reference_gallery=t["video"][:1],
              reference_exclude_indices=torch.tensor([0]))
    assert torch.equal(disjoint_indices(torch.tensor([[0, 1]]), 8, "x"),
                       disjoint_indices(torch.tensor([[0, 1]]), 8, "x"))
    with pytest.raises(ValueError, match="distinct gallery"):
        disjoint_indices(torch.tensor([[0, 1]]), 3, "x")


def test_training_excludes_both_target_and_negative_and_preserves_gradients():
    training = script("train/train_lora.py")
    model, t, records = fixture()
    observed = []
    model.register_forward_hook(lambda _, args, result: observed.append(result.metadata))
    tokens = training.build_condition_tokens(
        model, t, records, [0, 0], 3, [0, 1, 2, 3, 4], "cpu", condition_indices=[0, 1],
    )
    indices = observed[0]["reference_indices"].tolist()
    assert 0 not in indices[0] and set(indices[1]) == {2, 3, 4}
    frozen = torch.nn.Linear(16, 2).requires_grad_(False)
    frozen(tokens).square().mean().backward()
    assert model.token_projector[1].weight.grad.abs().sum() > 0
    assert model.reference_adapter.values.weight.grad.abs().sum() > 0
    assert frozen.weight.grad is None
    # Selection is discrete, but the top-k scores still transmit gradients.
    assert model.fusion.output_proj.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in model.fusion.cross_attention.parameters())
    # With references fixed, the generation path reads the three gated outputs directly.
    model.zero_grad(set_to_none=True)
    fixed = model("prompt", None, {k: t[k][:1] for k in ("text", "image", "audio")},
                  reference_embeddings=t["video"][1:4].unsqueeze(0))
    frozen(fixed.condition_tokens).square().mean().backward()
    assert model.fusion.output_proj.weight.grad is None
    assert all(p.grad is None for p in model.fusion.cross_attention.parameters())


def test_seed_pooling_and_integrity():
    with (ROOT / "hf_space/pairs.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    second = [dict(r, generation_seed=77) for r in reversed(rows)]
    pooled = audit_runs([rows, second])
    assert pooled["videos"] == 40 and pooled["seeds"] == [42, 77]
    score = pooled["metrics"]["subject_consistency"]
    assert score["wins"] == 22 and score["largest_gain_id"] == "video8076"
    assert score["sign_p_two_sided"] == pytest.approx(0.635828, abs=1e-5)
    assert score["leave_one_out_min"] == pytest.approx(0.0003504, abs=1e-7)
    assert sign_test(0, 0) == 1
    assert sign_test(4, 0) == 0.125
    with pytest.raises(ValueError, match="duplicate generation"):
        audit_runs([rows, rows])
    with pytest.raises(ValueError, match="same video IDs"):
        audit_runs([rows, second[1:]])


def test_flow_loss_with_frozen_stub_backbone(monkeypatch):
    training = script("train/train_lora.py")
    model, tensors, records = fixture()
    clean = torch.randn(1, 7, 2, 3, 3)
    monkeypatch.setattr(training, "encode_latents", lambda *args: clean)

    class FrozenStub(torch.nn.Module):
        def forward(self, hidden_states, encoder_hidden_states, **kwargs):
            assert hidden_states.shape[0] == 2
            assert torch.equal(hidden_states[0], hidden_states[1])
            assert encoder_hidden_states.shape == (2, 527, 16)
            residual = encoder_hidden_states[:, 512:].mean(dim=(1, 2))
            return SimpleNamespace(sample=hidden_states[:, 1:] + residual[:, None, None, None, None])

    pipeline = SimpleNamespace(
        transformer=FrozenStub(),
        encode_prompt=lambda prompt, **kw: (torch.zeros(len(prompt), 512, 16), None),
    )
    settings = SimpleNamespace(
        data=SimpleNamespace(num_frames=25, height=256, width=448, reference_top_k=3),
        training=SimpleNamespace(num_train_timesteps=1000, counterfactual_margin=0.05,
                                 counterfactual_weight=0.5, get=lambda key, default: 0.05),
    )
    loss = training.forward_loss(
        pipeline, model, tensors, records, [0], settings, "cpu", torch.float32,
        [1, 2, 2, 2], torch.arange(8), condition_scale=0.05,
        counterfactual=True, generator=torch.Generator().manual_seed(42),
        negative_pool=torch.arange(4),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert model.token_projector[1].weight.grad.abs().sum() > 0


def test_reject_changed_seed_before_resuming(tmp_path, monkeypatch):
    import json
    import sys

    gen = script("eval/generate_project_ablation.py")
    manifest = tmp_path / "eval.jsonl"
    rows = [dict(sample_id=k, video_id=k, pair_id=k, generation_seed=42) for k in ("a", "b")]
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "generate", "--eval-manifest", str(manifest), "--feature-store", "unused",
        "--checkpoint", "unused", "--variants", "B3", "SWAP_AUDIO",
        "--limit", "1", "--output-dir", str(tmp_path / "results"),
    ])

    class StopBeforeInference(Exception):
        pass

    class Stub:
        def __init__(self, args):
            pass

        def conditions(self, row, condition_row, donor_row):
            assert row == condition_row == rows[0]
            assert donor_row == rows[1]
            raise StopBeforeInference

    monkeypatch.setattr(gen, "AblationGenerator", Stub)
    with pytest.raises(StopBeforeInference):
        gen.main()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--seed", "77"])
    with pytest.raises(ValueError, match="settings changed"):
        gen.main()


def test_build_validation_manifest_from_cached_metadata_and_reject_media_leak(tmp_path, monkeypatch):
    import json
    import sys

    from mugen.evaluation.condition_controls import validate_gallery

    builder = script("eval/build_project_eval_manifest.py")
    rows = [
        dict(sample_id=str(i), video_id=str(i), media_sha256=str(i), status="ok",
             split="val" if i < 8 else "train", caption="clip", keyframe_path="x.jpg",
             audio_path="x.wav", video_path="x.mp4") for i in range(9)
    ]
    validate_gallery(rows)
    with pytest.raises(ValueError, match="duplicate media_sha256"):
        validate_gallery([*rows, dict(sample_id="other", media_sha256="8")])
    (tmp_path / "manifest.json").write_text(json.dumps({
        "feature_source": "real", "rows": 9, "shards": [{"metadata": "one.jsonl"}],
    }), encoding="utf-8")
    (tmp_path / "one.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    dest = tmp_path / "val.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "build", "--feature-store", str(tmp_path), "--split", "val", "--samples", "8",
        "--output", str(dest), "--case-output", str(tmp_path / "val_cases.jsonl"),
    ])
    builder.main()
    assert {r["video_id"] for r in builder.read_jsonl(dest)} == {str(i) for i in range(8)}


def test_ranked_preserves_fusion_and_tracks_reference_order():
    model, t, _ = fixture()
    refs = t["video"][:3].unsqueeze(0)
    inputs = {k: v[:1] for k, v in t.items() if k in model.modalities}

    def get_tokens(r, **kw):
        return model("x", None, inputs, reference_embeddings=r, **kw).condition_tokens

    baseline = get_tokens(refs)
    ranked = get_tokens(refs, ranked_reference_tokens=True)
    flipped = get_tokens(refs.flip(1), ranked_reference_tokens=True)
    assert torch.equal(ranked[:, :3], baseline[:, :3])
    assert torch.equal(ranked[:, 7:], baseline[:, 7:])
    assert not torch.allclose(ranked[:, 4:7], flipped[:, 4:7])
    assert torch.allclose(ranked[:, 3], flipped[:, 3], atol=1e-6)
    with pytest.raises(ValueError, match="one reference"):
        get_tokens(refs[:, :2], ranked_reference_tokens=True)
