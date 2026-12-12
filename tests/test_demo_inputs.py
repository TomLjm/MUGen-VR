import importlib.util
import json
import shutil
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from mugen.generation.conditioner import MultimodalConditioner
from mugen.generation.demo_media import prepare_inputs, save_comparison


ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("demo", ROOT / "scripts/demo/gradio_app.py")
DEMO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DEMO)


def test_video_cli_and_audio_conflicts(monkeypatch, tmp_path):
    clip = tmp_path / "source.mp4"
    clip.touch()
    argv = ["demo", "--checkpoint", "release", "--video", str(clip), "--prompt", "dance",
            "--internvideo-checkpoint", "model", "--output-dir", "out", "--audio-from-video"]
    monkeypatch.setattr(sys, "argv", argv)
    args = DEMO.parse_args()
    assert args.reference_video == clip and args.audio_from_video
    assert not args.image and not args.feature_store
    monkeypatch.setattr(sys, "argv", [*argv, "--audio", "other.wav"])
    with pytest.raises(SystemExit):
        DEMO.parse_args()


@pytest.mark.parametrize("mode", ["retrieved", "custom", "none"])
def test_demo_control_paths(mode, monkeypatch, tmp_path):
    gen = DEMO.MUGenDemo.__new__(DEMO.MUGenDemo)
    gen.args = SimpleNamespace(
        enable_lora=False, frames=25, top_k=3, steps=4, height=256, width=448,
        condition_scale=0.05, internvideo_checkpoint="test",
    )
    gen.generator = SimpleNamespace(device="cpu")
    gen.records = [{"sample_id": str(i), "caption": "clip"} for i in range(4)]
    gen.gallery = None if mode == "none" else torch.randn(4, 8)
    gen.conditioner = MultimodalConditioner(
        {"text": 8, "image": 8, "audio": 8, "reference": 8}, 8, 16, temporal_audio_dim=48
    ).eval()
    gen.video_encoder = SimpleNamespace(
        encode_video=lambda path: SimpleNamespace(embedding=torch.ones(1, 8))
    )
    monkeypatch.setitem(sys.modules, "mugen.encoders", SimpleNamespace(
        InternVideoEncoder=object, extract_temporal_audio_features=lambda p: torch.randn(8, 6)
    ))
    gen.imagebind = SimpleNamespace(
        encode_text=lambda t: SimpleNamespace(embedding=torch.randn(1, 8)),
        encode_image=lambda p: SimpleNamespace(embedding=torch.randn(1, 8)),
        encode_audio=lambda p: SimpleNamespace(embedding=torch.randn(1, 8)),
    )
    image = tmp_path / "provided.jpg"
    Image.new("RGB", (32, 24)).save(image)
    captured = []

    def render(bundle, seed, with_lora):
        captured.append((bundle, seed))
        return torch.zeros(25, 3, 32, 32), 1.0

    monkeypatch.setattr(gen, "_render", render)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(DEMO, "save_comparison", lambda *a: None)
    monkeypatch.setattr(DEMO, "prepare_inputs", lambda d, i, a, v, use, n: (i, a))
    result = gen.generate("wave", image, None if mode == "none" else "music.wav", 21,
                          "clip.mp4" if mode == "custom" else None, directory=tmp_path / "out")
    report = json.loads(Path(result[3]).read_text(encoding="utf-8"))
    assert report["reference_mode"] == mode
    assert len(report["references"]) == {"none": 0, "custom": 1, "retrieved": 3}[mode]
    (b0, seed0), (b3, seed3) = captured
    assert b0.prompt == b3.prompt and b0.image is b3.image
    assert seed0 == seed3 == 21 and b0.condition_tokens is None
    assert b3.condition_tokens.shape == (1, 15, 16)
    assert b3.modality_mask["reference"] == (mode != "none")
    assert b3.modality_mask["audio_temporal"] == (mode != "none")
    with pytest.raises(FileExistsError):
        gen.generate("wave", image, None, 21, directory=tmp_path / "out")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_inputs_and_preview_round_trip(tmp_path):
    img = tmp_path / "img.jpg"
    Image.new("RGB", (32, 24)).save(img)
    audio = tmp_path / "audio.wav"
    with wave.open(str(audio), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "none"))
        out.writeframes(bytes(3200))
    first, wav = prepare_inputs(tmp_path, img, audio, None, False, 25)
    assert Image.open(first).size == (32, 24)
    with wave.open(str(wav)) as check:
        assert check.getnframes() == 50000
    base = torch.zeros(25, 3, 128, 224)
    save_comparison(tmp_path, base, base + 1, wav)
    preview = tmp_path / "comparison.mp4"
    frame, extracted = prepare_inputs(tmp_path, None, None, preview, True, 25)
    with Image.open(frame) as pair:
        assert pair.size == (448, 160)
        assert pair.getpixel((100, 80))[0] < 5 and pair.getpixel((300, 80))[0] > 250
    with wave.open(str(extracted)) as check:
        assert check.getnframes() == 50000


def test_encoder_offload_after_error(monkeypatch):
    moves = []
    model = SimpleNamespace(to=lambda device: moves.append(device), cpu=lambda: moves.append("cpu"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: moves.append("empty"))
    with pytest.raises(RuntimeError, match="decode"):
        with DEMO.active_encoder(SimpleNamespace(model=model), "cuda", True):
            raise RuntimeError("decode")
    assert moves == ["cuda", "cpu", "empty"]
