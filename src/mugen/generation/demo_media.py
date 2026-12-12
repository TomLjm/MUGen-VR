"""Prepare local inputs and export two silent renders plus a labeled preview."""

import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw

FPS = 8


def ffmpeg():
    try:
        import imageio_ffmpeg
    except ImportError:
        binary = shutil.which("ffmpeg")
        if not binary:
            raise RuntimeError("Install imageio-ffmpeg or FFmpeg")
        return binary
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args, data=None):
    result = subprocess.run(
        [ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", *map(str, args)],
        input=data, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL,
    )
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace")[-1000:])


def prepare_inputs(directory, image, audio, video, from_video, frames):
    """Use a shared image. Only use the clip's soundtrack when explicitly selected."""
    directory = Path(directory)
    if not image and not video:
        raise ValueError("Provide an image or a reference video for the first frame.")
    if from_video and (not video or audio):
        raise ValueError("To use the video soundtrack, provide a video and leave audio empty.")
    first = directory / "first.bmp"
    if image:
        with Image.open(image) as source:
            source.convert("RGB").save(first)
    else:
        _run(["-i", video, "-map", "0:v:0", "-frames:v", "1", "-y", first])
    if not (audio or from_video):
        return first, None
    # Use exactly the same audio interval in ImageBind, the temporal features and the preview.
    waveform = directory / "condition.wav"
    _run(["-i", video if from_video else audio, "-map", "0:a:0", "-vn", "-ac", "1",
          "-ar", "16000", "-af", "apad", "-t", str(frames / FPS), "-c:a", "pcm_s16le",
          "-y", waveform])
    return first, waveform


def _encode(rgb, path, audio=None):
    n, h, w, channels = rgb.shape
    if channels != 3 or n < 1 or h % 2 or w % 2:
        raise ValueError("Expected RGB frames with even dimensions")
    args = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", FPS, "-i", "pipe:0"]
    if audio:
        args += ["-i", audio, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-t", str(n / FPS)]
    codec = os.environ.get("MUGEN_VIDEO_CODEC", "libx264")
    args += ["-c:v", codec, "-pix_fmt", "yuv420p"]
    if codec == "libx264":
        args += ["-crf", "16"]
    args += ["-movflags", "+faststart", "-y", path]
    _run(args, np.ascontiguousarray(rgb).tobytes())


def save_comparison(directory, baseline, conditioned, audio=None):
    """Always show B0 on the left and the conditioned result on the right."""
    if baseline.shape != conditioned.shape:
        raise ValueError("The two renders must have identical shapes")
    directory = Path(directory)
    videos = []
    for tensor, name in [(baseline, "baseline"), (conditioned, "mugen")]:
        rgb = tensor.detach().cpu().permute(0, 2, 3, 1).clamp(0, 1).mul(255).byte().numpy()
        _encode(rgb, directory / f"{name}.mp4")
        videos.append(rgb)
    joined = np.concatenate(videos, axis=2)
    width = joined.shape[2]
    strip = Image.new("RGB", (width, 32), "#101827")
    pen = ImageDraw.Draw(strip)
    for x, label, color in [(12, "B0   Frozen AnyFlow", "white"),
                            (width // 2 + 12, "MUGen-VR   Conditioned", "#68e3bd")]:
        pen.text((x, 9), label, fill=color)
    header = np.broadcast_to(np.asarray(strip), (len(joined), 32, width, 3))
    _encode(np.concatenate([header, joined], axis=1), directory / "comparison.mp4", audio)
