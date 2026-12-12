# MUGen-VR

[简体中文](README.zh-CN.md) · [Conditioner weights](https://huggingface.co/TomLjm/MUGen-VR-AnyFlow-Conditioner) · [Video comparisons](https://huggingface.co/spaces/TomLjm/MUGen-VR-Evaluation) · [Per-video scores](hf_space/pairs.csv) · [CPU diagnostics and controlled comparisons (中文)](docs/diagnostics.zh-CN.md)

MUGen-VR is an experimental framework for retrieval-augmented image-to-video generation.
It compares frozen AnyFlow-FAR with and without a learned multimodal conditioner
under the same prompt, first frame and random seed.

ImageBind encodes the prompt, image and audio. A fused query retrieves three videos
from an InternVideo2 gallery. The conditioner projects three fusion tokens, four
reference tokens and eight temporal audio tokens into the 4,096-dimensional UMT5
space and appends them to `prompt_embeds`. The released model has 32.8M trainable
conditioner parameters. Audio guides the visuals and the generated MP4 is silent.

[![MUGen-VR architecture](docs/assets/mugen-vr-architecture.jpeg)](docs/assets/mugen-vr-architecture.jpeg)

## What changed on 40 held-out videos?

On these MSR-VTT inputs, three consistency scores increased slightly on average
and both visual quality scores decreased. All five paired 95% intervals include
zero. The experiment used one generation seed (42) and a validation-selected
condition scale of 0.05. The results leave the overall quality effect uncertain.

| VBench dimension | AnyFlow | MUGen-VR | Mean Δ | 95% CI for Δ | Improved |
|---|---:|---:|---:|---:|---:|
| Subject consistency | 0.88328 | 0.88596 | +0.00268 | [-0.00577, +0.01137] | 22/40 |
| Motion smoothness | 0.98201 | 0.98248 | +0.00046 | [-0.00039, +0.00129] | 25/40 |
| Temporal flickering | 0.96963 | 0.96978 | +0.00014 | [-0.00097, +0.00125] | 21/40 |
| Aesthetic quality | 0.46403 | 0.45944 | -0.00458 | [-0.01705, +0.00548] | 18/40 |
| Imaging quality | 0.54485 | 0.53668 | -0.00817 | [-0.01868, +0.00275] | 18/40 |

Δ is the MUGen-VR score minus the frozen AnyFlow score. Higher is better for each
dimension. The eight video pairs in the gallery were selected for the **largest
increases in subject consistency**. The [CSV](hf_space/pairs.csv) covers all 40 pairs.
See the [protocol](docs/experiments.md) and [machine-readable report](reports/project-final/final-report.json).

## Recompute the table on CPU

Use Python 3.10+ and a Bash shell. This step requires only NumPy and the checked-in CSV.

```bash
git clone https://github.com/TomLjm/MUGen-VR.git
cd MUGen-VR
python -m pip install "numpy>=1.24"
PYTHONPATH=src python scripts/eval/build_paired_report.py \
  --from-csv hf_space/pairs.csv --output outputs/paired-report.json
```

## Check the released conditioner

Run from the repository root. This CPU check uses synthetic embeddings and the
public weights. It checks retrieval, the 15-token projection and concatenation with
a 512-position prompt. Expected shapes are `(1, 15, 4096)` and `(1, 527, 4096)`.

```bash
python -m pip install torch numpy safetensors huggingface_hub
hf download TomLjm/MUGen-VR-AnyFlow-Conditioner --local-dir checkpoints/conditioner
PYTHONPATH=src python scripts/infer/check_conditioner.py --checkpoint checkpoints/conditioner
```

## Generate a video pair

Follow the [GPU and gallery setup](docs/experiments.md#prepare-a-local-gallery)
to install the generation dependencies and prepare ImageBind, InternVideo2 and a
local feature store. Supply a prompt, an image and a WAV file. The first run loads
[NVIDIA AnyFlow-FAR](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers).

```bash
python scripts/demo/gradio_app.py \
  --checkpoint checkpoints/conditioner \
  --feature-store cache/features/msrvtt-real-temporal-v2 \
  --prompt "A violinist plays on stage" \
  --image inputs/first.jpg --audio inputs/music.wav \
  --seed 42 --output-dir outputs/violin
```

The demo saves two silent renders, a labeled `comparison.mp4` and `generation.json`.
The preview plays the supplied audio, trimmed or padded to the generated duration.
Omit audio for a silent preview. Use a fresh output directory per run.

For a custom reference, pass `--video inputs/reference.mp4` and
`--internvideo-checkpoint "$INTERNVIDEO_CKPT"`. The clip replaces gallery retrieval.
If the image is omitted, both renders start with the clip's first frame.
Use `--audio-from-video` instead of `--audio` to condition on its soundtrack.
A custom clip contributes a pooled video embedding. A gallery is optional.

With the serving extra installed, start the loopback-only Gradio app with
`python scripts/demo/launch.py --assets ~/MUGen-VR --port 7860` in the new checkout.
The asset root contains the old weights, gallery and upstream source trees.
Use `--check` for resource discovery, `--example` for a real validation pair,
`--probe` for the CPU probe or `--pilot` for the eight single-query controls.
See [custom inputs and port forwarding](README.zh-CN.md#用自己的素材生成对比视频).

[Batch evaluation and training](docs/experiments.md#generate-the-evaluation-pairs)
cover the dataset manifests, temporal audio features, frozen inference, optional
LoRA experiments and VBench commands. Run the CPU tests with
`python -m pip install -e '.[dev]'` followed by `python -m pytest -q`.

## License and upstream assets

Project code is [MIT licensed](LICENSE). Obtain the backbone, encoders and reference
media separately. AnyFlow and ImageBind carry non-commercial restrictions.
See [third-party notices](THIRD_PARTY_NOTICES.md) and the
[source revisions](third_party/manifest.yaml).
