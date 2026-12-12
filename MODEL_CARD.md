---
license: other
license_name: mit-code-with-noncommercial-upstream-weight-restrictions
base_model: nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers
base_model_relation: adapter
pipeline_tag: image-to-video
tags:
  - multimodal
  - video-generation
  - retrieval
  - adapter
---

# MUGen-VR AnyFlow Conditioner

[Source and setup](https://github.com/TomLjm/MUGen-VR) · [Video comparisons](https://huggingface.co/spaces/TomLjm/MUGen-VR-Evaluation) · [Per-video scores](https://github.com/TomLjm/MUGen-VR/blob/main/hf_space/pairs.csv)

This repository contains the **32.8M-parameter conditioner** for frozen AnyFlow-FAR.
Load the directory with MUGen-VR's `load_conditioner` helper. The generation script
loads the NVIDIA backbone separately. The public profile uses three retrieved
videos, four reference tokens, three fusion tokens, eight temporal audio tokens
and condition scale 0.05. LoRA is disabled.

## Check the weights on CPU

```bash
git clone https://github.com/TomLjm/MUGen-VR.git
cd MUGen-VR
python -m pip install torch numpy safetensors huggingface_hub
hf download TomLjm/MUGen-VR-AnyFlow-Conditioner --local-dir checkpoints/conditioner
PYTHONPATH=src python scripts/infer/check_conditioner.py --checkpoint checkpoints/conditioner
```

This uses synthetic inputs and the real weight shards. Expect 15 tokens of width 4096.

## Generate a pair on a CUDA GPU

Complete [GPU setup and reference indexing](https://github.com/TomLjm/MUGen-VR/blob/main/docs/experiments.md#prepare-a-local-gallery)
first. Replace the input paths with your own files.

```bash
python scripts/demo/gradio_app.py \
  --checkpoint checkpoints/conditioner \
  --feature-store cache/features/msrvtt-real-temporal-v2 \
  --prompt "A violinist plays on stage" \
  --image inputs/first.jpg --audio inputs/music.wav \
  --seed 42 --output-dir outputs/violin
```

The script writes a frozen baseline, a conditioned video and retrieval metadata.
Audio contributes to the visual tokens. Both MP4s are silent.

## Paired evaluation

On 40 held-out MSR-VTT inputs at generation seed 42, three consistency means
rose slightly and two quality means fell. All five paired 95% intervals include
zero. The gallery shows the eight largest subject-consistency increases.
The [protocol](https://github.com/TomLjm/MUGen-VR/blob/main/docs/experiments.md) describes the bootstrap analysis.

| VBench dimension | AnyFlow | MUGen-VR | Mean Δ | 95% CI for Δ | Improved |
|---|---:|---:|---:|---:|---:|
| Subject consistency | 0.88328 | 0.88596 | +0.00268 | [-0.00577, +0.01137] | 22/40 |
| Motion smoothness | 0.98201 | 0.98248 | +0.00046 | [-0.00039, +0.00129] | 25/40 |
| Temporal flickering | 0.96963 | 0.96978 | +0.00014 | [-0.00097, +0.00125] | 21/40 |
| Aesthetic quality | 0.46403 | 0.45944 | -0.00458 | [-0.01705, +0.00548] | 18/40 |
| Imaging quality | 0.54485 | 0.53668 | -0.00817 | [-0.01868, +0.00275] | 18/40 |

## Files and use

The 20 safetensors shards, index, `mugen_config.json`, `evaluation.json` and
`MANIFEST.json` describe the release. Obtain AnyFlow, ImageBind, InternVideo2
and reference media separately. Project code is MIT licensed. AnyFlow and
ImageBind carry non-commercial restrictions. See the
[upstream notices](https://github.com/TomLjm/MUGen-VR/blob/main/THIRD_PARTY_NOTICES.md).
