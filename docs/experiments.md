# MUGen-VR experiments

## How to read the release

Each row in [pairs.csv](../hf_space/pairs.csv) represents one held-out MSR-VTT video.
B0 uses the first frame and caption with frozen AnyFlow-FAR 1.3B. B3 adds the learned
multimodal conditioner to those inputs. Both use generation seed 42. The released
condition scale of 0.05 was selected on validation data. At 15 tokens, the code
multiplies projected embeddings by `0.05 × 7 / 15` before concatenation.

| VBench dimension | AnyFlow | MUGen-VR | Mean Δ | 95% CI for Δ | Improved |
|---|---:|---:|---:|---:|---:|
| Subject consistency | 0.88328 | 0.88596 | +0.00268 | [-0.00577, +0.01137] | 22/40 |
| Motion smoothness | 0.98201 | 0.98248 | +0.00046 | [-0.00039, +0.00129] | 25/40 |
| Temporal flickering | 0.96963 | 0.96978 | +0.00014 | [-0.00097, +0.00125] | 21/40 |
| Aesthetic quality | 0.46403 | 0.45944 | -0.00458 | [-0.01705, +0.00548] | 18/40 |
| Imaging quality | 0.54485 | 0.53668 | -0.00817 | [-0.01868, +0.00275] | 18/40 |

For each dimension, compute the B3 minus B0 difference for each video, then
average. “Improved” counts positive differences. The 95% intervals use the
2.5th and 97.5th percentiles of 10,000 paired bootstrap means over video IDs
sorted lexicographically, with NumPy RNG seed 42. These intervals describe
variation across the 40 videos at a fixed generation seed. All five span zero.
The imaging-quality column uses VBench's aggregate scale, so each raw per-video
MUSIQ value is divided by 100. The five dimensions cover the available evaluation
and are not a full VBench benchmark score.

The [eight visual examples](https://huggingface.co/spaces/TomLjm/MUGen-VR-Evaluation)
rank highest by subject-consistency change. Their mean change is +0.03611, versus
+0.00268 across all 40 pairs. The viewer offers a fixed random sample of **scores**,
the full list and both tails. The other 32 pairs have scores only.

To audit the [published summary](../reports/project-final/final-report.json) in Bash
from the repository root, use Python 3.10+ with NumPy installed.

```bash
PYTHONPATH=src python scripts/eval/build_paired_report.py \
  --from-csv hf_space/pairs.csv --output outputs/paired-report.json
```

## Prepare a local gallery

Use a CUDA environment with compatible PyTorch, torchvision and torchaudio builds,
plus FFmpeg and ffprobe on PATH. The generation extra uses Diffusers 0.39.0
for `AnyFlowFARPipeline`. Set up upstream sources at the
[recorded revisions](../third_party/manifest.yaml) in a fresh checkout.

```bash
python -m pip install -e '.[generation,imagebind,internvideo]'
python scripts/setup_third_party.py
hf download TomLjm/MUGen-VR-AnyFlow-Conditioner --local-dir checkpoints/conditioner
python scripts/infer/check_conditioner.py --checkpoint checkpoints/conditioner
```

Obtain the following assets under their upstream terms.

| Asset | Local input |
|---|---|
| [ImageBind Huge](https://github.com/facebookresearch/ImageBind) | `third_party/ImageBind/.checkpoints/imagebind_huge.pth` |
| [InternVideo2 Stage 2, 1B, 224p, 4 frames](https://github.com/OpenGVLab/InternVideo/tree/main/InternVideo2) | Set `INTERNVIDEO_CKPT` to the local checkpoint file |
| [AnyFlow-FAR](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers) | Loaded at generation time, or pass a local snapshot with `--model` |
| MSR-VTT | Train/test annotation lists with `video_id` and `caption` or `captions`, plus media named by video ID |

For a custom gallery, supply a JSONL file with one row per reference, for example
`{"video_id":"clip01","sample_id":"train:clip01","split":"train","caption":"A violinist on stage"}`.
Use it as `--manifest` in the indexing step and change both `--min-valid` thresholds
to the expected gallery size. The demo retrieves up to three training videos.
Use distinct reference and query clips.

For MSR-VTT, start with the 9K/1K annotation lists. Adjust the paths to your archive.
If audio is stored separately, add `--source-audio-root` to the indexing command.

```bash
export INTERNVIDEO_CKPT=/path/to/internvideo2-stage2-1b.pth
python scripts/prepare_data/build_msrvtt_archive_manifest.py \
  --train-json data/msrvtt/train.json --test-json data/msrvtt/test.json \
  --revision local-9k-1k --output data/msrvtt/source.jsonl
python scripts/prepare_data/index_msrvtt_archive.py \
  --manifest data/msrvtt/source.jsonl --video-root data/msrvtt/videos \
  --result data/msrvtt/media_manifest.jsonl --min-valid 5000
python scripts/extract_features/extract_real_features.py \
  --manifest data/msrvtt/media_manifest.jsonl \
  --internvideo-checkpoint "$INTERNVIDEO_CKPT" \
  --output cache/features/msrvtt-real-v1 --resume --min-valid 5000
python scripts/extract_features/augment_temporal_audio_features.py \
  --input cache/features/msrvtt-real-v1 \
  --output cache/features/msrvtt-real-temporal-v2
```

The last step adds eight 66-dimensional audio windows to each row. Use the new
store for release evaluation and training. The published configuration records
6,000 feature rows. Local media availability, caption choice, gallery composition
and dependency versions can affect regenerated videos. The CSV preserves the
original scores and test IDs independently of those assets.

## Generate the evaluation pairs

The manifest builder checks that all released IDs have a valid test record.
The evaluation gallery uses training rows. Verify that the data split excludes
duplicate media before comparing scores.

```bash
python scripts/eval/build_project_eval_manifest.py \
  --media-manifest data/msrvtt/media_manifest.jsonl \
  --pairs-csv hf_space/pairs.csv --output data/msrvtt/project_eval_40.jsonl
python scripts/eval/generate_project_ablation.py \
  --eval-manifest data/msrvtt/project_eval_40.jsonl \
  --feature-store cache/features/msrvtt-real-temporal-v2 \
  --checkpoint checkpoints/conditioner --variants B0 B3 \
  --condition-scale 0.05 --top-k 3 --frames 25 --height 256 --width 448 --steps 4 \
  --output-dir outputs/release-pairs
```

Add `--limit 1` for a first pair. Repeating the command without the limit resumes
the remaining rows. Use a new output directory when changing settings. B0 and B3
MP4s are written under separate directories, with retrieval metadata in
`results-part-*.jsonl`. For a single prompt and local files, see the
[demo command](../README.md#generate-a-video-pair).

The loader accepts a public shard directory or a training directory containing
`conditioner.pt`. The old `--lora-checkpoint` spelling is an alias for
`--checkpoint`. Only `--enable-token-lora` loads additional LoRA weights.

For retrieval diagnostics, use the same feature store and release directory.

```bash
python scripts/eval/evaluate_project_retrieval.py \
  --eval-manifest data/msrvtt/project_eval_40.jsonl \
  --feature-store cache/features/msrvtt-real-temporal-v2 \
  --conditioner-checkpoint checkpoints/conditioner
```

## Score newly generated videos

Install the evaluation extra and prepare the pinned [VBench](https://github.com/Vchitect/VBench)
runtime dependencies and local evaluator weights. The adapter imports the checkout
in `third_party/VBench` and runs in custom-input mode.

```bash
python -m pip install -e '.[evaluation]'
for variant in B0 B3; do
  python scripts/eval/run_evaluation.py \
    --generated_dir "outputs/release-pairs/$variant" \
    --output "outputs/eval/$variant"
done
python scripts/eval/build_paired_report.py \
  --baseline outputs/eval/B0/vbench/mugen_eval_eval_results.json \
  --mugen outputs/eval/B3/vbench/mugen_eval_eval_results.json \
  --generation-seed 42 --condition-scale 0.05 \
  --pairs-output outputs/eval/pairs.csv --output outputs/eval/report.json
```

The paired exporter checks unique IDs, equal coverage across runs and dimensions,
and agreement with the reported aggregate means. The older
`build_targeted_report.py` reads aggregate reports for the original three metrics.

## Train a new conditioner

Stage one fits multimodal fusion and reference aggregation. Stage two jointly
trains the conditioner and cross-attention LoRA parameters. The public profile
uses only the conditioner at inference. The training configuration also requires
the audio-motion audits for both train and validation splits.

```bash
STORE=cache/features/msrvtt-real-temporal-v2
python scripts/train/train_fusion.py --config configs/training/fusion.yaml \
  --feature-store "$STORE" --output-dir outputs/fusion-real-v1
for split in train val; do
  python scripts/eval/audit_audio_motion_sync.py --feature-store "$STORE" \
    --split "$split" --limit 10000 \
    --output "reports/data-audit/$split-audio-motion-all.json"
done
accelerate launch --num_processes 4 scripts/train/train_lora.py \
  --config configs/training/lora_project.yaml --feature-store "$STORE" \
  --fusion-checkpoint outputs/fusion-real-v1/best-seed-42.pt \
  --output-dir outputs/mugen-conditioner
```

B1 rewrites the caption using retrieval. B2 uses text and image fusion. B3 adds
audio and references together, so B3 versus B0 measures their combined effect.
The `no-reference` token-group switch drops four explicit tokens after fusion.
Reference information can still reach the fusion tokens. The shuffle option
rotates both audio and retrieval sources together.

## Refresh the Hub pages

From a checkout with the package and `huggingface_hub` installed, maintainers can
preview the model-card and Space changes with `python scripts/release/sync_hf.py`.
After `hf auth login` with write access, run `python scripts/release/sync_hf.py --publish`.
The script validates the paired scores and hosted video paths, refreshes the
model file checksums, commits only the listed text files and verifies each upload.
