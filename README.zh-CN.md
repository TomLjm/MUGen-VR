# MUGen-VR

[English](README.md) · [条件模块权重](https://huggingface.co/TomLjm/MUGen-VR-AnyFlow-Conditioner) · [视频对比](https://huggingface.co/spaces/TomLjm/MUGen-VR-Evaluation) · [逐视频分数](hf_space/pairs.csv) · [CPU 实跑与消融指南](docs/diagnostics.zh-CN.md)

MUGen-VR 是一个检索增强的图生视频实验框架。固定提示词、首帧和随机种子，比较冻结的 AnyFlow-FAR 在接入多模态条件模块前后的输出。

ImageBind 编码文本、图像和音频。融合后的查询向量从 InternVideo2 视频库中检索 3 个参考视频。条件模块将 3 个融合 token、4 个参考 token 和 8 个时序音频 token 投影到 4096 维 UMT5 空间，拼接到 `prompt_embeds` 后。公开条件模块约有 3280 万个参数。音频参与视觉生成，输出为无声 MP4。

[![MUGen-VR 架构](docs/assets/mugen-vr-architecture.jpeg)](docs/assets/mugen-vr-architecture.jpeg)

## 40 对视频的评测结果

在 40 个 MSR-VTT 留出样本上，三个一致性维度的均值小幅上升，美学质量和成像质量的均值下降。五项差值的配对 95% 置信区间均包含零，整体质量收益仍有待验证。本次使用单一生成种子 42，条件强度 0.05 由验证集选定。

| VBench 维度 | AnyFlow | MUGen-VR | 平均差值 | 差值的 95% 置信区间 | 改善样本 |
|---|---:|---:|---:|---:|---:|
| 主体一致性 | 0.88328 | 0.88596 | +0.00268 | [-0.00577, +0.01137] | 22/40 |
| 运动平滑度 | 0.98201 | 0.98248 | +0.00046 | [-0.00039, +0.00129] | 25/40 |
| 时序抗闪烁 | 0.96963 | 0.96978 | +0.00014 | [-0.00097, +0.00125] | 21/40 |
| 美学质量 | 0.46403 | 0.45944 | -0.00458 | [-0.01705, +0.00548] | 18/40 |
| 成像质量 | 0.54485 | 0.53668 | -0.00817 | [-0.01868, +0.00275] | 18/40 |

差值为 MUGen-VR 减去冻结的 AnyFlow，各项均为分数越高越好。视频演示选取**主体一致性涨幅最大的 8 对**。[逐样本 CSV](hf_space/pairs.csv) 覆盖全部 40 对，另见[实验协议](docs/experiments.md)和[汇总结果](reports/project-final/final-report.json)。

## 用 CPU 复算表格

使用 Python 3.10 及以上版本和 Bash。复算只需要 NumPy 与仓库中的 CSV。

```bash
git clone https://github.com/TomLjm/MUGen-VR.git
cd MUGen-VR
python -m pip install "numpy>=1.24"
PYTHONPATH=src python scripts/eval/build_paired_report.py \
  --from-csv hf_space/pairs.csv --output outputs/paired-report.json
```

## 验证公开权重

在仓库根目录执行以下命令。检查脚本使用公开权重和模拟特征，在 CPU 上验证检索、15 个条件 token 的投影和拼接。预期输出形状为 `(1, 15, 4096)` 和 `(1, 527, 4096)`。

```bash
python -m pip install torch numpy safetensors huggingface_hub
hf download TomLjm/MUGen-VR-AnyFlow-Conditioner --local-dir checkpoints/conditioner
PYTHONPATH=src python scripts/infer/check_conditioner.py --checkpoint checkpoints/conditioner
```

## 生成一组对比视频

先按[环境与参考库准备步骤](docs/experiments.md#prepare-a-local-gallery)安装生成依赖，准备 ImageBind、InternVideo2 和本地参考库。将示例路径换成自己的首帧和 WAV 文件。首次运行会加载 [NVIDIA AnyFlow-FAR](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers)。

```bash
python scripts/demo/gradio_app.py \
  --checkpoint checkpoints/conditioner \
  --feature-store cache/features/msrvtt-real-temporal-v2 \
  --prompt "A violinist plays on stage" \
  --image inputs/first.jpg --audio inputs/music.wav \
  --seed 42 --output-dir outputs/violin
```

输出目录包含 `baseline.mp4`、`mugen.mp4` 和 `generation.json`。JSON 记录了参考视频描述、检索得分、门控权重和耗时。使用交互演示时，先执行 `pip install -e '.[serving]'`，再运行同一脚本，只传入 `--checkpoint` 和 `--feature-store`。

[批量评测与训练](docs/experiments.md#generate-the-evaluation-pairs)介绍了数据准备、时序音频特征、冻结骨干推理、LoRA 实验及 VBench 评测。运行 CPU 测试时，先执行 `python -m pip install -e '.[dev]'`，再执行 `python -m pytest -q`。

## 许可和上游资源

项目代码采用 [MIT 许可](LICENSE)。骨干模型、编码器和参考视频需要分别获取。AnyFlow 与 ImageBind 有非商业用途限制，详见[第三方许可说明](THIRD_PARTY_NOTICES.md)和[上游版本](third_party/manifest.yaml)。
