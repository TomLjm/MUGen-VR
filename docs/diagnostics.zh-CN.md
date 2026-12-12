# MUGen-VR 从公开模型到条件对照

[项目主页](../README.zh-CN.md) · [英文环境与数据说明](experiments.md) · [公开模型](https://huggingface.co/TomLjm/MUGen-VR-AnyFlow-Conditioner) · [40 对得分](../hf_space/pairs.csv)

这次实验先回答两个问题。固定首帧、文字和生成噪声后，换掉检索结果，动作会更偏离目标吗？保留参考和全局音频，把节拍平移半段，画面运动峰值会跟着移动吗？

## 1. 先理解一次生成

以“一个人在台上拉小提琴”为例。输入首帧确定人物和舞台，文字描述动作，音频提供音乐内容和时序。模型输出无声视频。原视频其余帧可用于训练监督和离线评测，测试时不得作为参考进库。

| 步骤 | 输入和计算 | 需要检查的信号 |
|---|---|---|
| 建库 | 从 MSR-VTT 切分出训练、验证和测试视频。FFmpeg 取首帧、音轨。ImageBind 分别编码文字、首帧、音频。InternVideo2 用四帧编码整段视频 | 每条记录保留来源 ID。同源片段及近重复素材应在切分前分组 |
| 查询 | 将三种 1024 维向量投影到 768 维，经门控和跨模态注意力生成查询，与训练库视频向量做余弦检索 | 取前三个。核对动作、方向和速度，记录分数和 ID |
| 参考 | ReferenceAdapter 用四个查询汇聚三条参考。四个输出的均值还会进入第二次融合 | 检查位置间相似度、替换参考后的响应 |
| 时序 | 全段音频均分为八个窗口，每窗 64 维 log-mel、能量和起音强度各一维 | 检查音乐、对白、解说和画外音是否真的能预测动作 |
| 注入 | 取第二次融合的三个门控向量、四个参考向量和八个时序向量，叠加类型或位置向量，投影到 4096 维 | 15 个 token 乘以 0.05 × 7 / 15，拼到 512 个文字位置之后。该系数是输入缩放量，注意力响应需另测 |
| 生成 | 冻结的 AnyFlow-FAR 1.3B 接收首帧与上下文，默认四步，448 × 256，25 帧，8 fps | B0 用原始文字和首帧。B3 用同一首帧、文字、随机种子和附加条件。按同一 ID 比较 |

训练分两段。第一段用对称 InfoNCE、一致性和门控正则学习检索表示与参考汇聚。第二段使用视频潜变量做流匹配，加入错配排序损失和节奏相关损失。公开权重配置记录了 6,000 行特征、检查点步号 10 和关闭 LoRA。步号本身无法还原此前所有训练历程。

## 2. 在 CPU 上完整走通可公开验证的部分

以下为 Bash 命令。Python 3.10+，建议使用独立环境。只有最后的帧差检查需要 FFmpeg。

```bash
git clone -b research/condition-controls --single-branch https://github.com/TomLjm/MUGen-VR.git
cd MUGen-VR
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pandas pillow safetensors huggingface_hub pytest
export PYTHONPATH=src
hf download TomLjm/MUGen-VR-AnyFlow-Conditioner --local-dir checkpoints/conditioner
python scripts/infer/check_conditioner.py --checkpoint checkpoints/conditioner
python scripts/infer/probe_conditioner.py --checkpoint checkpoints/conditioner
python scripts/eval/build_paired_report.py --from-csv hf_space/pairs.csv --output outputs/report.json
python scripts/eval/audit_paired_seeds.py hf_space/pairs.csv --output outputs/audit.json
python -m pytest -q tests/test_condition_controls.py tests/test_lora_training.py tests/test_paired_report.py
python scripts/eval/audit_gallery_motion.py
```

Windows PowerShell 下使用 `.\.venv\Scripts\Activate.ps1` 和 `$env:PYTHONPATH="src"`。本地已有训练格式的 `conditioner.pt` 时可把 `--checkpoint` 指向其目录。FFmpeg 未在 PATH 中时使用 `--ffmpeg` 指定可执行文件。

### 应看到什么

1. 真实权重配合合成输入，得到 `condition_tokens=(1, 15, 4096)` 和 `merged_prompt=(1, 527, 4096)`。这里用零张量替代文本编码器输出。
2. 探针默认使用固定种子、16 个合成查询和 128 条合成库向量。文字、图像、音频与视频全局向量做单位化。参考输入两两余弦均值约 0.0068，适配器输出约 0.9999999，加入类型向量并投影后约 0.9764。把四个输出换成其均值的四份副本，参考区缩放后 RMS 变化约 0.00000329。改用不同参考约 0.00963。优先在真实特征上重复这个检查。
3. 用同一批历史分数重算均值、配对区间、双侧符号检验和逐一留出敏感性。五个区间都包含零。单个生成种子只能反映该种子下的视频间差异。所有样本都保留在主结果中。
4. 在公开的八对视频上，FFmpeg 将各帧缩到 224 × 128 灰度，计算相邻帧绝对差均值。六对的 B3 帧差更小。video8076 从 0.01475 降到 0.00609，主体一致性增加 0.09340，美学质量下降 0.18502。机位、运动、闪烁和剪辑都会影响帧差。这八对按主体一致性涨幅选取，不能据此推算其余 32 对。

| 维度 | 均值差 | 正向样本 | 双侧符号检验 p |
|---|---:|---:|---:|
| 主体一致性 | +0.002677 | 22/40 | 0.636 |
| 运动平滑度 | +0.000464 | 25/40 | 0.154 |
| 时间闪烁得分 | +0.000143 | 21/40 | 0.875 |
| 美学质量 | −0.004584 | 18/40 | 0.636 |
| 成像质量 | −0.008170 | 18/40 | 0.636 |

符号检验只看差值方向，零差值剔除。这里列的是未经多重比较校正的探索性结果。主体一致性中位数差为 +0.000721，逐一留出均值的下限为 +0.000350。单种子数据无法区分换种子波动和样本差异。

## 3. 有真实特征后，先复查检索

在独立 CUDA 环境按[数据准备说明](experiments.md#prepare-a-local-gallery)安装上游依赖、准备许可证允许的媒体和权重。运行 `build_msrvtt_archive_manifest.py` → `index_msrvtt_archive.py` → `extract_real_features.py` → `augment_temporal_audio_features.py`。已有带时序特征的缓存可以跳过提取。

```bash
export PYTHONPATH=src
STORE=cache/features/msrvtt-real-temporal-v2
CKPT=checkpoints/conditioner
python scripts/infer/probe_conditioner.py --checkpoint "$CKPT" --feature-store "$STORE" --count 64
```

该命令在 CPU 上取验证集查询和训练库，检查参考重复程度。另用[检索评测脚本](../scripts/eval/evaluate_project_retrieval.py)核查查询在目标集合中的配对排名。还要盲查实际入选的训练库参考，给动作、方向和速度分别打分。能找回查询本身与能找到有用的外部参考是两项不同的任务。

## 4. 将来做一次受控生成

先用验证集调试。下面从已有特征缓存中选八条验证视频。训练库至少六条。脚本检查重复视频 ID 和已有的媒体哈希，近重复素材需要额外筛查。用独立输出目录区分种子。下面命令每个目标生成八段视频，首次仅做一组。所有组共用提示词、首帧和生成种子。

```bash
python scripts/eval/build_project_eval_manifest.py \
  --feature-store "$STORE" --split val --samples 8 --output data/msrvtt/val.jsonl \
  --case-output data/msrvtt/val_cases.jsonl
python scripts/eval/generate_project_ablation.py \
  --eval-manifest data/msrvtt/val.jsonl --feature-store "$STORE" --checkpoint "$CKPT" \
  --variants B0 B3 ZERO15 NO_REF RANDOM_REF MEAN_REF SWAP_AUDIO SHIFT_TIME \
  --seed 42 --limit 1 --condition-scale 0.05 --top-k 3 \
  --frames 25 --height 256 --width 448 --steps 4 --output-dir outputs/val-s42
```

| 与哪一组比较 | 固定什么、改变什么 | 最先看什么 |
|---|---|---|
| B0 与 ZERO15 | B0 完全绕过注入。ZERO15 拼接 15 个零向量 | 仅增加上下文长度是否会改变输出 |
| B3 与 ZERO15 | 保持 527 个位置，加入学习到的内容 | 条件路径对输出的总影响 |
| B3 与 NO_REF | 融合前移除全部参考内容，保留四个恒定占位，音频不变 | 参考是否增加信息。旧 no-reference 仅在融合后删位置 |
| B3 与 RANDOM_REF | 随机取与前三条不重叠的训练库行，沿用原分数的排名权重 | 正确检索能否提高动作匹配，排查只靠增加 token 的收益 |
| B3 与 MEAN_REF | 将适配器的四个输出换成同一均值，保留类型向量 | 四个查询的独立贡献 |
| B3 与 SWAP_AUDIO | 更换全局及八窗音频，固定原参考与分数 | 同一画面下声音内容能否改变运动 |
| B3 与 SHIFT_TIME | 只循环平移四个音频窗口，全局音频和检索固定 | 动作峰值是否随节奏移动。周期正好重合的样本另做非周期对照 |

`SWAP_AUDIO` 从完整清单取下一条，最后一条回绕。先审查清单中的配对，避免近重复音频。结果按组写入 MP4，并保存 `run.json` 和 `results-part-*.jsonl`。同一清单去掉限制可继续。若原地替换了权重或缓存，也应换目录。

## 5. 怎样决定下一步

- 若 B3 和 ZERO15 几乎一致，先追踪固定噪声下的分层注意力、预测速度差和梯度。先验证单批过拟合，再比较已有拼接与可学习残差门控。只在验证集选择注入强度。
- 若 B3 对参考有响应，但与随机参考的动作匹配相当，先加同物体不同动作的难负例，给参考保存短片段和运动特征。若 MEAN_REF 与 B3 接近，优先试一个池化向量或按检索排名分配位置。
- 若交换音频有变化而平移节拍无效，先按统一时间戳裁剪视频和音频。用有清晰起音与可见动作的场景，对每个潜变量时间块注入对应窗口。保留对白、配乐和画外音作为负对照。
- 若主体分数上升伴随运动变少，检查光流幅度、动态程度、动作完成率及盲评偏好。把美学与成像质量同时设为保护指标。音画实验应预先指定起音与运动峰值的允许时延，避免逐样本选择最有利的时延。

## 6. 再训练和正式评估

[训练步骤](experiments.md#train-a-new-conditioner)先运行融合训练和 train、val 音画审计。第二段可以使用下面的冻结骨干模式。默认历史路径仍联合训练 LoRA。新模式跳过 LoRA 建立和保存，将验证强度设为 0.05。音画同步筛选作用于训练目标，检索库使用全部训练行。错配检索同时排除目标和条件来源。

```bash
accelerate launch --num_processes 1 scripts/train/train_lora.py \
  --config configs/training/lora_project.yaml --conditioner-only \
  --feature-store "$STORE" --fusion-checkpoint outputs/fusion-real-v1/best-seed-42.pt \
  --output-dir outputs/conditioner-only
```

先比较同一联合训练检查点启用和关闭配套 LoRA 的表现。配套 LoRA 需要原训练目录，公开模型只提供 conditioner。然后在相同数据、训练步数和验证设置下比较从头训练的冻结模式。本分支保留联合错配训练目标，单因素消融用于诊断。训练步数由验证集控制能力及画质共同决定。

正式评估前锁定主指标、方向、最小有意义差异、样本量、种子及画质容忍度。用验证集的配对方差估计所需视频数。已经反复查看的 40 对用于历史复核，新方案使用独立留出集。按[逐组评测步骤](experiments.md#score-newly-generated-videos)为各个种子单独导出配对 CSV，导出时传入正确的 `--generation-seed`。保持视频集合相同。

```bash
python scripts/eval/audit_paired_seeds.py outputs/s*/pairs.csv --output outputs/pooled.json
```

对每个视频先平均多个种子下的配对差，再按视频做 10,000 次 bootstrap，另报每个种子的均值。区间以观察到的种子集合为条件。脚本拒绝重复种子和不一致的视频集合。主张检索有效时要报告匹配参考对随机参考的差异。主张音频可控时要报告时序干预结果。通用 VBench 维度作为画质与稳定性检查。

## 追加对照 RANK_REF

`python scripts/demo/launch.py --assets ~/MUGen-VR --pilot` 依次生成 B0、B3、ZERO15、NO_REF、RANDOM_REF、MEAN_REF、SWAP_AUDIO、SHIFT_TIME、RANK_REF。使用同一条验证样本、seed 42 和冻结的生成器。RANK_REF 保留原融合输入和原四个位置的均值，首位放均值，后三位分别加上按检索排名排列、去中心化的三个参考特征。投影后均值可能因 LayerNorm 改变。实验沿用同一套权重，默认 B3 保持原样。

日志中的 `mae_vs_B3_255` 是与同一轮较早生成的 B3 比较，去掉首帧后对压缩前的 RGB 逐元素取平均绝对差，单位为 0 到 255 的像素值。只有本次进程中该样本已经生成相应对照时才会记录差异。它衡量画面变化幅度。判断变化是否符合输入仍需动作语义、音画对齐和盲评。比较 B0 与 ZERO15 可以检查附加位置本身的作用。

在 24 GiB 显卡上，网页和命令行会在编码完成后将 ImageBind 和 InternVideo2 移回主存。网页一次处理一条请求。已有推理环境可执行 `python -m venv --system-site-packages .venv-demo`，然后执行 `.venv-demo/bin/python -m pip install 'gradio>=5.50,<6'`，用 `.venv-demo/bin/python` 启动网页。建议将 TMPDIR 指向空间充足的数据盘。
