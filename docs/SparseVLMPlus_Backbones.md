# SparseVLM+ 新 Backbone 与数据集配置

本文档说明如何使用本仓库中新增的 FastV + diff 适配，复现实验中除 LLaVA-1.5 7B/13B 之外的四个图像 backbone。这里的“diff”指当前仓库已有的差分视觉 token 打分方法，新增 backbone 只接入这一种剪枝方法。

## 新 Backbone

默认建议把模型权重放在 `checkpoints/` 下；如果显存和网络环境允许，也可以直接把 Hugging Face repo id 作为 `MODEL_PATH` 使用。

| Backbone | 下载来源 | 建议本地路径 | 评测入口 | 原始视觉 token 数 | 论文保留设置 | 按层数缩放后的剪枝层 |
|---|---|---|---|---:|---|---|
| Qwen2.5-VL 7B | `Qwen/Qwen2.5-VL-7B-Instruct` | `checkpoints/qwen2.5-vl-7b-instruct` | HF processor | 1296 | 512, 384, 256 | 2, 5, 13 |
| LLaVA-OneVision 7B | `llava-hf/llava-onevision-qwen2-7b-ov-hf` | `checkpoints/llava-onevision-qwen2-7b-ov-hf` | HF processor；原始 `lmms-lab/llava-onevision-qwen2-7b-ov` 会被拒绝 | 729 preset（AnyRes 运行时按 `n_img/729` 缩放 schedule） | 保留 40%, 30%, 20% | 2, 5, 13 |
| LLaVA-1.6 34B | `llava-hf/llava-v1.6-34b-hf` | `checkpoints/llava-v1.6-34b-hf` | HF processor；原始 `liuhaotian/llava-v1.6-34b` 会被拒绝 | 1176（builder 固定 `image_grid_pinpoints=[[336,336]]`） | 384, 256, 128 | 2, 11, 28 |
| ConvLLaVA 7B | `ConvLLaVA/ConvLLaVA-sft-1536`；官方 Model Zoo 中 1536 分辨率 SFT 权重 | `checkpoints/convllava-7b` | native LLaVA runner；不要走 HF AutoProcessor | 576 | 192, 128, 96, 64 | 2, 6, 15 |
| Cambrian-1 13B | Cambrian-1 官方发布；若使用 HF 封装可参考 `nyu-visionx/cambrian-13b` | `checkpoints/cambrian-13b` | native LLaVA-style runner（多视觉塔；不要走 HF chat_template） | 576 | 192, 128, 96, 64 | 2, 8, 19 |

剪枝层号是代码中的 0-index layer id。第一段剪枝固定在 `layer=2`；后两段从 SparseVLM 32 层参考 `(2, 6, 15)` 按总 decoder 深度比例迁移：

```text
scaled_layer = round_half_up(reference_layer * new_num_layers / 32)
```

剪枝 token 数不再用几何公式临时计算，而是在 `scripts/eval_diff/sparsevlm_plus/common.sh` 中显式列出。默认表可以是 2 阶段或 3 阶段；当前 Qwen2.5-VL 的 keep384/keep512 使用两阶段表，只在第 2 层和第 5 层剪枝。

四个 backbone 分别对应独立文件：

```text
llava/model/language_model/qwen25_vl_diff.py
llava/model/language_model/llava_onevision_diff.py
llava/model/language_model/llava_next_diff.py
llava/model/language_model/convllava_diff.py
llava/model/language_model/cambrian_diff.py
```

`llava/model/builder_diff.py` 会根据 `MODEL_PATH` 或路径最后一级名称自动匹配 preset。路径名里包含这些关键词即可触发对应配置：`qwen2.5-vl`、`llava-onevision`、`llava-v1.6`/`llava-1.6`/`llava-next-34b`、`convllava`、`cambrian`。

LLaVA-1.6 34B 补充说明：

- 必须使用 Transformers-native 的 `llava-hf/llava-v1.6-34b-hf`（`model_type=llava_next`，`LlavaNextForConditionalGeneration`）。原始 `liuhaotian/llava-v1.6-34b` 是旧 LLaVA-NeXT 格式，builder 会直接拒绝。
- SparseVLM+ Table 3 固定原始视觉 token 数为 1176。builder 默认把 `image_grid_pinpoints` 钉为 `[[336,336]]`（576 base + 24x25 tile = 1176）；AnyRes unpad 使非正方形图片 token 略少于 1176，剪枝表通过 `prune_schedule_ref_image_len=1176` 按 `n_img/1176` 缩放。设 `LLAVA16_IMAGE_GRID_PINPOINTS=default` 可保留 checkpoint 的动态网格。
- Yi-34B decoder 共 60 层，参考层 `(2, 6, 15)` 缩放为 `(2, 11, 28)`。
- 34B bf16 权重约 68GB：A100-80G 单卡一 worker；小卡用 `NUM_GPUS=1 GPU_IDS="0+1" DEVICE_MAP=auto` 让 accelerate 把单 worker 切到多张卡。

## 评测入口选择

对于使用 `AutoProcessor` 和 chat template 的 Hugging Face 多模态模型，例如 Qwen2.5-VL 或已经转换成 Transformers-native 格式的 checkpoint，使用：

```text
llava.eval.model_vqa_loader_hf_diff
scripts/eval_diff/hf_jsonl_parallel.sh
```

对于本仓库原生 LLaVA-1.5 风格的 checkpoint，继续使用已有入口：

```text
llava.eval.model_vqa_loader_diff
scripts/eval_diff/*.sh
```

Qwen2.5-VL 示例，保留 512/1296 个视觉 token：

```bash
MODEL_PATH=checkpoints/qwen2.5-vl-7b-instruct \
FASTV_IMAGE_LEN=1296 \
FASTV_R=0.6049383 \
DATASET_DIR=playground/data/eval/mmstar \
bash scripts/eval_diff/hf_jsonl_parallel.sh
```

ConvLLaVA 1536-resolution SFT 权重下载到本地目录：

```bash
export HF_ENDPOINT=https://hf-mirror.com

hf download ConvLLaVA/ConvLLaVA-sft-1536 \
  --local-dir checkpoints/convllava-7b \
  --local-dir-use-symlinks False

hf download ConvLLaVA/ConvLLaVA-ConvNeXt-1536 \
  --local-dir checkpoints/convllava-convnext-1536 \
  --local-dir-use-symlinks False
```

`ConvLLaVA-sft-1536` 的 `config.json` 里 `mm_vision_tower` 默认仍写成 `ConvLLaVA/ConvLLaVA-ConvNeXt-1536`。当前 builder 会优先识别本地 `checkpoints/convllava-convnext-1536`；如果这个目录不存在，运行时才会按原 repo id 访问 Hugging Face 或镜像站。

LLaVA-OneVision 要使用 `llava-hf/llava-onevision-qwen2-7b-ov-hf`。这个 checkpoint 是 Transformers-native 格式，可以直接使用 `AutoProcessor.apply_chat_template` 和 `LlavaOnevisionForConditionalGeneration`。原始 `lmms-lab/llava-onevision-qwen2-7b-ov` 是 LLaVA-NeXT `llava_qwen` 格式，当前 HF 入口会检测并拒绝它，因为直接用 `LlavaForConditionalGeneration`/`AutoModelForVision2Seq` 加载会随机初始化大量权重，结果无效。

```bash
export HF_ENDPOINT=https://hf-mirror.com

hf download llava-hf/llava-onevision-qwen2-7b-ov-hf \
  --local-dir checkpoints/llava-onevision-qwen2-7b-ov-hf \
  --local-dir-use-symlinks False
```

```bash
MODEL_PATH=checkpoints/llava-onevision-qwen2-7b-ov-hf \
FASTV_IMAGE_LEN=729 \
FASTV_R=0.5994513 \
DATASET_DIR=playground/data/eval/ai2d \
bash scripts/eval_diff/hf_jsonl_parallel.sh
```

## 环境说明

本仓库原始依赖来自较早的 LLaVA 版本。Qwen2.5-VL、LLaVA-OneVision、ConvLLaVA、Cambrian-1 通常需要各自官方代码或较新的 `transformers`。建议在同一个环境中安装数据集和 backbone 需要的依赖：

```bash
pip install -e ".[eval]"
pip install qwen-vl-utils
pip install "numpy<2" "protobuf==3.20.3" "transformers==4.49.0" "accelerate==0.26.1" "timm==1.0.15" datasets pillow
```

不要使用无上限的 `pip install -U transformers`、`transformers>=4.49.0` 或未固定版本的 `accelerate`。服务器当前如果仍是 `torch==2.0.1`，过新的 `transformers` 会要求更高版本 PyTorch；而 `transformers==4.49.0` 的 `device_map`/`low_cpu_mem_usage` 路径又要求 `accelerate>=0.26.0`。当前建议固定为 `accelerate==0.26.1`，并由代码里的兼容 shim 处理旧 torch 没有 `torch.compiler.disable` 的问题。

如果 LLaVA-OneVision 报 `cannot import name 'ImageNetInfo' from 'timm.data'`，说明环境还在使用原始 LLaVA 依赖里的旧 `timm==0.6.13`，需要重新安装 `timm==1.0.15`。

同样不要让 pip 自动升级到 NumPy 2。当前 LLaVA 环境里的 `torch==2.0.1`、`scikit-learn==1.2.2` 等二进制包按 NumPy 1.x ABI 构建，若环境中出现 `numpy==2.x`，会报 `numpy.dtype size changed` 或 `_ARRAY_API not found`。如果已经误升级，直接降回 NumPy 1.x：

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --force-reinstall "numpy==1.26.4" "protobuf==3.20.3" "scikit-learn==1.2.2"
```

ConvLLaVA 当前按本仓库 LLaVA-compatible 原生入口加载，不使用 `AutoProcessor`/`AutoModelForVision2Seq`。如果把它送进 HF 入口，Transformers 会尝试按通用 LLaVA HF 架构解释权重，常见表现是缺少 `preprocessor_config.json` 或随机初始化大量权重，因此当前代码会直接拒绝这条路径。

Cambrian-1 如果依赖自定义模块，请按官方仓库说明安装。Cambrian-1 的 HF checkpoint 使用 `model_type=cambrian_llama`，普通 `transformers==4.49.0` 不会自动识别；需要安装官方 `cambrian` 仓库的 GPU inference 依赖后，才能注册 `CambrianConfig/CambrianLlamaForCausalLM`。评测请走 `native_jsonl_parallel.sh`（`cambrian.sh` 默认）：builder 会加载 4 个 vision tower 的 processor 列表，eval 入口按官方 multi-tower `process_images` + `image_sizes` 推理。不要使用 HF `chat_template` runner。这里的适配负责把 diff 剪枝 patch 到 Llama-like decoder 上；如果官方模型结构没有暴露 `layers`、`embed_tokens`、`norm` 等接口，需要在对应 backbone 文件里继续补专用 adapter。

## 新增数据集

SparseVLM+ 主实验使用了一些原始 LLaVA-1.5 `playground/data/eval` 包里没有的数据集。当前提供一键下载/配置脚本，风格和 `scripts/download_mmmu.py` 类似，但新增数据集不会以 HF cache 作为运行入口：脚本会从 Hugging Face 下载数据并保存到明确的 `raw_datasets` 目录，然后把数据集落成现有评测入口可读的 `questions.jsonl + images/ + metadata.jsonl` 结构。

| 数据集 | 脚本默认 Hugging Face 来源 | 默认 split | 默认输出目录 |
|---|---|---|---|
| AI2D | `lmms-lab/ai2d` | `test` | `playground/data/eval/ai2d` |
| MMStar | `Lin-Chen/MMStar` | `val` | `playground/data/eval/mmstar` |
| MathVista | `AI4Math/MathVista` | `testmini` | `playground/data/eval/mathvista` |
| RealWorldQA | `xai-org/RealworldQA` | `test` | `playground/data/eval/realworldqa` |
| ChartQA | `HuggingFaceM4/ChartQA` | `test` | `playground/data/eval/chartqa` |
| MMVP | `lmms-lab-eval/MMVP` | `train` | `playground/data/eval/mmvp` |

一次性准备全部新增数据集：

```bash
python scripts/download_sparsevlm_plus_datasets.py \
  --data-root playground/data/eval \
  --raw-data-root playground/data/eval/raw_datasets \
  --hf-endpoint https://hf-mirror.com
```

只准备单个或部分数据集：

```bash
python scripts/download_sparsevlm_plus_datasets.py \
  --datasets mmstar,mathvista \
  --data-root playground/data/eval \
  --raw-data-root playground/data/eval/raw_datasets \
  --hf-endpoint https://hf-mirror.com
```

每个转换后的目录包含：

```text
questions.jsonl   # LLaVA-style 记录：question_id, image, text
metadata.jsonl    # 答案和源数据字段信息，用于轻量本地打分
dataset_config.json
images/           # 导出的图片
answers/          # 评测输出目录
```

脚本还会在 `playground/data/eval/sparsevlm_plus_datasets_manifest.json` 写一份总 manifest，记录每个数据集的 HF 来源、split、`raw_dataset_dir`、`question_file`、`image_folder` 和样本数。服务器同步时可以直接同步整个 `playground/data/eval`，或者只同步这些新增数据集目录和 `raw_datasets`。

如果 Hugging Face 数据集 id 或 split 后续变化，可以不改代码，直接覆盖：

```bash
python scripts/download_sparsevlm_plus_datasets.py \
  --datasets mmvp \
  --hf-path <new_dataset_id> \
  --split <new_split_name> \
  --data-root playground/data/eval
```

如果某个数据集样本只有图片字段，没有题干字段，必须显式提供题干；脚本不会自动猜测问题文本：

```bash
python scripts/download_sparsevlm_plus_datasets.py \
  --datasets mmvp \
  --default-question "Answer the visual perception question for this benchmark image."
```

如果你只想看脚本会准备哪些数据，不实际下载：

```bash
python scripts/download_sparsevlm_plus_datasets.py --dry-run
```

脚本默认已经使用 `https://hf-mirror.com`。如果之后网络恢复，想改回 Hugging Face 官方默认端点，可以传空字符串：

```bash
python scripts/download_sparsevlm_plus_datasets.py --hf-endpoint ""
```

## 跑新增数据集

已经提供两类通用并行脚本：

```text
scripts/eval_diff/hf_jsonl_parallel.sh       # 使用 AutoProcessor/chat template 的 HF 多模态模型
scripts/eval_diff/native_jsonl_parallel.sh   # 本仓库 LLaVA-compatible 输入管线
```

同时也提供按 SparseVLM+ 主实验 backbone 组织的 suite 脚本：

```text
scripts/eval_diff/sparsevlm_plus/qwen25_vl.sh
scripts/eval_diff/sparsevlm_plus/llava_onevision.sh
scripts/eval_diff/sparsevlm_plus/convllava.sh
scripts/eval_diff/sparsevlm_plus/cambrian.sh
scripts/eval_diff/sparsevlm_plus/run_all.sh
```

这些 suite 默认读取 `playground/data/eval/<dataset>/questions.jsonl` 和 `playground/data/eval/<dataset>/images/`。也就是说，先用 `scripts/download_sparsevlm_plus_datasets.py` 把需要的数据集配置好，再运行对应 backbone 的脚本。

单独跑 Qwen2.5-VL：

```bash
MODEL_PATH=checkpoints/qwen2.5-vl-7b-instruct \
NUM_GPUS=4 \
bash scripts/eval_diff/sparsevlm_plus/qwen25_vl.sh
```

只跑一个等效保留 token 档位和一个数据集：

```bash
MODEL_PATH=checkpoints/qwen2.5-vl-7b-instruct \
KEEP_TOKENS="512" \
DATASETS="mmstar" \
NUM_GPUS=4 \
bash scripts/eval_diff/sparsevlm_plus/qwen25_vl.sh
```

每个 suite 脚本顶部都显式列出了可调参数，包括 `NUM_HIDDEN_LAYERS`、`FASTV_PRUNE_LAYERS`、`FASTV_SYS_LEN`、`FASTV_DIFF_LAMBDA_TT`、`FASTV_DIFF_STAGE2_LAYER_OFFSET`、`FASTV_DIFF_STAGE2_DIVERSITY_GAMMA`、`FASTV_ROPE_POSITIONS`、`MAX_NEW_TOKENS`、`TEMPERATURE`、`TOP_P` 和 `NUM_BEAMS`。其中 `KEEP_TOKENS` 表示当前实现逐层统计的平均保留 token 档位；suite 会从 `scripts/eval_diff/sparsevlm_plus/common.sh` 的显式表读取 N 阶段 `FASTV_PRUNE_SCHEDULE` 并传给 Python 入口。

例如手动覆盖 Qwen2.5-VL 的两阶段剪枝表和 diff 权重：

```bash
MODEL_PATH=checkpoints/qwen2.5-vl-7b-instruct \
DATASETS="mmstar" \
KEEP_TOKENS="512" \
FASTV_PRUNE_SCHEDULE="2:641,5:427" \
FASTV_DIFF_LAMBDA_TT=0.3 \
FASTV_DIFF_STAGE2_DIVERSITY_GAMMA=1.0 \
NUM_GPUS=4 \
bash scripts/eval_diff/sparsevlm_plus/qwen25_vl.sh
```

如果你的数据集不在默认 `playground/data/eval` 下，可以指定 `DATA_ROOT`：

```bash
DATA_ROOT=/data/eval \
MODEL_PATH=/data/checkpoints/qwen2.5-vl-7b-instruct \
bash scripts/eval_diff/sparsevlm_plus/qwen25_vl.sh
```

HF processor 模型使用通用 HF diff 入口：

```bash
python -m llava.eval.model_vqa_loader_hf_diff \
  --model-path checkpoints/qwen2.5-vl-7b-instruct \
  --question-file playground/data/eval/mmstar/questions.jsonl \
  --image-folder playground/data/eval/mmstar/images \
  --answers-file playground/data/eval/mmstar/answers/qwen25vl_diff_keep512.jsonl \
  --fastv-image-len 1296 \
  --fastv-r 0.6049383 \
  --temperature 0 \
  --max_new_tokens 128
```

多卡版本：

```bash
MODEL_PATH=checkpoints/qwen2.5-vl-7b-instruct \
FASTV_IMAGE_LEN=1296 \
FASTV_R=0.6049383 \
DATASET_DIR=playground/data/eval/mmstar \
NUM_GPUS=4 \
bash scripts/eval_diff/hf_jsonl_parallel.sh
```

本仓库 LLaVA-compatible checkpoint 使用旧入口：

```bash
python -m llava.eval.model_vqa_loader_diff \
  --model-path checkpoints/convllava-7b \
  --question-file playground/data/eval/realworldqa/questions.jsonl \
  --image-folder playground/data/eval/realworldqa/images \
  --answers-file playground/data/eval/realworldqa/answers/convllava_diff_keep192.jsonl \
  --conv-mode vicuna_v1 \
  --fastv-image-len 576 \
  --fastv-r 0.6666667 \
  --temperature 0 \
  --max_new_tokens 128
```

## 本地轻量打分

转换脚本会生成 `metadata.jsonl`。如果数据集样本中带答案，可以用轻量脚本做 exact match 和简单选项字母匹配：

```bash
python scripts/eval_sparsevlm_plus_jsonl.py \
  --answers-file playground/data/eval/mmstar/answers/qwen25vl_diff_keep512.jsonl \
  --metadata-file playground/data/eval/mmstar/metadata.jsonl \
  --metric-out playground/data/eval/mmstar/answers/qwen25vl_diff_keep512_metric.json
```

这个脚本只适合快速 sanity check。正式报告结果时，如果对应数据集有官方 evaluator 或 leaderboard，仍应使用官方评测方式。
