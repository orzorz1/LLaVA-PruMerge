# SparseVLM+ 新 Backbone 实验脚本

这里的脚本用于跑 SparseVLM+ 主实验里除 LLaVA-1.5 7B/13B 之外的四个 backbone。

## 脚本列表

```text
qwen25_vl.sh          # Qwen2.5-VL 7B: GQA/POPE/MMStar/AI2D/MathVista, keep 512/384/256
llava_onevision.sh    # LLaVA-OneVision 7B: GQA/MME/MMStar/AI2D/SEED, keep 292/219/146
llava_16.sh           # LLaVA-1.6 34B: POPE/SEED/TextVQA/GQA, keep 384/256/128（论文 Table 3）
convllava.sh          # ConvLLaVA 7B: RealWorldQA/SEED/TextVQA/MMMU, keep 192/128/64
cambrian.sh           # Cambrian-1 13B: MMBench/MathVista/ChartQA/MMVP, keep 192/128/64
run_all.sh            # 顺序运行上面几组（SUITES 变量控制，如 SUITES=llava_16）
```

LLaVA-1.6 34B 使用 Transformers-native 的 `llava-hf/llava-v1.6-34b-hf` checkpoint 走 HF runner。
原始 `liuhaotian/llava-v1.6-34b`（`model_type=llava`/`llava_llama`）会被 builder 和 suite 拒绝。
builder 默认把 `image_grid_pinpoints` 固定为 `[[336,336]]`，令原始视觉 token 数与论文的 1176
对齐（576 base + 24x25 tile）；非正方形图片经 AnyRes unpad 后 token 略少，剪枝表按
`n_img/1176` 比例缩放。想保留 checkpoint 的动态网格时设 `LLAVA16_IMAGE_GRID_PINPOINTS=default`。
34B bf16 权重约 68GB，单 worker 需要 80G 显存；显存不足时用
`NUM_GPUS=1 GPU_IDS="0+1" DEVICE_MAP=auto` 把一个 worker 切到多张卡。

`run_all.sh` 和每个 suite 都是容错执行：某个 `dataset × keep` 组合失败后会继续跑后续组合，某个 backbone suite 失败后也会继续跑后续 suite。脚本结束时会汇总失败项；只要存在失败项，最终退出码仍为非零，便于调度系统识别。

默认输出按 backbone 分层保存：

```text
work_dirs/sparsevlm_plus/<backbone>/<dataset>/<experiment>/
  answers.jsonl
  parts/part_*.jsonl
  logs/part_*.log
```

例如：

```text
work_dirs/sparsevlm_plus/qwen25_vl/mmstar/qwen25vl_diff_mmstar_keep512/
```

## 前置条件

这些脚本默认读取：

```text
playground/data/eval/<dataset>/questions.jsonl
playground/data/eval/<dataset>/images/
```

先用仓库根目录下的转换脚本准备数据：

```bash
python scripts/download_sparsevlm_plus_datasets.py \
  --data-root playground/data/eval \
  --raw-data-root playground/data/eval/raw_datasets \
  --hf-endpoint https://hf-mirror.com
```

这个脚本会准备 AI2D、MMStar、MathVista、RealWorldQA、ChartQA、MMVP，并在每个目录写入 `questions.jsonl`、`metadata.jsonl`、`dataset_config.json`、`images/` 和 `answers/`。只准备部分数据集时可以用：

```bash
python scripts/download_sparsevlm_plus_datasets.py \
  --datasets mmstar,mathvista \
  --data-root playground/data/eval \
  --raw-data-root playground/data/eval/raw_datasets \
  --hf-endpoint https://hf-mirror.com
```

原始 LLaVA 已有格式的数据集如果没有 `questions.jsonl`，当前通用 runner 会自动识别以下旧路径：

```text
gqa       -> playground/data/eval/gqa/llava_gqa_testdev_balanced.jsonl
pope      -> playground/data/eval/pope/llava_pope_test.jsonl
mme       -> playground/data/eval/MME/llava_mme.jsonl
seed      -> playground/data/eval/seed_bench/llava-seed-bench.jsonl
textvqa   -> playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl
```

SEED 使用完整 `llava-seed-bench.jsonl`（image + video），不要过滤 video。video 题对应中间帧目录 `playground/data/eval/seed_bench/SEED-Bench-video-image/`（见 `docs/Evaluation.md` 与 `extract_video_frames.py`）；若该目录为空，runner 会直接报错而不是静默丢题。

`mmmu` 不走 `questions.jsonl + images/` 通用入口；suite 遇到 `DATASETS` 中包含 `mmmu` 时会自动切换到 `scripts/eval_diff/mmmu_parallel.sh`，但输出仍然放在同一个 backbone/dataset/experiment 目录下。

## 常用运行方式

跑 Qwen2.5-VL 的 MMStar 单项：

```bash
MODEL_PATH=checkpoints/qwen2.5-vl-7b-instruct \
DATASETS="mmstar" \
KEEP_TOKENS="512" \
NUM_GPUS=4 \
bash scripts/eval_diff/sparsevlm_plus/qwen25_vl.sh
```

数据和权重放在服务器 `/data` 下时：

```bash
DATA_ROOT=/data/eval \
MODEL_PATH=/data/checkpoints/qwen2.5-vl-7b-instruct \
NUM_GPUS=4 \
bash scripts/eval_diff/sparsevlm_plus/qwen25_vl.sh
```

Qwen2.5-VL 和 `llava-hf/llava-onevision-qwen2-7b-ov-hf` 默认按 Hugging Face `AutoProcessor` 输入格式走 `hf_jsonl_parallel.sh`。ConvLLaVA 与 Cambrian-1 默认走 `native_jsonl_parallel.sh`：二者都是 LLaVA-style 对话模板，没有可用的 HF `chat_template`。Cambrian 还会加载 4 个 vision tower 的 processor 列表，并在 generate 时传入 `image_sizes`。`lmms-lab/llava-onevision-qwen2-7b-ov` 是原始 LLaVA-NeXT `llava_qwen` 格式，当前 HF runner 会直接拒绝它，避免错误架构加载后产生随机初始化结果。

ConvLLaVA 1536 checkpoint 还会引用 `ConvLLaVA/ConvLLaVA-ConvNeXt-1536` 作为 vision tower。离线运行时先把它下载到 `checkpoints/convllava-convnext-1536`；当前 builder 会自动优先使用这个本地目录。

运行时控制台只保留简要进度。每个实验的完整 stdout/stderr 都写入自己的 `run.log`，每张 GPU worker 的原始日志写入同目录的 `logs/part_*.log`，最终答案文件写入 `answers.jsonl`。

默认目录结构如下：

```text
work_dirs/sparsevlm_plus/<backbone>/<dataset>/<experiment>/
  run.log             # 本次实验的完整运行日志和最终结果摘要
  answers.jsonl       # 合并后的最终输出
  metric.txt          # 本地评测输出；会同步追加到 run.log
  metric.json         # 转换类数据集的结构化指标（如有）
  parts/part_*.jsonl  # 每张卡的分片输出
  logs/part_*.log     # 每张卡的原始 worker 日志
```

MMMU 的最终输出文件名不同：

```text
work_dirs/sparsevlm_plus/<backbone>/mmmu/<experiment>/
  run.log
  predictions.json
  raw_responses.jsonl
  metric.txt
  metric.json
  parts/
```

普通 jsonl 数据集推理完成后会自动调用 `scripts/eval_diff/sparsevlm_plus/eval_result.sh`。其中：

```text
gqa       -> convert_gqa_for_eval.py + scripts/gqa_eval/run_eval.sh
pope      -> llava/eval/eval_pope.py
mme       -> MME convert_answer_to_mme.py + calculation.py
seed      -> scripts/convert_seed_for_submission.py
textvqa   -> llava.eval.eval_textvqa
mmbench   -> convert_mmbench_for_submission.py + scripts/eval_mmbench_local.py（TSV 有 answer 时）
ai2d/chartqa/mmstar/mmvp/realworldqa -> scripts/eval_sparsevlm_plus_jsonl.py
mathvista -> scripts/eval_mathvista_official.py（官方对齐 pipeline，见下）
mmmu      -> scripts/eval_diff/mmmu_parallel.sh 自带评测
```

`ai2d`/`mmvp`/`chartqa` 三个数据集经过官方对齐核查后做了如下修正：

- **AI2D**：官方数据集的 `answer` 字段是选项在 `options` 列表中的整数索引（而不是字母本身）。`scripts/prepare_sparsevlm_plus_datasets.py` 现在会把索引转换成字母（如 `answer=2` -> `"C"`）再写入 `metadata.jsonl`，与模型被要求输出的选项字母对齐。**旧的 `playground/data/eval/ai2d/metadata.jsonl` 是用索引数字当 ground truth 生成的，必须重新跑 `download_sparsevlm_plus_datasets.py` 才能生效**（已跑过的推理结果 `answers.jsonl` 不受影响，可以复用，只需重新生成 metadata 再重新评测）。
- **MMVP**：官方 HF 上的 `MMVP/MMVP` 是 **imagefolder-only**（只有 `image`，没有 `Question`/`Options`），会生成全相同的 fallback prompt。现已改为 `lmms-lab-eval/MMVP`（带标注 + 两处 GT 修正）。**必须 `--force-download` 重下并重新推理**。选项字段是 `Options`（字符串 `"(a) foo (b) bar"`），正确答案是 `Correct Answer`（`"(a)"`/`"(b)"`），会解析成 "A. foo\nB. bar" 并写入字母 GT。
  评测时主指标使用 MMVP 官方/论文口径的 paired accuracy：300 个问题按相邻两题组成 150 个 pair，只有同一 pair 的两题都答对才计为正确；`metric.json` 中额外保留 `single_question_accuracy` 作为辅助诊断。
- **ChartQA**：官方标准是 Relaxed Accuracy（数值型答案容忍 5% 相对误差，非数值答案精确匹配忽略大小写），而不是严格字符串匹配。`scripts/eval_sparsevlm_plus_jsonl.py` 新增 `--dataset-name` 参数，`eval_result.sh` 会自动传入数据集名；当值为 `chartqa` 时走 relaxed accuracy 判定，其余数据集判定逻辑不变。**只是评测脚本变了，`questions.jsonl`/`metadata.jsonl` 不受影响，已有的 `answers.jsonl` 可以直接用新代码重新评测，无需重跑推理或重新下载数据。**

MathVista 走官方对齐的评测：prompt 直接用数据集自带的官方 `query` 字段（含 `Hint:`），评测复刻官方 `extract_answer` + `normalize_extracted_answer` + `safe_equal`。其中答案抽取的兜底步骤会调用 OpenAI，因此运行 mathvista 评测前需要设置环境变量：

```text
OPENAI_API_KEY    必填；未设置时评测脚本直接报错退出
OPENAI_BASE_URL   可选；指向自建/国内代理时填写
OPENAI_MODEL      可选；默认 gpt-4o-mini
```

推荐用仓库根目录的 `.env` 管理这些变量（`.env` 已被 gitignore，不会提交）：

```bash
cp .env.example .env    # 然后填入你的 OPENAI_API_KEY 等
```

`eval_result.sh` 运行时会自动加载根目录 `.env`；已经在环境里设置的变量优先级更高（`.env` 不会覆盖它们）。可用 `ENV_FILE=/path/to/other.env` 指定其它文件。手动直接跑 `scripts/eval_mathvista_official.py` 时不会自动加载 `.env`，需自己 `export` 或 `set -a; source .env; set +a`。

如果推理已经跑完，只想给已有结果补跑评测，可以手动执行：

```bash
DATASET_NAME=gqa \
ANSWERS_FILE=work_dirs/sparsevlm_plus/qwen25_vl/gqa/qwen25vl_diff_gqa_keep512/answers.jsonl \
OUTPUT_DIR=work_dirs/sparsevlm_plus/qwen25_vl/gqa/qwen25vl_diff_gqa_keep512 \
DATA_ROOT=playground/data/eval \
EXPERIMENT=qwen25vl_diff_gqa_keep512 \
bash scripts/eval_diff/sparsevlm_plus/eval_result.sh \
  >> work_dirs/sparsevlm_plus/qwen25_vl/gqa/qwen25vl_diff_gqa_keep512/run.log 2>&1
```

例如 Qwen2.5-VL 的 `mmstar keep512` 会输出到：

```text
work_dirs/sparsevlm_plus/qwen25_vl/mmstar/qwen25vl_diff_mmstar_keep512/
```

## 关键参数

四个 suite 脚本都会显式下发这些参数：

```text
MODEL_PATH                    模型路径
MODEL_BASE                    LoRA/base 模型路径，可空
DATA_ROOT                     数据集根目录，默认 playground/data/eval
DATASETS                      本次要跑的数据集列表
OUTPUT_ROOT                   输出根目录，默认 work_dirs/sparsevlm_plus
BACKBONE_NAME                 输出目录中的 backbone 名称，suite 内已有默认值
KEEP_TOKENS                   本次要跑的等效保留 token 档位，例如 256/384/512
FASTV_IMAGE_LEN               原始视觉 token 数
NUM_HIDDEN_LAYERS             文本 decoder 层数，仅作配置记录
FASTV_PRUNE_LAYERS            N 阶段剪枝层，例如 2,5 或 2,5,9,13；suite 默认以显式 schedule 为准
FASTV_PRUNE_SCHEDULE          显式 N 阶段剪枝表，例如 2:420,5:300 或 2:700,5:500,9:350,13:200
FASTV_K                       兼容旧 FastV 参数；使用显式 schedule 时主要保留作记录
FASTV_SYS_LEN                 图像 token 前的文本/system token 长度
FASTV_DIFF_LAMBDA_TT          diff 打分中 token-token 项权重
FASTV_DIFF_STAGE2_LAYER_OFFSET 第二阶段候选层偏移
FASTV_DIFF_STAGE2_DIVERSITY_GAMMA MMR 去冗余强度
FASTV_ROPE_POSITIONS          absolute 或 relative
FASTV_ROPE_TABLE_LEN          RoPE 表长度下限
MAX_NEW_TOKENS                最大生成长度
TEMPERATURE                   采样温度，默认 0
TOP_P                         top-p，可空
NUM_BEAMS                     beam 数，默认 1
NUM_GPUS / GPU_IDS            多卡切分
```

日志里会记录显式 schedule，例如：

```text
[suite] running dataset=mmstar keep=512 schedule=2:641,5:427
[config] FASTV_R=0.6049382716
[config] FASTV_PRUNE_SCHEDULE=2:641,5:427
```

这里目录名中的 `keep512` 表示 SparseVLM 平均保留 token 档位。`FASTV_R` 也按这个档位计算，因此 Qwen2.5-VL 的 `keep256` 会显示约 `1 - 256 / 1296 = 0.802469`，不会再使用最终阶段 token 数去计算。

例如，手动改 Cambrian 的完整三阶段剪枝表和 diff 权重：

```bash
MODEL_PATH=/data/checkpoints/cambrian-13b \
DATASETS="chartqa mmvp" \
KEEP_TOKENS="128" \
FASTV_PRUNE_SCHEDULE="2:253,8:108,19:60" \
FASTV_DIFF_LAMBDA_TT=0.3 \
FASTV_DIFF_STAGE2_DIVERSITY_GAMMA=1.0 \
NUM_GPUS=4 \
bash scripts/eval_diff/sparsevlm_plus/cambrian.sh
```
