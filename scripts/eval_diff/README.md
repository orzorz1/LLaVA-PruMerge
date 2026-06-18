# FastV + diff 评测脚本

与 [`scripts/eval_fastv`](../eval_fastv/README.md) **平行**：独立 `builder` / `llava_llama` / `llama_model` / 评测入口，**不修改**原版 `builder.py`、`model_vqa_loader.py`。

## 与 eval_fastv 的差异

| 项目 | eval_fastv | eval_diff |
|------|-------------|-----------|
| 视觉 token 排名 | 最后一 token 对图像注意力 | 双差分（question-token + token-token ATE），见 `llava/model/language_model/fastv_diff.py` |
| Builder | `builder_fastv.load_pretrained_model_fastv` | `builder_diff.load_pretrained_model_diff` |
| 推理入口 | `llava.eval.model_vqa_loader_fastv` | `llava.eval.model_vqa_loader_diff` |
| LLaMA 骨干 | `LlamaModelFastV` | `LlamaModelFastVDiff` |

新增/对照文件：

| 路径 | 说明 |
|------|------|
| `llava/model/language_model/fastv_diff.py` | 差分打分与 `fastv_image_topk_indices` |
| `llava/model/language_model/llama_model_diff.py` | `LlamaModelFastVDiff` + `configure_llama_fastv_diff` |
| `llava/model/language_model/llava_llama_diff.py` | `LlavaLlamaForCausalLMFastVDiff` |
| `llava/model/builder_diff.py` | `load_pretrained_model_diff` |
| `llava/eval/model_vqa_loader_diff.py` | TextVQA 等评测 CLI |

## TextVQA 单机

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_diff/textvqa.sh
```

- 结果默认：`playground/data/eval/textvqa/answers/llava-v1.5-7b-fastv-diff.jsonl`
- 环境变量 **`FASTV_DIFF_LAMBDA_TT`**：token-token 项权重（默认 1.0，与 `textvqa.sh` 内一致）

## TextVQA 多卡并行

```bash
NUM_GPUS=4 bash scripts/eval_diff/textvqa_parallel.sh
```

- **`MERGED_JSONL`**、**`PART_DIR`**、**`NUM_GPUS`**、**`MODEL_PATH`** 与 `eval_fastv` 用法相同
- **`FASTV_DIFF_LAMBDA_TT`**：各 worker 共用

## 其他数据集多卡并行（`model_vqa_loader_diff`）

结构均与 `textvqa_parallel.sh` 一致：`NUM_GPUS`、`GPU_IDS`、`MODEL_PATH`、可选 **`MODEL_BASE`**（LoRA 时）、剪枝相关 **`FASTV_K`** / **`FASTV_R`** / **`FASTV_SYS_LEN`** / **`FASTV_IMAGE_LEN`** / **`FASTV_DIFF_*`**；合并 jsonl 后接各任务原有 `scripts/` 或 `llava/eval/` 后处理。

| 脚本 | 说明 |
|------|------|
| `vqav2_parallel.sh` | 合并 → `convert_vqav2_for_submission.py`；可选 **`SPLIT`**、**`CKPT`**（与 `answers_upload` 目录一致） |
| `gqa_parallel.sh` | 合并 → `convert_gqa_for_eval.py` → `gqa/data/eval/eval.py`；需已配置 GQA 数据与 gist 版 `eval.py`（见 `docs/Evaluation.md`） |
| `vizwiz_parallel.sh` | 合并 → `convert_vizwiz_for_submission.py` → 本地 `eval_vqa.py`（需 `VQA_test.json`）；可选 **`UPLOAD_JSON`** |
| `pope_parallel.sh` | 合并 → `eval_pope.py` |
| `mme_parallel.sh` | 合并 → `MME/convert_answer_to_mme.py` → `eval_tool/calculation.py`；**`EXPERIMENT`** 决定 `answers/<name>.jsonl` 与结果目录名 |
| `seed_parallel.sh` | 合并 → `convert_seed_for_submission.py`；**`CKPT`** 用于子目录与上传文件名 |
| `mmvet_parallel.sh` | 合并 → `convert_mmvet_for_eval.py`；默认 **`MAX_NEW_TOKENS=1024`** |
| `llavabench_parallel.sh` | 合并 → `eval_gpt_review_bench.py` → `summarize_gpt_review.py`；**`ANSWER_NAME`** 控制输出路径 |

**MMBench / MMBench-CN / ScienceQA / Q-Bench**：已提供 **`model_vqa_mmbench_diff`**、**`model_vqa_science_diff`**、**`model_vqa_qbench_diff`** 与并行 shell：`mmbench_parallel.sh`、`mmbench_cn_parallel.sh`、`sqa_parallel.sh`、`qbench_parallel.sh`、`qbench_zh_parallel.sh`。

## CLI 额外参数（`model_vqa_loader_diff`）

- **`--no-fastv-diff`**：关闭双差分，与 `eval_fastv` 的排名方式一致（仍走 `LlamaModelFastVDiff` 与同一套剪枝流程）
- **`--fastv-diff-lambda-tt`**：默认 `1.0`

其余 `--fastv-k` / `--fastv-r` / `--fastv-sys-len` / `--fastv-image-len` / RoPE 相关说明见 [`eval_fastv/README.md`](../eval_fastv/README.md)。

## 注意

- 同样需要 **`generate(..., use_cache=False)`**（脚本已设置）
- PruMerge 576 token：可 `export DISABLE_PRUMERGE=1`，与 eval_fastv 一致
