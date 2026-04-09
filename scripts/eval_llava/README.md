# 原始 LLaVA 评测脚本（无 FastV / 无双差分）

本目录用于 **官方 `llava.eval.model_vqa_loader`** + `load_pretrained_model` 的基线评测（与 `scripts/eval_fastv`、`scripts/eval_diff` 中的魔改版入口区分）。

- **单机 TextVQA**：`textvqa.sh`
- **多卡 TextVQA**：`textvqa_parallel.sh`

默认 **`export DISABLE_PRUMERGE=1`**，使用完整 576 视觉 token（与现有 `textvqa_parallel.sh` 一致）。合并结果默认文件名含 **`original`**，便于与 FastV / diff 实验区分。

## 其他数据集多卡并行

**VQA jsonl 类**（`model_vqa_loader`）：公共变量 **`NUM_GPUS`**、**`GPU_IDS`**、**`MODEL_PATH`**、**`MODEL_BASE`**、**`DISABLE_PRUMERGE`**、**`MERGED_JSONL`**、**`PART_DIR`**。

| 脚本 | 入口模块 | 合并后 |
|------|-----------|--------|
| `vqav2_parallel.sh` | `model_vqa_loader` | `convert_vqav2_for_submission.py` |
| `gqa_parallel.sh` | `model_vqa_loader` | `convert_gqa_for_eval.py` + GQA `eval.py` |
| `vizwiz_parallel.sh` | `model_vqa_loader` | `convert_vizwiz_for_submission.py` |
| `pope_parallel.sh` | `model_vqa_loader` | `eval_pope.py` |
| `mme_parallel.sh` | `model_vqa_loader` | `convert_answer_to_mme.py` + `calculation.py` |
| `seed_parallel.sh` | `model_vqa_loader` | `convert_seed_for_submission.py` |
| `mmvet_parallel.sh` | `model_vqa_loader` | `convert_mmvet_for_eval.py` |
| `llavabench_parallel.sh` | `model_vqa_loader` | `eval_gpt_review_bench.py` + `summarize_gpt_review.py` |

**其它**（与 `scripts/v1_5/eval` 对齐）：

| 脚本 | 入口模块 | 说明 |
|------|-----------|------|
| `mmbench_parallel.sh` | `model_vqa_mmbench` | **`SPLIT`**、**`MODEL_SIZE`**、`convert_mmbench_for_submission.py` |
| `mmbench_cn_parallel.sh` | `model_vqa_mmbench`（`--lang cn`） | 数据在 `mmbench_cn/`，**`EXPERIMENT`** |
| `sqa_parallel.sh` | `model_vqa_science` | **`ANS_NAME`**，`eval_science_qa.py` |
| `efficient_sqa_parallel.sh` | `model_vqa_science_efficient`（4bit） | 仅本目录；无 FastV/diff 对应脚本 |
| `qbench_parallel.sh` | `model_vqa_qbench` | 参数 **`dev`\|`test`**：`bash qbench_parallel.sh dev` |
| `qbench_zh_parallel.sh` | `model_vqa_qbench`（`--lang zh`） | 同上 |

数据路径与 `docs/Evaluation.md`、`scripts/v1_5/eval/*.sh` 一致；跑前需自备 `playground/data/eval/` 下各任务数据。
