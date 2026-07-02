# SparseVLM+ Backbone and Dataset Setup

This repo now has FastV + diff presets for the four SparseVLM+ image-backbone experiments beyond the existing LLaVA-1.5 7B/13B runs.

## Backbones

Put model checkpoints under `checkpoints/` unless you intentionally load from Hugging Face by repo id.

| Backbone | Download source | Local path | Eval entry | Vision tokens | Paper keep settings | Scaled prune layers |
|---|---|---|---|---:|---|---|
| Qwen2.5-VL 7B | `Qwen/Qwen2.5-VL-7B-Instruct` | `checkpoints/qwen2.5-vl-7b-instruct` | HF processor | 1296 | 512, 384, 256 | 2, 7, 17 |
| LLaVA-OneVision 7B | `lmms-lab/llava-onevision-qwen2-7b-ov` | `checkpoints/llava-onevision-qwen2-7b-ov` | HF processor | 729 preset | 40%, 30%, 20% retained | 2, 7, 17 |
| ConvLLaVA 7B | official ConvLLaVA release, e.g. `alibaba/conv-llava` code and checkpoints | `checkpoints/convllava-7b` | HF/custom if packaged; otherwise official repo | 576 | 192, 128, 64 | 2, 8, 19 |
| Cambrian-1 13B | official Cambrian-1 release, e.g. `nyu-visionx/cambrian-13b` if using HF packaging | `checkpoints/cambrian-13b` | HF/custom if packaged; otherwise official repo | 576 | 192, 128, 64 | 3, 10, 24 |

The layer positions are scaled from the LLaVA-1.5 7B reference schedule `(2, 8, 19)` over 32 decoder layers:

```text
scaled_layer = round_half_up(reference_layer * new_num_layers / 32)
```

Each backbone has a separate preset file:

```text
llava/model/language_model/qwen25_vl_diff.py
llava/model/language_model/llava_onevision_diff.py
llava/model/language_model/convllava_diff.py
llava/model/language_model/cambrian_diff.py
```

The presets are picked automatically in `llava/model/builder_diff.py` when `MODEL_PATH` or the final path name contains the matching alias, such as `qwen2.5-vl`, `llava-onevision`, `convllava`, or `cambrian`.

For HF-packaged models that use `AutoProcessor` chat templates, use `llava.eval.model_vqa_loader_hf_diff` or the parallel wrapper `scripts/eval_diff/hf_jsonl_parallel.sh`. For native LLaVA-1.5 style checkpoints, keep using the existing `model_vqa_loader_diff.py` and task-specific scripts.

Example for a converted HF dataset:

```bash
MODEL_PATH=checkpoints/qwen2.5-vl-7b-instruct \
FASTV_IMAGE_LEN=1296 \
FASTV_R=0.6049383 \
DATASET_DIR=playground/data/eval/mmstar \
bash scripts/eval_diff/hf_jsonl_parallel.sh
```

For LLaVA-OneVision ratio settings:

```bash
# 40 percent of the 729-token preset
MODEL_PATH=checkpoints/llava-onevision-qwen2-7b-ov \
FASTV_IMAGE_LEN=729 \
FASTV_R=0.5994513 \
DATASET_DIR=playground/data/eval/ai2d \
bash scripts/eval_diff/hf_jsonl_parallel.sh
```

## Environment Notes

The base repo pins old LLaVA dependencies. The four new backbones usually need their own official code or a newer `transformers` version. Install the backbone-specific requirements in the same environment before running them.

Typical setup:

```bash
pip install -e ".[eval]"
pip install qwen-vl-utils
pip install "transformers>=4.49.0" accelerate datasets
```

For ConvLLaVA and Cambrian-1, follow the official model repo instructions if their checkpoints require custom `trust_remote_code` modules.

## Extra Datasets

SparseVLM+ uses these image datasets that are not part of the original LLaVA-1.5 `playground/data/eval` bundle:

| Dataset | Default source used by script | Default split | Output directory |
|---|---|---|---|
| AI2D | `lmms-lab/ai2d` | `test` | `playground/data/eval/ai2d` |
| MMStar | `Lin-Chen/MMStar` | `val` | `playground/data/eval/mmstar` |
| MathVista | `AI4Math/MathVista` | `testmini` | `playground/data/eval/mathvista` |
| RealWorldQA | `xai-org/RealworldQA` | `test` | `playground/data/eval/realworldqa` |
| ChartQA | `HuggingFaceM4/ChartQA` | `test` | `playground/data/eval/chartqa` |
| MMVP | `MMVP/MMVP` | `test` | `playground/data/eval/mmvp` |

Convert one dataset:

```bash
python scripts/prepare_sparsevlm_plus_datasets.py \
  --dataset mmstar \
  --cache-dir playground/data/eval/hf_cache
```

Convert all:

```bash
python scripts/prepare_sparsevlm_plus_datasets.py \
  --dataset all \
  --cache-dir playground/data/eval/hf_cache
```

Each converted dataset contains:

```text
questions.jsonl   # LLaVA-style records: question_id, image, text
metadata.jsonl    # answer and source metadata for local scoring scripts
images/           # exported images
```

Run lightweight local scoring against `metadata.jsonl`:

```bash
python scripts/eval_sparsevlm_plus_jsonl.py \
  --answers-file playground/data/eval/mmstar/answers/qwen25vl_diff_keep512.jsonl \
  --metadata-file playground/data/eval/mmstar/metadata.jsonl \
  --metric-out playground/data/eval/mmstar/answers/qwen25vl_diff_keep512_metric.json
```

This scorer performs exact text matching plus simple option-letter extraction. For leaderboard reporting, still use the official evaluator for each dataset when one is required.

Run an adapted dataset with the generic diff loader:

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

For native LLaVA-compatible checkpoints, use the old loader instead:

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

If a Hugging Face dataset id or split changes, override it without editing code:

```bash
python scripts/prepare_sparsevlm_plus_datasets.py \
  --dataset mmvp \
  --hf-path <new_dataset_id> \
  --split <new_split_name> \
  --out-dir playground/data/eval/mmvp
```

If a dataset row contains only an image and no question field, provide a fallback prompt:

```bash
python scripts/prepare_sparsevlm_plus_datasets.py \
  --dataset mmvp \
  --default-question "Answer the visual perception question for this benchmark image."
```
