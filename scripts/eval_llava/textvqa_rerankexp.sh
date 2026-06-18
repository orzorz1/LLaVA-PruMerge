#!/usr/bin/env bash

set -euo pipefail

LAUNCH_DIR="$(pwd)"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export DISABLE_PRUMERGE=1
export TQDM_DISABLE="${TQDM_DISABLE:-1}"

MODEL_PATH="/home/pangu/lhx/LLaVA-PruMerge/data/models/llava-v1.5-7b"
MODEL_BASE="${MODEL_BASE:-}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

FASTV_K="${FASTV_K:-2}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
KEEP_TOKENS="${KEEP_TOKENS:-64}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-1.0}"
FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
RERANKEXP_JACCARD_M="${RERANKEXP_JACCARD_M:-}"
RERANKEXP_PLOT_QUESTION_ID="${RERANKEXP_PLOT_QUESTION_ID:-}"
RERANKEXP_SAVE_EVERY="${RERANKEXP_SAVE_EVERY:-50}"

OUT_DIR="${OUT_DIR:-$LAUNCH_DIR/output/llava_rerankexp_textvqa_keep${KEEP_TOKENS}}"
ANALYSIS_DIR="${ANALYSIS_DIR:-$OUT_DIR/analysis}"

mkdir -p "$OUT_DIR" "$ANALYSIS_DIR"

echo "[llava-rerankexp] model=${MODEL_PATH}"
echo "[llava-rerankexp] keep_tokens=${KEEP_TOKENS}"
echo "[llava-rerankexp] output=${OUT_DIR}"

CMD=(
  python "$ROOT/llava/eval/model_vqa_loader_llava_rerankexp.py"
  --model-path "$MODEL_PATH"
  --image-folder ./playground/data/eval/textvqa/train_images
  --question-file ./playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl
  --conv-mode vicuna_v1
  --fastv-k "$FASTV_K"
  --fastv-image-len "$FASTV_IMAGE_LEN"
  --fastv-sys-len "$FASTV_SYS_LEN"
  --fastv-diff-lambda-tt "$FASTV_DIFF_LAMBDA_TT"
  --fastv-diff-stage2-layer-offset "$FASTV_DIFF_STAGE2_LAYER_OFFSET"
  --keep-tokens "$KEEP_TOKENS"
  --rerankexp-output-dir "$ANALYSIS_DIR"
  --rerankexp-save-every "$RERANKEXP_SAVE_EVERY"
)

if [[ -n "$MODEL_BASE" ]]; then
  CMD+=(--model-base "$MODEL_BASE")
fi
if [[ -n "$MAX_SAMPLES" ]]; then
  CMD+=(--max-samples "$MAX_SAMPLES")
fi
if [[ -n "$RERANKEXP_JACCARD_M" ]]; then
  CMD+=(--rerankexp-jaccard-m "$RERANKEXP_JACCARD_M")
fi
if [[ -n "$RERANKEXP_PLOT_QUESTION_ID" ]]; then
  CMD+=(--rerankexp-plot-question-id "$RERANKEXP_PLOT_QUESTION_ID")
fi

CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "${CMD[@]}"

echo "[llava-rerankexp] analysis: ${ANALYSIS_DIR}"
