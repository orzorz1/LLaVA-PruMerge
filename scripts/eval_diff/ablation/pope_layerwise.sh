#!/usr/bin/env bash

set -euo pipefail

LAUNCH_DIR="$(pwd)"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export DISABLE_PRUMERGE=1
export TQDM_DISABLE="${TQDM_DISABLE:-0}"

MODEL_PATH="${MODEL_PATH:-/home/pangu/lhx/LLaVA-PruMerge/data/models/llava-v1.5-7b}"
MODEL_BASE="${MODEL_BASE:-}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-1.0}"
MAX_SAMPLES="${MAX_SAMPLES:-50}"
LAYERWISE_VIDEO_FPS="${LAYERWISE_VIDEO_FPS:-1.0}"
LAYERWISE_FRAME_SIZE="${LAYERWISE_FRAME_SIZE:-448}"
LAYERWISE_JPEG_QUALITY="${LAYERWISE_JPEG_QUALITY:-82}"
LAYERWISE_VIDEO_QUALITY="${LAYERWISE_VIDEO_QUALITY:-5}"
LAYERWISE_CHART_DPI="${LAYERWISE_CHART_DPI:-110}"

OUT_DIR="${OUT_DIR:-$LAUNCH_DIR/output/ablation/layerwise_pope_n${MAX_SAMPLES}}"
ANALYSIS_DIR="${ANALYSIS_DIR:-$OUT_DIR}"
ANSWERS_FILE="${ANSWERS_FILE:-$OUT_DIR/answers.jsonl}"

mkdir -p "$OUT_DIR"

echo "[layerwise-pope] model=${MODEL_PATH}"
echo "[layerwise-pope] max_samples=${MAX_SAMPLES} (unique images)"
echo "[layerwise-pope] frame_size=${LAYERWISE_FRAME_SIZE} jpeg_q=${LAYERWISE_JPEG_QUALITY}"
echo "[layerwise-pope] output=${OUT_DIR}"

CMD=(
  python "$ROOT/llava/eval/model_vqa_loader_diff_layerwise.py"
  --model-path "$MODEL_PATH"
  --image-folder ./playground/data/eval/pope/val2014
  --question-file ./playground/data/eval/pope/llava_pope_test.jsonl
  --answers-file "$ANSWERS_FILE"
  --conv-mode vicuna_v1
  --temperature 0
  --fastv-sys-len "$FASTV_SYS_LEN"
  --fastv-image-len "$FASTV_IMAGE_LEN"
  --fastv-diff-lambda-tt "$FASTV_DIFF_LAMBDA_TT"
  --max-samples "$MAX_SAMPLES"
  --layerwise-output-dir "$ANALYSIS_DIR"
  --layerwise-video-fps "$LAYERWISE_VIDEO_FPS"
  --layerwise-frame-size "$LAYERWISE_FRAME_SIZE"
  --layerwise-jpeg-quality "$LAYERWISE_JPEG_QUALITY"
  --layerwise-video-quality "$LAYERWISE_VIDEO_QUALITY"
  --layerwise-chart-dpi "$LAYERWISE_CHART_DPI"
)

if [[ -n "$MODEL_BASE" ]]; then
  CMD+=(--model-base "$MODEL_BASE")
fi

CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "${CMD[@]}"

python "$ROOT/llava/eval/eval_pope.py" \
  --annotation-dir ./playground/data/eval/pope/coco \
  --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
  --result-file "$ANSWERS_FILE" | tee "$OUT_DIR/pope_metric.txt"

echo "[layerwise-pope] json: ${OUT_DIR}/layerwise_records.json"
echo "[layerwise-pope] answers: ${ANSWERS_FILE}"
echo "[layerwise-pope] per-sample outputs under: ${OUT_DIR}/samples/q<question_id>/"
