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

SPLIT="${SPLIT:-llava_vqav2_mscoco_test-dev2015}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-1.0}"
MAX_SAMPLES="${MAX_SAMPLES:-50}"
LAYERWISE_VIDEO_FPS="${LAYERWISE_VIDEO_FPS:-1.0}"
LAYERWISE_FRAME_SIZE="${LAYERWISE_FRAME_SIZE:-448}"
LAYERWISE_JPEG_QUALITY="${LAYERWISE_JPEG_QUALITY:-82}"
LAYERWISE_VIDEO_QUALITY="${LAYERWISE_VIDEO_QUALITY:-5}"
LAYERWISE_CHART_DPI="${LAYERWISE_CHART_DPI:-110}"

OUT_DIR="${OUT_DIR:-$LAUNCH_DIR/output/ablation/layerwise_vqav2_n${MAX_SAMPLES}}"
ANALYSIS_DIR="${ANALYSIS_DIR:-$OUT_DIR}"
ANSWERS_FILE="${ANSWERS_FILE:-$OUT_DIR/answers.jsonl}"
QUESTION_FILE="./playground/data/eval/vqav2/${SPLIT}.jsonl"

mkdir -p "$OUT_DIR"

echo "[layerwise-vqav2] model=${MODEL_PATH}"
echo "[layerwise-vqav2] split=${SPLIT}"
echo "[layerwise-vqav2] max_samples=${MAX_SAMPLES} (unique images)"
echo "[layerwise-vqav2] frame_size=${LAYERWISE_FRAME_SIZE} jpeg_q=${LAYERWISE_JPEG_QUALITY}"
echo "[layerwise-vqav2] output=${OUT_DIR}"

CMD=(
  python "$ROOT/llava/eval/model_vqa_loader_diff_layerwise.py"
  --model-path "$MODEL_PATH"
  --image-folder ./playground/data/eval/vqav2/test2015
  --question-file "$QUESTION_FILE"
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

echo "[layerwise-vqav2] json: ${OUT_DIR}/layerwise_records.json"
echo "[layerwise-vqav2] answers: ${ANSWERS_FILE}"
echo "[layerwise-vqav2] per-sample outputs under: ${OUT_DIR}/samples/q<question_id>/"
echo "  - layerwise_top64.mp4 / layerwise_top128.mp4 / layerwise_heatmap.mp4"
echo "  - layerwise_summary.jpg / layerwise_preview_layer32_top64.jpg"
