#!/usr/bin/env bash
# Generic multi-GPU eval for SparseVLM+ extra datasets converted to LLaVA jsonl.
#
# Required:
#   DATASET_DIR=playground/data/eval/mmstar MODEL_PATH=checkpoints/qwen2.5-vl-7b-instruct bash scripts/eval_diff/hf_jsonl_parallel.sh

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

NUM_GPUS="${NUM_GPUS:-4}"
GPU_IDS="${GPU_IDS:-}"
MODEL_PATH="${MODEL_PATH:?MODEL_PATH is required}"
MODEL_BASE="${MODEL_BASE:-}"
DATASET_DIR="${DATASET_DIR:?DATASET_DIR is required}"
QUESTION_FILE="${QUESTION_FILE:-${DATASET_DIR}/questions.jsonl}"
IMAGE_FOLDER="${IMAGE_FOLDER:-${DATASET_DIR}/images}"
EXPERIMENT="${EXPERIMENT:-$(basename "$MODEL_PATH")-fastv-diff}"
MERGED_JSONL="${MERGED_JSONL:-${DATASET_DIR}/answers/${EXPERIMENT}.jsonl}"
PART_DIR="${PART_DIR:-${DATASET_DIR}/answers/_${EXPERIMENT}_parts}"

FASTV_K="${FASTV_K:-2}"
FASTV_R="${FASTV_R:-0.5}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-1.0}"
STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-0.20}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-absolute}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-1000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"

mkdir -p "$(dirname "$MERGED_JSONL")" "$PART_DIR"
rm -f "$PART_DIR"/part_*.jsonl "$MERGED_JSONL"

pids=()
_parallel_kill_workers() {
  local p
  for p in "${pids[@]:-}"; do
    if kill -0 "$p" 2>/dev/null; then kill -TERM "$p" 2>/dev/null || true; fi
  done
  for p in "${pids[@]:-}"; do wait "$p" 2>/dev/null || true; done
}
trap '_parallel_kill_workers; echo "[parallel] SIGINT"; exit 130' INT
trap '_parallel_kill_workers; exit 143' TERM

if [[ -n "$GPU_IDS" ]]; then
  IFS=',' read -ra _GPU_ARR <<< "$GPU_IDS"
  if [[ ${#_GPU_ARR[@]} -ne "$NUM_GPUS" ]]; then
    echo "[parallel] GPU_IDS must contain ${NUM_GPUS} ids" >&2
    exit 1
  fi
fi

_mb=()
[[ -n "$MODEL_BASE" ]] && _mb=(--model-base "$MODEL_BASE")

for i in $(seq 0 $((NUM_GPUS - 1))); do
  if [[ -n "$GPU_IDS" ]]; then
    export CUDA_VISIBLE_DEVICES="${_GPU_ARR[$i]// /}"
  else
    export CUDA_VISIBLE_DEVICES=$i
  fi
  echo "[parallel] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} chunk ${i}/${NUM_GPUS}"
  python -m llava.eval.model_vqa_loader_hf_diff \
    "${_mb[@]}" \
    --model-path "$MODEL_PATH" \
    --question-file "$QUESTION_FILE" \
    --image-folder "$IMAGE_FOLDER" \
    --answers-file "${PART_DIR}/part_${i}.jsonl" \
    --temperature 0 \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --fastv-k "$FASTV_K" \
    --fastv-r "$FASTV_R" \
    --fastv-sys-len "$FASTV_SYS_LEN" \
    --fastv-image-len "$FASTV_IMAGE_LEN" \
    --fastv-rope-positions-after-prune "$FASTV_ROPE_POSITIONS" \
    --fastv-rope-table-len "$FASTV_ROPE_TABLE_LEN" \
    --fastv-diff-lambda-tt "$LAMBDA_TT" \
    --fastv-diff-stage2-layer-offset "$STAGE2_LAYER_OFFSET" \
    --fastv-diff-stage2-diversity-gamma "$STAGE2_DIVERSITY_GAMMA" \
    --num-chunks "$NUM_GPUS" \
    --chunk-idx "$i" &
  pids+=($!)
done

wait_fail=0
set +e
for pid in "${pids[@]}"; do
  wait "$pid"
  status=$?
  if [[ $status -ne 0 ]]; then wait_fail=$status; echo "[parallel] worker exit=${status}"; break; fi
done
set -e
if [[ $wait_fail -ne 0 ]]; then _parallel_kill_workers; exit "$wait_fail"; fi
trap - INT TERM

: > "$MERGED_JSONL"
for j in $(seq 0 $((NUM_GPUS - 1))); do cat "${PART_DIR}/part_${j}.jsonl" >> "$MERGED_JSONL"; done
echo "[parallel] merged -> ${MERGED_JSONL}"
