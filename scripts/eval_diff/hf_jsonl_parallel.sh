#!/usr/bin/env bash
# Generic multi-GPU eval for SparseVLM+ extra datasets converted to LLaVA jsonl.
#
# Required:
#   DATASET_DIR=playground/data/eval/mmstar MODEL_PATH=checkpoints/qwen2.5-vl-7b-instruct bash scripts/eval_diff/hf_jsonl_parallel.sh

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

ORIGINAL_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
GPU_IDS="${GPU_IDS:-${ORIGINAL_CUDA_VISIBLE_DEVICES}}"
if [[ -n "$NUM_GPUS" ]]; then
  NUM_GPUS="$NUM_GPUS"
elif [[ -n "$GPU_IDS" ]]; then
  IFS=',' read -ra _COUNT_GPU_ARR <<< "$GPU_IDS"
  NUM_GPUS="${#_COUNT_GPU_ARR[@]}"
else
  NUM_GPUS="$(python -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 1)"
  [[ "$NUM_GPUS" =~ ^[0-9]+$ ]] && [[ "$NUM_GPUS" -gt 0 ]] || NUM_GPUS=1
fi
MODEL_PATH="${MODEL_PATH:?MODEL_PATH is required}"
MODEL_BASE="${MODEL_BASE:-}"
DATASET_DIR="${DATASET_DIR:?DATASET_DIR is required}"
QUESTION_FILE_WAS_SET="${QUESTION_FILE+x}"
IMAGE_FOLDER_WAS_SET="${IMAGE_FOLDER+x}"
QUESTION_FILE="${QUESTION_FILE:-${DATASET_DIR}/questions.jsonl}"
IMAGE_FOLDER="${IMAGE_FOLDER:-${DATASET_DIR}/images}"
EXPERIMENT="${EXPERIMENT:-$(basename "$MODEL_PATH")-fastv-diff}"
BACKBONE_NAME="${BACKBONE_NAME:-$(basename "$MODEL_PATH")}"
DATASET_NAME="${DATASET_NAME:-$(basename "$DATASET_DIR")}"
OUTPUT_ROOT="${OUTPUT_ROOT:-work_dirs/sparsevlm_plus}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${BACKBONE_NAME}/${DATASET_NAME}/${EXPERIMENT}}"
MERGED_JSONL="${MERGED_JSONL:-${OUTPUT_DIR}/answers.jsonl}"
PART_DIR="${PART_DIR:-${OUTPUT_DIR}/parts}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR}/logs}"

BACKBONE_NAME_LC="$(printf "%s" "$BACKBONE_NAME" | tr '[:upper:]' '[:lower:]')"
MODEL_PATH_LC="$(printf "%s" "$MODEL_PATH" | tr '[:upper:]' '[:lower:]')"
if [[ "$BACKBONE_NAME_LC" == *convllava* || "$MODEL_PATH_LC" == *convllava* || "$MODEL_PATH_LC" == *conv-llava* ]]; then
  echo "[parallel][ERROR] ConvLLaVA must use the native LLaVA diff runner, not hf_jsonl_parallel.sh." >&2
  echo "[parallel][ERROR] Use scripts/eval_diff/native_jsonl_parallel.sh or scripts/eval_diff/sparsevlm_plus/convllava.sh." >&2
  exit 1
fi

# BASELINE_METHOD selects the eval entry + its method-specific flags.
#   diff (default)   -> llava.eval.model_vqa_loader_hf_diff (unchanged behavior)
#   fastv_baseline   -> llava.eval.model_vqa_loader_hf_fastv_baseline (needs KEEP_TOKENS_AVG)
#   sparsevlm        -> llava.eval.model_vqa_loader_hf_sparsevlm (needs FASTV_PRUNE_SCHEDULE)
#   sparsevlm_plus   -> llava.eval.model_vqa_loader_hf_sparsevlm_plus (needs FASTV_PRUNE_SCHEDULE)
#   vispruner        -> llava.eval.model_vqa_loader_hf_vispruner (needs KEEP_TOKENS_AVG)
BASELINE_METHOD="${BASELINE_METHOD:-diff}"
KEEP_TOKENS_AVG="${KEEP_TOKENS_AVG:-}"
VISPRUNER_IMPORTANT_RATIO="${VISPRUNER_IMPORTANT_RATIO:-0.5}"

FASTV_K="${FASTV_K:-2}"
FASTV_R="${FASTV_R:-0.5}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-1.0}"
STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-0.20}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-absolute}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-1000}"
FASTV_PRUNE_LAYERS="${FASTV_PRUNE_LAYERS:-}"
FASTV_PRUNE_SCHEDULE="${FASTV_PRUNE_SCHEDULE:-}"
NO_FASTV_DIFF="${NO_FASTV_DIFF:-}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
TEMPERATURE="${TEMPERATURE:-0}"
TOP_P="${TOP_P:-}"
NUM_BEAMS="${NUM_BEAMS:-1}"
PROCESSOR_MIN_PIXELS="${PROCESSOR_MIN_PIXELS:-}"
PROCESSOR_MAX_PIXELS="${PROCESSOR_MAX_PIXELS:-}"
PROMPT_STYLE="${PROMPT_STYLE:-default}"
# Optional device_map override for the Python entry (default there is cuda:0).
# Use DEVICE_MAP=auto with grouped GPU_IDS (e.g. NUM_GPUS=2 GPU_IDS="0+1,2+3")
# to shard one large model (LLaVA-1.6 34B) across several GPUs per worker.
DEVICE_MAP="${DEVICE_MAP:-}"

_resolve_builtin_dataset_paths() {
  local eval_root dataset_lc
  eval_root="$(dirname "$DATASET_DIR")"
  dataset_lc="$(printf "%s" "$DATASET_NAME" | tr '[:upper:]' '[:lower:]')"
  case "$dataset_lc" in
    gqa)
      DATASET_DIR="${eval_root}/gqa"
      QUESTION_FILE="${DATASET_DIR}/llava_gqa_testdev_balanced.jsonl"
      if [[ -z "$IMAGE_FOLDER_WAS_SET" ]]; then IMAGE_FOLDER="${DATASET_DIR}/data/images"; fi
      ;;
    pope)
      DATASET_DIR="${eval_root}/pope"
      QUESTION_FILE="${DATASET_DIR}/llava_pope_test.jsonl"
      if [[ -z "$IMAGE_FOLDER_WAS_SET" ]]; then IMAGE_FOLDER="${DATASET_DIR}/val2014"; fi
      ;;
    mme)
      DATASET_DIR="${eval_root}/MME"
      QUESTION_FILE="${DATASET_DIR}/llava_mme.jsonl"
      if [[ -z "$IMAGE_FOLDER_WAS_SET" ]]; then IMAGE_FOLDER="${DATASET_DIR}/MME_Benchmark_release_version"; fi
      ;;
    seed|seed_bench)
      DATASET_DIR="${eval_root}/seed_bench"
      # Full SEED-Bench (image + video). Video items are middle-frame stills in
      # SEED-Bench-video-image/; see docs/Evaluation.md and extract_video_frames.py.
      QUESTION_FILE="${DATASET_DIR}/llava-seed-bench.jsonl"
      if [[ -z "$IMAGE_FOLDER_WAS_SET" ]]; then IMAGE_FOLDER="${DATASET_DIR}"; fi
      video_frame_dir="${DATASET_DIR}/SEED-Bench-video-image"
      if [[ -f "$QUESTION_FILE" ]] && grep -q 'SEED-Bench-video-image' "$QUESTION_FILE"; then
        video_frame_count=0
        if [[ -d "$video_frame_dir" ]]; then
          video_frame_count=$(find "$video_frame_dir" -type f | wc -l | tr -d ' ')
        fi
        if [[ "$video_frame_count" -eq 0 ]]; then
          echo "[parallel][ERROR] SEED video questions present but ${video_frame_dir} is empty." >&2
          echo "[parallel][ERROR] Run extract_video_frames.py; do not drop video items." >&2
          exit 1
        fi
      fi
      ;;
    textvqa)
      DATASET_DIR="${eval_root}/textvqa"
      QUESTION_FILE="${DATASET_DIR}/llava_textvqa_val_v051_ocr.jsonl"
      if [[ -z "$IMAGE_FOLDER_WAS_SET" ]]; then IMAGE_FOLDER="${DATASET_DIR}/train_images"; fi
      ;;
  esac
}

if [[ ! -f "$QUESTION_FILE" && -z "$QUESTION_FILE_WAS_SET" ]]; then
  _resolve_builtin_dataset_paths
fi

if [[ ! -f "$QUESTION_FILE" ]]; then
  echo "[parallel][ERROR] missing question file: ${QUESTION_FILE}" >&2
  echo "[parallel][ERROR] dataset=${DATASET_NAME} dataset_dir=${DATASET_DIR}" >&2
  echo "[parallel][ERROR] supported legacy aliases: gqa, pope, mme, seed, seed_bench, textvqa" >&2
  exit 1
fi

if [[ ! -d "$IMAGE_FOLDER" ]]; then
  echo "[parallel][ERROR] missing image folder: ${IMAGE_FOLDER}" >&2
  echo "[parallel][ERROR] dataset=${DATASET_NAME} question_file=${QUESTION_FILE}" >&2
  exit 1
fi

mkdir -p "$(dirname "$MERGED_JSONL")" "$PART_DIR" "$LOG_DIR"
rm -f "$PART_DIR"/part_*.jsonl "$MERGED_JSONL"
rm -f "$LOG_DIR"/part_*.log

pids=()
_parallel_kill_workers() {
  local p
  for p in "${pids[@]:-}"; do
    if kill -0 "$p" 2>/dev/null; then kill -TERM "$p" 2>/dev/null || true; fi
  done
  sleep 2
  for p in "${pids[@]:-}"; do
    if kill -0 "$p" 2>/dev/null; then kill -KILL "$p" 2>/dev/null || true; fi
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
_top_p=()
[[ -n "$TOP_P" ]] && _top_p=(--top_p "$TOP_P")
_prune_layers=()
[[ -n "$FASTV_PRUNE_LAYERS" ]] && _prune_layers=(--fastv-prune-layers "$FASTV_PRUNE_LAYERS")
_prune_schedule=()
[[ -n "$FASTV_PRUNE_SCHEDULE" ]] && _prune_schedule=(--fastv-prune-schedule "$FASTV_PRUNE_SCHEDULE")
_processor_pixels=()
[[ -n "$PROCESSOR_MIN_PIXELS" ]] && _processor_pixels+=(--processor-min-pixels "$PROCESSOR_MIN_PIXELS")
[[ -n "$PROCESSOR_MAX_PIXELS" ]] && _processor_pixels+=(--processor-max-pixels "$PROCESSOR_MAX_PIXELS")
_no_fastv_diff=()
_no_fastv_diff_lc="$(printf '%s' "${NO_FASTV_DIFF:-}" | tr '[:upper:]' '[:lower:]')"
case "$_no_fastv_diff_lc" in
  1|true|yes|on) _no_fastv_diff=(--no-fastv-diff) ;;
esac
_device_map=()
[[ -n "$DEVICE_MAP" ]] && _device_map=(--device-map "$DEVICE_MAP")

# Entry module + method-specific flags per BASELINE_METHOD.
case "$BASELINE_METHOD" in
  diff)
    ENTRY_MODULE="llava.eval.model_vqa_loader_hf_diff"
    _method_args=(
      --fastv-k "$FASTV_K"
      --fastv-r "$FASTV_R"
      --fastv-sys-len "$FASTV_SYS_LEN"
      --fastv-image-len "$FASTV_IMAGE_LEN"
      "${_prune_layers[@]}"
      "${_prune_schedule[@]}"
      "${_no_fastv_diff[@]}"
      --fastv-rope-positions-after-prune "$FASTV_ROPE_POSITIONS"
      --fastv-rope-table-len "$FASTV_ROPE_TABLE_LEN"
      --fastv-diff-lambda-tt "$LAMBDA_TT"
      --fastv-diff-stage2-layer-offset "$STAGE2_LAYER_OFFSET"
      --fastv-diff-stage2-diversity-gamma "$STAGE2_DIVERSITY_GAMMA"
    )
    ;;
  fastv_baseline)
    [[ -n "$KEEP_TOKENS_AVG" ]] || { echo "[parallel][ERROR] BASELINE_METHOD=fastv_baseline requires KEEP_TOKENS_AVG" >&2; exit 1; }
    ENTRY_MODULE="llava.eval.model_vqa_loader_hf_fastv_baseline"
    _method_args=(
      --keep-tokens-avg "$KEEP_TOKENS_AVG"
      --fastv-k "$FASTV_K"
      --fastv-sys-len "$FASTV_SYS_LEN"
      --fastv-image-len "$FASTV_IMAGE_LEN"
      --fastv-rope-table-len "$FASTV_ROPE_TABLE_LEN"
      --fastv-rope-positions-after-prune "$FASTV_ROPE_POSITIONS"
    )
    ;;
  sparsevlm|sparsevlm_plus)
    [[ -n "$FASTV_PRUNE_SCHEDULE" ]] || { echo "[parallel][ERROR] BASELINE_METHOD=${BASELINE_METHOD} requires FASTV_PRUNE_SCHEDULE" >&2; exit 1; }
    if [[ "$BASELINE_METHOD" == "sparsevlm" ]]; then
      ENTRY_MODULE="llava.eval.model_vqa_loader_hf_sparsevlm"
    else
      ENTRY_MODULE="llava.eval.model_vqa_loader_hf_sparsevlm_plus"
    fi
    _method_args=(
      --prune-schedule "$FASTV_PRUNE_SCHEDULE"
      --fastv-sys-len "$FASTV_SYS_LEN"
      --fastv-image-len "$FASTV_IMAGE_LEN"
      --fastv-rope-table-len "$FASTV_ROPE_TABLE_LEN"
    )
    [[ -n "$KEEP_TOKENS_AVG" ]] && _method_args+=(--keep-tokens-avg "$KEEP_TOKENS_AVG")
    ;;
  vispruner)
    [[ -n "$KEEP_TOKENS_AVG" ]] || { echo "[parallel][ERROR] BASELINE_METHOD=vispruner requires KEEP_TOKENS_AVG" >&2; exit 1; }
    ENTRY_MODULE="llava.eval.model_vqa_loader_hf_vispruner"
    _method_args=(
      --visual-token-num "$KEEP_TOKENS_AVG"
      --important-ratio "$VISPRUNER_IMPORTANT_RATIO"
      --fastv-image-len "$FASTV_IMAGE_LEN"
    )
    ;;
  *)
    echo "[parallel][ERROR] unknown BASELINE_METHOD=${BASELINE_METHOD}" >&2
    exit 1
    ;;
esac

echo "[config] MODEL_PATH=${MODEL_PATH}"
echo "[config] BASELINE_METHOD=${BASELINE_METHOD} ENTRY_MODULE=${ENTRY_MODULE}"
[[ -n "$KEEP_TOKENS_AVG" ]] && echo "[config] KEEP_TOKENS_AVG=${KEEP_TOKENS_AVG}"
echo "[config] BACKBONE_NAME=${BACKBONE_NAME}"
echo "[config] DATASET_DIR=${DATASET_DIR}"
echo "[config] DATASET_NAME=${DATASET_NAME}"
echo "[config] OUTPUT_DIR=${OUTPUT_DIR}"
echo "[config] MERGED_JSONL=${MERGED_JSONL}"
echo "[config] PART_DIR=${PART_DIR}"
echo "[config] LOG_DIR=${LOG_DIR}"
echo "[config] NUM_GPUS=${NUM_GPUS} GPU_IDS=${GPU_IDS:-auto}"
echo "[config] FASTV_K=${FASTV_K} FASTV_R=${FASTV_R} FASTV_SYS_LEN=${FASTV_SYS_LEN} FASTV_IMAGE_LEN=${FASTV_IMAGE_LEN}"
echo "[config] FASTV_PRUNE_LAYERS=${FASTV_PRUNE_LAYERS:-preset}"
echo "[config] FASTV_PRUNE_SCHEDULE=${FASTV_PRUNE_SCHEDULE:-preset}"
echo "[config] PROCESSOR_MIN_PIXELS=${PROCESSOR_MIN_PIXELS:-default} PROCESSOR_MAX_PIXELS=${PROCESSOR_MAX_PIXELS:-default}"
echo "[config] FASTV_DIFF_LAMBDA_TT=${LAMBDA_TT} STAGE2_OFFSET=${STAGE2_LAYER_OFFSET} STAGE2_GAMMA=${STAGE2_DIVERSITY_GAMMA}"
echo "[config] NO_FASTV_DIFF=${NO_FASTV_DIFF:-0}"
echo "[config] ROPE_POS=${FASTV_ROPE_POSITIONS} ROPE_TABLE_LEN=${FASTV_ROPE_TABLE_LEN}"
echo "[config] PROMPT_STYLE=${PROMPT_STYLE}"
echo "[config] DEVICE_MAP=${DEVICE_MAP:-cuda:0}"
echo "[config] TEMPERATURE=${TEMPERATURE} TOP_P=${TOP_P:-none} NUM_BEAMS=${NUM_BEAMS} MAX_NEW_TOKENS=${MAX_NEW_TOKENS}"

for i in $(seq 0 $((NUM_GPUS - 1))); do
  if [[ -n "$GPU_IDS" ]]; then
    # "0+1" groups several physical GPUs into one worker (use with DEVICE_MAP=auto).
    _WORKER_GPU="${_GPU_ARR[$i]// /}"
    _WORKER_GPU="${_WORKER_GPU//+/,}"
  else
    _WORKER_GPU="$i"
  fi
  _WORKER_LOG="${LOG_DIR}/part_${i}.log"
  echo "[parallel] CUDA_VISIBLE_DEVICES=${_WORKER_GPU} chunk ${i}/${NUM_GPUS} log=${_WORKER_LOG}"
  CUDA_VISIBLE_DEVICES="${_WORKER_GPU}" python -m "$ENTRY_MODULE" \
    "${_mb[@]}" \
    --model-path "$MODEL_PATH" \
    --question-file "$QUESTION_FILE" \
    --image-folder "$IMAGE_FOLDER" \
    --answers-file "${PART_DIR}/part_${i}.jsonl" \
    --temperature "$TEMPERATURE" \
    "${_top_p[@]}" \
    --num_beams "$NUM_BEAMS" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    "${_method_args[@]}" \
    "${_processor_pixels[@]}" \
    "${_device_map[@]}" \
    --prompt-style "$PROMPT_STYLE" \
    --num-chunks "$NUM_GPUS" \
    --chunk-idx "$i" > "$_WORKER_LOG" 2>&1 &
  pids+=($!)
done

wait_fail=0
set +e
for idx in "${!pids[@]}"; do
  pid="${pids[$idx]}"
  wait "$pid"
  status=$?
  if [[ $status -ne 0 ]]; then
    wait_fail=$status
    echo "[parallel] worker exit=${status}"
    echo "[parallel] last log lines from ${LOG_DIR}/part_${idx}.log"
    tail -80 "${LOG_DIR}/part_${idx}.log" 2>/dev/null || true
    break
  fi
done
set -e
if [[ $wait_fail -ne 0 ]]; then _parallel_kill_workers; exit "$wait_fail"; fi
trap - INT TERM

: > "$MERGED_JSONL"
for j in $(seq 0 $((NUM_GPUS - 1))); do cat "${PART_DIR}/part_${j}.jsonl" >> "$MERGED_JSONL"; done
echo "[parallel] merged -> ${MERGED_JSONL}"
echo "[parallel] logs -> ${LOG_DIR}"
