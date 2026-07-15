#!/usr/bin/env bash
# SparseVLM+ Table 7 style experiments for Cambrian-1 13B.

set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source scripts/eval_diff/sparsevlm_plus/common.sh

MODEL_PATH="${MODEL_PATH:-checkpoints/cambrian-13b}"
MODEL_BASE="${MODEL_BASE:-}"
CAMBRIAN_CODE_PATH="${CAMBRIAN_CODE_PATH:-}"
RUNNER="${RUNNER:-scripts/eval_diff/native_jsonl_parallel.sh}"
DATA_ROOT="${DATA_ROOT:-playground/data/eval}"
DATASETS="${DATASETS:-chartqa mathvista mmvp}"
KEEP_TOKENS="${KEEP_TOKENS:-64 128 192}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
NUM_HIDDEN_LAYERS="${NUM_HIDDEN_LAYERS:-40}"
FASTV_PRUNE_LAYERS="${FASTV_PRUNE_LAYERS:-2,8,19}"  # N 阶段剪枝层；会传给 Python 入口覆盖 preset
FASTV_K="${FASTV_K:-2}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-1.0}"
FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-3.0}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-absolute}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-1500}"
MAX_NEW_TOKENS_WAS_SET="${MAX_NEW_TOKENS:+1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
# ChartQA answers are short numbers/phrases; long generations hurt relaxed accuracy.
CHARTQA_MAX_NEW_TOKENS="${CHARTQA_MAX_NEW_TOKENS:-32}"
TEMPERATURE="${TEMPERATURE:-0}"
TOP_P="${TOP_P:-}"
NUM_BEAMS="${NUM_BEAMS:-1}"
NUM_GPUS="${NUM_GPUS:-}"
GPU_IDS="${GPU_IDS:-}"
CONV_MODE="${CONV_MODE:-vicuna_v1}"
EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-cambrian_diff}"
BACKBONE_NAME="${BACKBONE_NAME:-cambrian}"
OUTPUT_ROOT="${OUTPUT_ROOT:-work_dirs/sparsevlm_plus}"

calc_r() {
  awk -v keep="$1" -v total="$FASTV_IMAGE_LEN" 'BEGIN { printf "%.10f", 1.0 - keep / total }'
}

echo "[suite] Cambrian-1 13B"
echo "[suite] datasets=${DATASETS}"
echo "[suite] cambrian_code_path=${CAMBRIAN_CODE_PATH:-<unset>}"
echo "[suite] keep_tokens=${KEEP_TOKENS} image_len=${FASTV_IMAGE_LEN} num_layers=${NUM_HIDDEN_LAYERS} prune_layers=${FASTV_PRUNE_LAYERS}"
echo "[suite] lambda_tt=${FASTV_DIFF_LAMBDA_TT} stage2_offset=${FASTV_DIFF_STAGE2_LAYER_OFFSET} stage2_gamma=${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}"

FAILED_RUNS=()

for keep in $KEEP_TOKENS; do
  for dataset in $DATASETS; do
    prune_schedule="${FASTV_PRUNE_SCHEDULE:-$(sparsevlm_prune_schedule "$BACKBONE_NAME" "$keep")}"
    fastv_r="$(calc_r "$keep")"
    experiment="${EXPERIMENT_PREFIX}_${dataset}_keep${keep}"
    output_dir="${OUTPUT_ROOT}/${BACKBONE_NAME}/${dataset}/${experiment}"
    run_log="${output_dir}/run.log"
    merged_jsonl="${output_dir}/answers.jsonl"
    part_dir="${output_dir}/parts"
    worker_log_dir="${output_dir}/logs"
    result_file="$merged_jsonl"
    metric_file="${output_dir}/metric.txt"
    raw_jsonl=""
    runner_script="$RUNNER"
    dataset_lc="$(printf "%s" "$dataset" | tr '[:upper:]' '[:lower:]')"
    if [ "$dataset_lc" = "mmmu" ]; then
      runner_script="scripts/eval_diff/mmmu_parallel.sh"
      result_file="${output_dir}/predictions.json"
      metric_file="${output_dir}/metric.txt"
      raw_jsonl="${output_dir}/raw_responses.jsonl"
    elif [ "$dataset_lc" = "mmbench" ]; then
      runner_script="scripts/eval_diff/mmbench_parallel.sh"
      result_file="$merged_jsonl"
    fi
    max_new_tokens="$MAX_NEW_TOKENS"
    if [[ -z "$MAX_NEW_TOKENS_WAS_SET" && "$dataset_lc" = "chartqa" ]]; then
      max_new_tokens="$CHARTQA_MAX_NEW_TOKENS"
    fi
    mkdir -p "$output_dir"

    echo "[suite] running dataset=${dataset} keep=${keep} schedule=${prune_schedule} max_new_tokens=${max_new_tokens} -> ${run_log}"
    set +e
    DATASET_DIR="${DATA_ROOT}/${dataset}" \
    MODEL_PATH="$MODEL_PATH" \
    MODEL_BASE="$MODEL_BASE" \
    CAMBRIAN_CODE_PATH="$CAMBRIAN_CODE_PATH" \
    BACKBONE_NAME="$BACKBONE_NAME" \
    DATASET_NAME="$dataset" \
    OUTPUT_ROOT="$OUTPUT_ROOT" \
    OUTPUT_DIR="$output_dir" \
    MERGED_JSONL="$merged_jsonl" \
    PART_DIR="$part_dir" \
    LOG_DIR="$worker_log_dir" \
    OUT_DIR="$output_dir" \
    MERGED_JSON="$result_file" \
    RAW_JSONL="$raw_jsonl" \
    METRIC_JSON="${output_dir}/metric.json" \
    METRIC_TXT="$metric_file" \
    NUM_GPUS="$NUM_GPUS" \
    GPU_IDS="$GPU_IDS" \
    CONV_MODE="$CONV_MODE" \
    FASTV_K="$FASTV_K" \
    FASTV_SYS_LEN="$FASTV_SYS_LEN" \
    FASTV_IMAGE_LEN="$FASTV_IMAGE_LEN" \
    FASTV_PRUNE_LAYERS="$FASTV_PRUNE_LAYERS" \
    FASTV_PRUNE_SCHEDULE="$prune_schedule" \
    FASTV_R="$fastv_r" \
    FASTV_DIFF_LAMBDA_TT="$FASTV_DIFF_LAMBDA_TT" \
    FASTV_DIFF_STAGE2_LAYER_OFFSET="$FASTV_DIFF_STAGE2_LAYER_OFFSET" \
    FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="$FASTV_DIFF_STAGE2_DIVERSITY_GAMMA" \
    FASTV_ROPE_POSITIONS="$FASTV_ROPE_POSITIONS" \
    FASTV_ROPE_TABLE_LEN="$FASTV_ROPE_TABLE_LEN" \
    MAX_NEW_TOKENS="$max_new_tokens" \
    TEMPERATURE="$TEMPERATURE" \
    TOP_P="$TOP_P" \
    NUM_BEAMS="$NUM_BEAMS" \
    EXPERIMENT="$experiment" \
    bash "$runner_script" >"$run_log" 2>&1
    status=$?
    set -e
    if [ "$status" -eq 0 ]; then
      {
        echo
        echo "[suite] evaluating dataset=${dataset} keep=${keep}"
      } >>"$run_log"
      set +e
      DATASET_NAME="$dataset" \
      ANSWERS_FILE="$result_file" \
      OUTPUT_DIR="$output_dir" \
      DATA_ROOT="$DATA_ROOT" \
      EXPERIMENT="$experiment" \
      METRIC_TXT="$metric_file" \
      METRIC_JSON="${output_dir}/metric.json" \
      bash scripts/eval_diff/sparsevlm_plus/eval_result.sh >>"$run_log" 2>&1
      status=$?
      set -e
    fi
    {
      echo
      echo "[suite] finished dataset=${dataset} keep=${keep} status=${status}"
      echo "[suite] prune_schedule=${prune_schedule}"
      echo "[suite] result=${result_file}"
      if [ -f "$result_file" ]; then
        echo "[suite] result_lines=$(wc -l < "$result_file" | tr -d ' ')"
      else
        echo "[suite] result_missing=${result_file}"
      fi
      if [ -n "$metric_file" ] && [ -f "$metric_file" ]; then
        echo "[suite] metric=${metric_file}"
        cat "$metric_file"
      fi
      echo "[suite] worker_logs=${worker_log_dir}"
    } >>"$run_log"
    if [ "$status" -eq 130 ] || [ "$status" -eq 143 ]; then
      echo "[suite] interrupted dataset=${dataset} keep=${keep} exit=${status}; see ${run_log}; stopping"
      exit "$status"
    fi
    if [ "$status" -ne 0 ]; then
      echo "[suite][WARN] failed dataset=${dataset} keep=${keep} exit=${status}; see ${run_log}; continuing"
      FAILED_RUNS+=("${dataset}:keep${keep}:exit${status}")
    else
      echo "[suite] done dataset=${dataset} keep=${keep}; result=${result_file}"
    fi
  done
done

if [ "${#FAILED_RUNS[@]}" -ne 0 ]; then
  echo "[suite][ERROR] Cambrian failed runs:"
  printf '  - %s\n' "${FAILED_RUNS[@]}"
  exit 1
fi

echo "[suite] Cambrian completed successfully"
