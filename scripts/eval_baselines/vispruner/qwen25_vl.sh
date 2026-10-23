#!/usr/bin/env bash
# VisPruner baseline suite for Qwen2.5-VL 7B (BASELINE_METHOD=vispruner).
# Mirrors scripts/eval_baselines/fastv/qwen25_vl.sh (the canonical template) but
# dispatches the HF runner to llava.eval.model_vqa_loader_hf_vispruner via
# BASELINE_METHOD. VisPruner prunes before the LLM, so KEEP_TOKENS is the
# retained visual-token count passed straight through as --visual-token-num.

set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source scripts/eval_baselines/common.sh

BASELINE_METHOD="${BASELINE_METHOD:-vispruner}"
MODEL_PATH="${MODEL_PATH:-checkpoints/qwen2.5-vl-7b-instruct}"
MODEL_BASE="${MODEL_BASE:-}"
RUNNER="${RUNNER:-scripts/eval_diff/hf_jsonl_parallel.sh}"
DATA_ROOT="${DATA_ROOT:-playground/data/eval}"
#DATASETS="${DATASETS:-mathvista mmstar ai2d pope gqa}"
DATASETS="${DATASETS:-gqa}"
KEEP_TOKENS="${KEEP_TOKENS:-512 384 256}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-1296}"
PROCESSOR_MAX_PIXELS="${PROCESSOR_MAX_PIXELS:-1016064}"
NUM_HIDDEN_LAYERS="${NUM_HIDDEN_LAYERS:-28}"
VISPRUNER_IMPORTANT_RATIO="${VISPRUNER_IMPORTANT_RATIO:-0.5}"
FASTV_K="${FASTV_K:-2}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-absolute}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-1500}"
MAX_NEW_TOKENS_WAS_SET="${MAX_NEW_TOKENS+x}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
TEMPERATURE="${TEMPERATURE:-0}"
TOP_P="${TOP_P:-}"
NUM_BEAMS="${NUM_BEAMS:-1}"
GQA_PROMPT_STYLE="${GQA_PROMPT_STYLE:-gqa_strict}"
CHOICE_PROMPT_STYLE="${CHOICE_PROMPT_STYLE:-choice_strict}"
CHOICE_MAX_NEW_TOKENS="${CHOICE_MAX_NEW_TOKENS:-4}"
NUM_GPUS="${NUM_GPUS:-}"
GPU_IDS="${GPU_IDS:-}"
EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-qwen25vl_vispruner}"
BACKBONE_NAME="${BACKBONE_NAME:-qwen25_vl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-work_dirs/sparsevlm_plus}"

echo "[suite] Qwen2.5-VL 7B (VisPruner baseline)"
echo "[suite] method=${BASELINE_METHOD} datasets=${DATASETS}"
echo "[suite] keep_tokens=${KEEP_TOKENS} image_len=${FASTV_IMAGE_LEN} num_layers=${NUM_HIDDEN_LAYERS} important_ratio=${VISPRUNER_IMPORTANT_RATIO}"

FAILED_RUNS=()

for keep in $KEEP_TOKENS; do
  for dataset in $DATASETS; do
    # VisPruner prunes before the LLM; the layer-averaged budget equals the
    # retained visual-token count. This string is audit-only (the runner takes
    # KEEP_TOKENS_AVG directly as --visual-token-num).
    audit_schedule="$(vispruner_visual_token_num "$BACKBONE_NAME" "$keep")"
    keep_avg="$keep"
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
    prompt_style="${PROMPT_STYLE:-default}"
    if [ "$dataset_lc" = "gqa" ]; then
      prompt_style="${PROMPT_STYLE:-$GQA_PROMPT_STYLE}"
    elif [[ "$dataset_lc" = "mmstar" || "$dataset_lc" = "ai2d" || "$dataset_lc" = "mmvp" ]]; then
      prompt_style="${PROMPT_STYLE:-$CHOICE_PROMPT_STYLE}"
    fi
    max_new_tokens="$MAX_NEW_TOKENS"
    if [[ -z "$MAX_NEW_TOKENS_WAS_SET" && ( "$dataset_lc" = "mmstar" || "$dataset_lc" = "ai2d" || "$dataset_lc" = "mmvp" ) ]]; then
      max_new_tokens="$CHOICE_MAX_NEW_TOKENS"
    fi
    mkdir -p "$output_dir"

    echo "[suite] running dataset=${dataset} keep=${keep} keep_avg=${keep_avg} audit_schedule=${audit_schedule} -> ${run_log}"
    set +e
    DATASET_DIR="${DATA_ROOT}/${dataset}" \
    BASELINE_METHOD="$BASELINE_METHOD" \
    MODEL_PATH="$MODEL_PATH" \
    MODEL_BASE="$MODEL_BASE" \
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
    KEEP_TOKENS_AVG="$keep_avg" \
    VISPRUNER_IMPORTANT_RATIO="$VISPRUNER_IMPORTANT_RATIO" \
    FASTV_K="$FASTV_K" \
    FASTV_SYS_LEN="$FASTV_SYS_LEN" \
    FASTV_IMAGE_LEN="$FASTV_IMAGE_LEN" \
    PROCESSOR_MAX_PIXELS="$PROCESSOR_MAX_PIXELS" \
    FASTV_ROPE_POSITIONS="$FASTV_ROPE_POSITIONS" \
    FASTV_ROPE_TABLE_LEN="$FASTV_ROPE_TABLE_LEN" \
    MAX_NEW_TOKENS="$max_new_tokens" \
    TEMPERATURE="$TEMPERATURE" \
    TOP_P="$TOP_P" \
    NUM_BEAMS="$NUM_BEAMS" \
    PROMPT_STYLE="$prompt_style" \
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
      echo "[suite] keep_avg=${keep_avg} audit_schedule=${audit_schedule}"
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
  echo "[suite][ERROR] Qwen2.5-VL VisPruner failed runs:"
  printf '  - %s\n' "${FAILED_RUNS[@]}"
  exit 1
fi

echo "[suite] Qwen2.5-VL VisPruner completed successfully"
