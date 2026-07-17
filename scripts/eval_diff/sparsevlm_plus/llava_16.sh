#!/usr/bin/env bash
# SparseVLM+ Table 3 style experiments for LLaVA-1.6 (LLaVA-NeXT) 34B.
#
# Uses the Transformers-native llava-hf/llava-v1.6-34b-hf checkpoint through
# the HF AutoProcessor runner.  builder_diff pins image_grid_pinpoints to
# [[336,336]] so the vanilla vision token count matches the paper's 1176
# reference (override with LLAVA16_IMAGE_GRID_PINPOINTS=default).
#
# The 34B model needs ~68 GB in bf16.  On a single 80G GPU run as usual
# (one worker per GPU).  To shard one worker across several smaller GPUs:
#   NUM_GPUS=1 GPU_IDS="0+1" DEVICE_MAP=auto bash scripts/eval_diff/sparsevlm_plus/llava_16.sh

set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source scripts/eval_diff/sparsevlm_plus/common.sh

MODEL_PATH="${MODEL_PATH:-checkpoints/llava-v1.6-34b-hf}"
MODEL_BASE="${MODEL_BASE:-}"
RUNNER="${RUNNER:-scripts/eval_diff/hf_jsonl_parallel.sh}"
DATA_ROOT="${DATA_ROOT:-playground/data/eval}"
DATASETS="${DATASETS:-pope seed textvqa gqa}"
KEEP_TOKENS="${KEEP_TOKENS:-384 256 128}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-1176}"
NUM_HIDDEN_LAYERS="${NUM_HIDDEN_LAYERS:-60}"
FASTV_PRUNE_LAYERS="${FASTV_PRUNE_LAYERS:-2,11,28}"  # N 阶段剪枝层；会传给 Python 入口覆盖 preset
FASTV_K="${FASTV_K:-2}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-0.3}"
FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-3.0}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-absolute}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-4096}"
MAX_NEW_TOKENS_WAS_SET="${MAX_NEW_TOKENS+x}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
TEMPERATURE="${TEMPERATURE:-0}"
TOP_P="${TOP_P:-}"
NUM_BEAMS="${NUM_BEAMS:-1}"
GQA_PROMPT_STYLE="${GQA_PROMPT_STYLE:-gqa_strict}"
CHOICE_PROMPT_STYLE="${CHOICE_PROMPT_STYLE:-choice_strict}"
MMSTAR_PROMPT_STYLE="${MMSTAR_PROMPT_STYLE:-choice_letter}"
CHOICE_MAX_NEW_TOKENS="${CHOICE_MAX_NEW_TOKENS:-128}"
NUM_GPUS="${NUM_GPUS:-}"
GPU_IDS="${GPU_IDS:-}"
EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-llava16_diff}"
BACKBONE_NAME="${BACKBONE_NAME:-llava_16}"
OUTPUT_ROOT="${OUTPUT_ROOT:-work_dirs/sparsevlm_plus}"

calc_r() {
  awk -v keep="$1" -v total="$FASTV_IMAGE_LEN" 'BEGIN { printf "%.10f", 1.0 - keep / total }'
}

validate_llava16_checkpoint() {
  local config_path model_type architectures
  config_path="${MODEL_PATH}/config.json"
  if [ ! -f "$config_path" ]; then
    return 0
  fi
  model_type="$(python -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("model_type", ""))' "$config_path")"
  architectures="$(python -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("architectures", []))' "$config_path")"
  if [ "$model_type" = "llava" ] || [ "$model_type" = "llava_llama" ]; then
    echo "[suite][ERROR] MODEL_PATH=${MODEL_PATH} is the original liuhaotian LLaVA-NeXT checkpoint."
    echo "[suite][ERROR] model_type=${model_type} architectures=${architectures}"
    echo "[suite][ERROR] This suite requires the Transformers-native llava-hf/llava-v1.6-34b-hf (model_type=llava_next)."
    exit 1
  fi
}

echo "[suite] LLaVA-1.6 34B"
echo "[suite] datasets=${DATASETS}"
echo "[suite] keep_tokens=${KEEP_TOKENS} image_len=${FASTV_IMAGE_LEN} num_layers=${NUM_HIDDEN_LAYERS} prune_layers=${FASTV_PRUNE_LAYERS}"
echo "[suite] lambda_tt=${FASTV_DIFF_LAMBDA_TT} stage2_offset=${FASTV_DIFF_STAGE2_LAYER_OFFSET} stage2_gamma=${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}"
echo "[suite] rope_positions=${FASTV_ROPE_POSITIONS} gqa_prompt=${GQA_PROMPT_STYLE} choice_prompt=${CHOICE_PROMPT_STYLE}"

validate_llava16_checkpoint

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
    prompt_style="${PROMPT_STYLE:-default}"
    if [ "$dataset_lc" = "gqa" ]; then
      prompt_style="${PROMPT_STYLE:-$GQA_PROMPT_STYLE}"
    elif [ "$dataset_lc" = "mmstar" ]; then
      prompt_style="${PROMPT_STYLE:-$MMSTAR_PROMPT_STYLE}"
    elif [[ "$dataset_lc" = "ai2d" || "$dataset_lc" = "mmvp" || "$dataset_lc" = "seed" || "$dataset_lc" = "seed_bench" ]]; then
      prompt_style="${PROMPT_STYLE:-$CHOICE_PROMPT_STYLE}"
    fi
    max_new_tokens="$MAX_NEW_TOKENS"
    if [[ -z "$MAX_NEW_TOKENS_WAS_SET" ]]; then
      if [[ "$dataset_lc" = "ai2d" || "$dataset_lc" = "mmvp" || "$dataset_lc" = "seed" || "$dataset_lc" = "seed_bench" || "$dataset_lc" = "mmstar" ]]; then
        max_new_tokens="$CHOICE_MAX_NEW_TOKENS"
      fi
    fi
    mkdir -p "$output_dir"

    echo "[suite] running dataset=${dataset} keep=${keep} schedule=${prune_schedule} prompt_style=${prompt_style} max_new_tokens=${max_new_tokens} -> ${run_log}"
    set +e
    DATASET_DIR="${DATA_ROOT}/${dataset}" \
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
  echo "[suite][ERROR] LLaVA-1.6 34B failed runs:"
  printf '  - %s\n' "${FAILED_RUNS[@]}"
  exit 1
fi

echo "[suite] LLaVA-1.6 34B completed successfully"
