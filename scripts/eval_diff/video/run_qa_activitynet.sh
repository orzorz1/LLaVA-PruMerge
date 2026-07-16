#!/usr/bin/env bash
# ActivityNet-QA zero-shot eval: Video-LLaVA + FastV/diff pruning (SparseVLM+ video setting).
# Data layout follows the official Video-LLaVA TRAIN_AND_VALIDATE.md;
# ActivityNet video files are stored as v_{video_name} (official _act runner).
set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source scripts/eval_diff/video/common.sh

CKPT_NAME="${CKPT_NAME:-Video-LLaVA-7B}"
export MODEL_PATH="${MODEL_PATH:-checkpoints/${CKPT_NAME}}"
export CACHE_DIR="${CACHE_DIR:-./cache_dir}"
export KEEP_TOKENS="${KEEP_TOKENS:-198}"

GPT_Zero_Shot_QA="${GPT_ZERO_SHOT_QA:-eval/GPT_Zero_Shot_QA}"
video_dir="${GPT_Zero_Shot_QA}/Activitynet_Zero_Shot_QA/all_test"
gt_file_question="${GPT_Zero_Shot_QA}/Activitynet_Zero_Shot_QA/test_q.json"
gt_file_answers="${GPT_Zero_Shot_QA}/Activitynet_Zero_Shot_QA/test_a.json"

EXPERIMENT="${EXPERIMENT:-${CKPT_NAME}_diff_keep${KEEP_TOKENS}}"
output_dir="${OUTPUT_DIR:-${GPT_Zero_Shot_QA}/Activitynet_Zero_Shot_QA/${EXPERIMENT}}"

run_video_qa_inference "$video_dir" "$gt_file_question" "$gt_file_answers" "$output_dir" "v_"

if [ "${SKIP_GPT_EVAL:-0}" != "1" ]; then
  run_gpt_eval "$output_dir"
fi
