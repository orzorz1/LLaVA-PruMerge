#!/usr/bin/env bash
# 运行 diff 的核心 benchmark（MMBench/MME/POPE/GQA/SQA/TextVQA/VQAv2/SEED）
# 在 3 个保留 token 数（默认 192/128/64）下顺序执行；TASKS 全选时共 24 个实验。
#
# 默认：
#   NUM_GPUS=4
#   GPU_IDS=4,5,6,7
#   KEEP_TOKENS="192 128 64"
#
# 用法：
#   bash scripts/eval_diff/run_core18_keep_tokens.sh
#   KEEP_TOKENS="192,128,64" bash scripts/eval_diff/run_core18_keep_tokens.sh
#   KEEP_TOKENS="128" MODEL_PATH=/path/to/model bash scripts/eval_diff/run_core18_keep_tokens.sh
#
# 每个实验的 stdout/stderr 单独写到：
#   <启动脚本时的当前目录>/output/diff_<task>_keep<tokens>.txt

set -u

START_DIR="${PWD}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-${START_DIR}/output}"
mkdir -p "${OUTPUT_DIR}"

export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

NUM_GPUS="${NUM_GPUS:-4}"
GPU_IDS="${GPU_IDS:-4,5,6,7}"
KEEP_TOKENS="${KEEP_TOKENS:-192 64 128}"
KEEP_TOKENS="${KEEP_TOKENS//,/ }"

MODEL_PATH="${MODEL_PATH:-liuhaotian/llava-v1.5-7b}"
MODEL_BASE="${MODEL_BASE:-}"

FASTV_K="${FASTV_K:-2}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-1.0}"
FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-}"
FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-0.20}"

#TASKS=(mmbench mme pope gqa sqa textvqa vqav2 seed)
#TASKS=(mmbench)
TASKS=(sqa)
#TASKS=(sqa)
FAIL=0

calc_fastv_r() {
  local keep="$1"
  awk -v keep="${keep}" -v total="${FASTV_IMAGE_LEN}" 'BEGIN { printf "%.10f", 1.0 - keep / total }'
}

run_one() {
  local task="$1"
  local keep="$2"
  local fastv_r="$3"
  local tag="diff_${task}_keep${keep}"
  local log_file="${OUTPUT_DIR}/${tag}.txt"

  echo "[suite] running ${task} keep=${keep} -> ${log_file}"

  case "${task}" in
    mmbench)
      (
        cd "${ROOT}" && \
        env \
          NUM_GPUS="${NUM_GPUS}" \
          GPU_IDS="${GPU_IDS}" \
          MODEL_PATH="${MODEL_PATH}" \
          MODEL_BASE="${MODEL_BASE}" \
          MODEL_SIZE="7b" \
          FASTV_K="${FASTV_K}" \
          FASTV_R="${fastv_r}" \
          FASTV_SYS_LEN="${FASTV_SYS_LEN}" \
          FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN}" \
          FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT}" \
          FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
          FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}" \
          EXPERIMENT="${tag}" \
          MERGED_JSONL="./playground/data/eval/mmbench/answers/mmbench_test_20230712/${tag}.jsonl" \
          PART_DIR="./playground/data/eval/mmbench/answers/mmbench_test_20230712/_${tag}_parts" \
          bash scripts/eval_diff/mmbench_parallel.sh
      ) >"${log_file}" 2>&1
      ;;
    mme)
      (
        cd "${ROOT}" && \
        env \
          NUM_GPUS="${NUM_GPUS}" \
          GPU_IDS="${GPU_IDS}" \
          MODEL_PATH="${MODEL_PATH}" \
          MODEL_BASE="${MODEL_BASE}" \
          FASTV_K="${FASTV_K}" \
          FASTV_R="${fastv_r}" \
          FASTV_SYS_LEN="${FASTV_SYS_LEN}" \
          FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN}" \
          FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT}" \
          FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
          FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}" \
          EXPERIMENT="${tag}" \
          MERGED_JSONL="./playground/data/eval/MME/answers/${tag}.jsonl" \
          PART_DIR="./playground/data/eval/MME/answers/_${tag}_parts" \
          bash scripts/eval_diff/mme_parallel.sh
      ) >"${log_file}" 2>&1
      ;;
    pope)
      (
        cd "${ROOT}" && \
        env \
          NUM_GPUS="${NUM_GPUS}" \
          GPU_IDS="${GPU_IDS}" \
          MODEL_PATH="${MODEL_PATH}" \
          MODEL_BASE="${MODEL_BASE}" \
          FASTV_K="${FASTV_K}" \
          FASTV_R="${fastv_r}" \
          FASTV_SYS_LEN="${FASTV_SYS_LEN}" \
          FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN}" \
          FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT}" \
          FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
          FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}" \
          MERGED_JSONL="./playground/data/eval/pope/answers/${tag}.jsonl" \
          PART_DIR="./playground/data/eval/pope/answers/_${tag}_parts" \
          bash scripts/eval_diff/pope_parallel.sh
      ) >"${log_file}" 2>&1
      ;;
    gqa)
      (
        cd "${ROOT}" && \
        env \
          NUM_GPUS="${NUM_GPUS}" \
          GPU_IDS="${GPU_IDS}" \
          MODEL_PATH="${MODEL_PATH}" \
          MODEL_BASE="${MODEL_BASE}" \
          FASTV_K="${FASTV_K}" \
          FASTV_R="${fastv_r}" \
          FASTV_SYS_LEN="${FASTV_SYS_LEN}" \
          FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN}" \
          FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT}" \
          FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
          FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}" \
          SPLIT="llava_gqa_testdev_balanced" \
          CKPT="${tag}" \
          MERGED_JSONL="./playground/data/eval/gqa/answers/llava_gqa_testdev_balanced/${tag}/merge.jsonl" \
          PART_DIR="./playground/data/eval/gqa/answers/llava_gqa_testdev_balanced/${tag}/_parts" \
          bash scripts/eval_diff/gqa_parallel.sh
      ) >"${log_file}" 2>&1
      ;;
    sqa)
      (
        cd "${ROOT}" && \
        env \
          NUM_GPUS="${NUM_GPUS}" \
          GPU_IDS="${GPU_IDS}" \
          MODEL_PATH="${MODEL_PATH}" \
          MODEL_BASE="${MODEL_BASE}" \
          FASTV_K="${FASTV_K}" \
          FASTV_R="${fastv_r}" \
          FASTV_SYS_LEN="${FASTV_SYS_LEN}" \
          FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN}" \
          FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT}" \
          FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
          FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}" \
          ANS_NAME="${tag}" \
          MERGED_JSONL="./playground/data/eval/scienceqa/answers/${tag}.jsonl" \
          OUT_JSONL="./playground/data/eval/scienceqa/answers/${tag}_output.jsonl" \
          OUT_RESULT="./playground/data/eval/scienceqa/answers/${tag}_result.json" \
          PART_DIR="./playground/data/eval/scienceqa/answers/_${tag}_parts" \
          bash scripts/eval_diff/sqa_parallel.sh
      ) >"${log_file}" 2>&1
      ;;
    textvqa)
      (
        cd "${ROOT}" && \
        env \
          NUM_GPUS="${NUM_GPUS}" \
          GPU_IDS="${GPU_IDS}" \
          MODEL_PATH="${MODEL_PATH}" \
          FASTV_K="${FASTV_K}" \
          FASTV_R="${fastv_r}" \
          FASTV_SYS_LEN="${FASTV_SYS_LEN}" \
          FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN}" \
          FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT}" \
          FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
          FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}" \
          MERGED_JSONL="./playground/data/eval/textvqa/answers/${tag}.jsonl" \
          PART_DIR="./playground/data/eval/textvqa/answers/_${tag}_parts" \
          bash scripts/eval_diff/textvqa_parallel.sh
      ) >"${log_file}" 2>&1
      ;;
    vqav2)
      (
        cd "${ROOT}" && \
        env \
          NUM_GPUS="${NUM_GPUS}" \
          GPU_IDS="${GPU_IDS}" \
          MODEL_PATH="${MODEL_PATH}" \
          MODEL_BASE="${MODEL_BASE}" \
          FASTV_K="${FASTV_K}" \
          FASTV_R="${fastv_r}" \
          FASTV_SYS_LEN="${FASTV_SYS_LEN}" \
          FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN}" \
          FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT}" \
          FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
          FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}" \
          CKPT="${tag}" \
          MERGED_JSONL="./playground/data/eval/vqav2/answers/llava_vqav2_mscoco_test-dev2015/${tag}/merge.jsonl" \
          PART_DIR="./playground/data/eval/vqav2/answers/llava_vqav2_mscoco_test-dev2015/${tag}/_parts" \
          bash scripts/eval_diff/vqav2_parallel.sh
      ) >"${log_file}" 2>&1
      ;;
    seed)
      (
        cd "${ROOT}" && \
        env \
          NUM_GPUS="${NUM_GPUS}" \
          GPU_IDS="${GPU_IDS}" \
          MODEL_PATH="${MODEL_PATH}" \
          MODEL_BASE="${MODEL_BASE}" \
          KEEP_TOKENS="${keep}" \
          FASTV_K="${FASTV_K}" \
          FASTV_R="${fastv_r}" \
          FASTV_SYS_LEN="${FASTV_SYS_LEN}" \
          FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN}" \
          FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT}" \
          FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
          FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}" \
          CKPT="${tag}" \
          MERGED_JSONL="./playground/data/eval/seed_bench/answers/${tag}/merge.jsonl" \
          UPLOAD_JSONL="./playground/data/eval/seed_bench/answers_upload/${tag}.jsonl" \
          PART_DIR="./playground/data/eval/seed_bench/answers/${tag}/_parts" \
          bash scripts/eval_diff/seed_parallel.sh
      ) >"${log_file}" 2>&1
      ;;
    *)
      echo "[suite] unknown task: ${task}" >&2
      return 2
      ;;
  esac
}

for keep in ${KEEP_TOKENS}; do
  if ! [[ "${keep}" =~ ^[0-9]+$ ]]; then
    echo "[suite] invalid keep token count: ${keep}" >&2
    FAIL=1
    continue
  fi
  if (( keep <= 0 || keep >= FASTV_IMAGE_LEN )); then
    echo "[suite] keep=${keep} must satisfy 0 < keep < ${FASTV_IMAGE_LEN}" >&2
    FAIL=1
    continue
  fi

  fastv_r="$(calc_fastv_r "${keep}")"
  for task in "${TASKS[@]}"; do
    if run_one "${task}" "${keep}" "${fastv_r}"; then
      echo "[suite] done ${task} keep=${keep}"
    else
      echo "[suite] FAIL ${task} keep=${keep} (see ${OUTPUT_DIR}/diff_${task}_keep${keep}.txt)" >&2
      FAIL=1
    fi
  done
done

if [[ "${FAIL}" -ne 0 ]]; then
  echo "[suite] finished with failures. check logs in ${OUTPUT_DIR}" >&2
  exit 1
fi

echo "[suite] all experiments finished. logs in ${OUTPUT_DIR}"
