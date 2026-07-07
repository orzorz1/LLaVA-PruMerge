#!/usr/bin/env bash
# 运行 diff 的核心 benchmark（MMBench/MME/POPE/GQA/SQA/TextVQA/VQAv2/SEED/MMMU）
# 在多个保留 token 数下顺序执行；TASKS 全选时共 9 * KEEP_TOKENS 个实验。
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
#   FASTV_ROPE_POSITIONS=relative KEEP_TOKENS=64 bash scripts/eval_diff/run_core18_keep_tokens.sh
#
# RoPE 剪枝后位置编码（对齐 SparseVLM v2.0 用 absolute）：
#   FASTV_ROPE_POSITIONS=absolute|relative   默认 absolute
#   FASTV_ROPE_TABLE_LEN=1000              absolute 模式下 RoPE 表长度下限
#
# MMBench 默认 dev EN（与 SparseVLM / LLaVA 一致）：
#   MMBENCH_SPLIT=mmbench_dev_20230712
# 推理结束后自动跑 scripts/eval_mmbench_local.py，指标写到 output/diff_mmbench_keep<N>_metric.txt
#
# 每个实验的 stdout/stderr 单独写到：
#   <启动脚本时的当前目录>/output/diff_<task>_keep<tokens>.txt

set -u

START_DIR="${PWD}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-${START_DIR}/output}"
mkdir -p "${OUTPUT_DIR}"

export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

NUM_GPUS="${NUM_GPUS:-7}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6}"
KEEP_TOKENS="${KEEP_TOKENS:-64}"
KEEP_TOKENS="${KEEP_TOKENS//,/ }"

MODEL_PATH="${MODEL_PATH:-liuhaotian/llava-v1.5-7b}"
MODEL_BASE="${MODEL_BASE:-}"
MMBENCH_SPLIT="${MMBENCH_SPLIT:-mmbench_dev_20230712}"
MMMU_DATA_PATH="${MMMU_DATA_PATH:-MMMU/MMMU}"
MMMU_SPLIT="${MMMU_SPLIT:-validation}"
MMMU_SUBJECTS="${MMMU_SUBJECTS:-ALL}"
MMMU_CACHE_DIR="${MMMU_CACHE_DIR:-./playground/data/eval/mmmu/hf_cache}"
MMMU_MULTI_IMAGE_MODE="${MMMU_MULTI_IMAGE_MODE:-grid}"

FASTV_K="${FASTV_K:-2}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-3.0}"
FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-}"
FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-2.0}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-relative}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-1000}"

case "${FASTV_ROPE_POSITIONS}" in
  absolute|relative) ;;
  *)
    echo "[suite] FASTV_ROPE_POSITIONS must be absolute or relative, got: ${FASTV_ROPE_POSITIONS}" >&2
    exit 1
    ;;
esac

#TASKS=(mmbench mme pope gqa sqa textvqa vqav2 seed mmmu)
TASKS=(mmmu)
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

  echo "[suite] running ${task} keep=${keep} rope=${FASTV_ROPE_POSITIONS} -> ${log_file}"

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
          SPLIT="${MMBENCH_SPLIT}" \
          FASTV_K="${FASTV_K}" \
          FASTV_R="${fastv_r}" \
          FASTV_SYS_LEN="${FASTV_SYS_LEN}" \
          FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN}" \
          FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT}" \
          FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
          FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}" \
          FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS}" \
          FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN}" \
          EXPERIMENT="${tag}" \
          MERGED_JSONL="./playground/data/eval/mmbench/answers/${MMBENCH_SPLIT}/${tag}.jsonl" \
          PART_DIR="./playground/data/eval/mmbench/answers/${MMBENCH_SPLIT}/_${tag}_parts" \
          METRIC_TXT="${OUTPUT_DIR}/${tag}_metric.txt" \
          bash scripts/eval_diff/mmbench_parallel.sh
      ) >"${log_file}" 2>&1
      ;;
    mmmu)
      (
        cd "${ROOT}" && \
        env \
          NUM_GPUS="${NUM_GPUS}" \
          GPU_IDS="${GPU_IDS}" \
          MODEL_PATH="${MODEL_PATH}" \
          MODEL_BASE="${MODEL_BASE}" \
          MODEL_SIZE="7b" \
          DATA_PATH="${MMMU_DATA_PATH}" \
          SPLIT="${MMMU_SPLIT}" \
          SUBJECTS="${MMMU_SUBJECTS}" \
          CACHE_DIR="${MMMU_CACHE_DIR}" \
          FASTV_K="${FASTV_K}" \
          FASTV_R="${fastv_r}" \
          FASTV_SYS_LEN="${FASTV_SYS_LEN}" \
          FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN}" \
          FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT}" \
          FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
          FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}" \
          FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS}" \
          FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN}" \
          MULTI_IMAGE_MODE="${MMMU_MULTI_IMAGE_MODE}" \
          EXPERIMENT="${tag}" \
          OUT_DIR="./playground/data/eval/mmmu/answers/${MMMU_SPLIT}/${tag}" \
          PART_DIR="./playground/data/eval/mmmu/answers/${MMMU_SPLIT}/${tag}/_parts" \
          MERGED_JSON="./playground/data/eval/mmmu/answers/${MMMU_SPLIT}/${tag}/predictions.json" \
          RAW_JSONL="./playground/data/eval/mmmu/answers/${MMMU_SPLIT}/${tag}/raw_responses.jsonl" \
          METRIC_JSON="./playground/data/eval/mmmu/answers/${MMMU_SPLIT}/${tag}/metric.json" \
          METRIC_TXT="${OUTPUT_DIR}/${tag}_metric.txt" \
          bash scripts/eval_diff/mmmu_parallel.sh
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
          FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS}" \
          FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN}" \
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
          FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS}" \
          FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN}" \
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
          FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS}" \
          FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN}" \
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
          FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS}" \
          FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN}" \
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
          FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS}" \
          FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN}" \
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
          FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS}" \
          FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN}" \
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
          FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS}" \
          FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN}" \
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
