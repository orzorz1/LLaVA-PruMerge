#!/usr/bin/env bash
# 运行 diff 的 4 个 benchmark（POPE/GQA/TextVQA/SEED），适配 LLaVA-1.5-13B。
# 在多个保留 token 数（默认 128/256）下顺序执行；TASKS 全选时共 8 个实验。
#
# 默认：
#   NUM_GPUS=3
#   GPU_IDS=
#   KEEP_TOKENS="128 256"
#   MODEL_PATH=/root/autodl-tmp/LLaVA-PruMerge/checkpoints/llava-v1.5-13b
#
# 用法：
#   bash scripts/eval_diff/run_pope_gqa_textvqa_seed_keep_tokens_13b.sh
#   KEEP_TOKENS="256,128,64" bash scripts/eval_diff/run_pope_gqa_textvqa_seed_keep_tokens_13b.sh
#   KEEP_TOKENS="128" MODEL_PATH=/path/to/model bash scripts/eval_diff/run_pope_gqa_textvqa_seed_keep_tokens_13b.sh
#   FASTV_ROPE_POSITIONS=relative KEEP_TOKENS=128 bash scripts/eval_diff/run_pope_gqa_textvqa_seed_keep_tokens_13b.sh
#
# RoPE 剪枝后位置编码（对齐 SparseVLM v2.0 用 absolute）：
#   FASTV_ROPE_POSITIONS=absolute|relative   默认 absolute
#   FASTV_ROPE_TABLE_LEN=1000              absolute 模式下 RoPE 表长度下限
#
# 后台运行 + 全部跑完后自动关机（有失败也会关机，关终端也不影响）：
#   nohup env AUTO_SHUTDOWN=1 bash scripts/eval_diff/run_pope_gqa_textvqa_seed_keep_tokens_13b.sh \
#     > output/run_13b_suite.log 2>&1 &
#   tail -f output/run_13b_suite.log
#
# 也可不用 AUTO_SHUTDOWN，手动拼接（不管成败都关机）：
#   nohup bash -c 'bash scripts/eval_diff/run_pope_gqa_textvqa_seed_keep_tokens_13b.sh; /usr/bin/shutdown' \
#     > output/run_13b_suite.log 2>&1 &
#
# 每个实验的 stdout/stderr 单独写到：
#   <启动脚本时的当前目录>/output/diff_<task>_keep<tokens>.txt
# 总进度日志（nohup 时）写到 output/run_13b_suite.log

set -u

START_DIR="${PWD}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-${START_DIR}/output}"
mkdir -p "${OUTPUT_DIR}"

export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

NUM_GPUS="${NUM_GPUS:-2}"
GPU_IDS="${GPU_IDS:-}"
KEEP_TOKENS="${KEEP_TOKENS:-256}"
KEEP_TOKENS="${KEEP_TOKENS//,/ }"

MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/LLaVA-PruMerge/checkpoints/llava-v1.5-13b}"
MODEL_BASE="${MODEL_BASE:-}"

FASTV_K="${FASTV_K:-2}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-0.2}"
FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-2.0}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-absolute}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-1000}"

case "${FASTV_ROPE_POSITIONS}" in
  absolute|relative) ;;
  *)
    echo "[suite] FASTV_ROPE_POSITIONS must be absolute or relative, got: ${FASTV_ROPE_POSITIONS}" >&2
    exit 1
    ;;
esac

#TASKS=(pope gqa textvqa seed)
TASKS=(gqa textvqa)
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
    seed)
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
else
  echo "[suite] all experiments finished. logs in ${OUTPUT_DIR}"
fi

if [[ "${AUTO_SHUTDOWN:-0}" == "1" ]]; then
  echo "[suite] AUTO_SHUTDOWN=1, all jobs attempted, shutting down now..."
  /usr/bin/shutdown
fi

[[ "${FAIL}" -ne 0 ]] && exit 1
