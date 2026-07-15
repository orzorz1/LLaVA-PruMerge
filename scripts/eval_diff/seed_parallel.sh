#!/usr/bin/env bash
# SEED-Bench：多卡并行 model_vqa_loader_diff，合并后 convert_seed_for_submission。
#
# 直接跑（默认 13B + keep=64 + 3 卡）：
#   bash scripts/eval_diff/seed_parallel.sh
#
# 单卡 / 指定 keep：
#   NUM_GPUS=1 GPU_IDS=0 KEEP_TOKENS=128 bash scripts/eval_diff/seed_parallel.sh
#
# 可选环境变量：NUM_GPUS, GPU_IDS, MODEL_PATH, MODEL_BASE, KEEP_TOKENS, FASTV_R,
#   CKPT, MERGED_JSONL, UPLOAD_JSONL, PART_DIR, FASTV_K, FASTV_SYS_LEN, FASTV_IMAGE_LEN,
#   FASTV_DIFF_LAMBDA_TT, FASTV_DIFF_STAGE2_LAYER_OFFSET, FASTV_DIFF_STAGE2_DIVERSITY_GAMMA

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export DISABLE_PRUMERGE=1

NUM_GPUS="${NUM_GPUS:-3}"
GPU_IDS="${GPU_IDS:-}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/LLaVA-PruMerge/checkpoints/llava-v1.5-13b}"
MODEL_BASE="${MODEL_BASE:-}"

KEEP_TOKENS="${KEEP_TOKENS:-64}"
FASTV_K="${FASTV_K:-2}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-1.0}"
STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-2.50}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-absolute}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-1000}"

if [[ -z "${FASTV_R:-}" ]]; then
  FASTV_R="$(awk -v keep="${KEEP_TOKENS}" -v total="${FASTV_IMAGE_LEN}" \
    'BEGIN { printf "%.10f", 1.0 - keep / total }')"
fi

CKPT="${CKPT:-diff_seed_keep${KEEP_TOKENS}}"
MERGED_JSONL="${MERGED_JSONL:-./playground/data/eval/seed_bench/answers/${CKPT}/merge.jsonl}"
UPLOAD_JSONL="${UPLOAD_JSONL:-./playground/data/eval/seed_bench/answers_upload/${CKPT}.jsonl}"
PART_DIR="${PART_DIR:-./playground/data/eval/seed_bench/answers/${CKPT}/_parts}"

QUESTION_FILE="./playground/data/eval/seed_bench/llava-seed-bench.jsonl"
IMAGE_FOLDER="./playground/data/eval/seed_bench"
ANNOTATION_FILE="./playground/data/eval/seed_bench/SEED-Bench.json"

if ! [[ "${KEEP_TOKENS}" =~ ^[0-9]+$ ]] || (( KEEP_TOKENS <= 0 || KEEP_TOKENS >= FASTV_IMAGE_LEN )); then
  echo "[parallel] 错误：KEEP_TOKENS=${KEEP_TOKENS} 须满足 0 < keep < ${FASTV_IMAGE_LEN}" >&2
  exit 1
fi

if [[ ! -f "${QUESTION_FILE}" ]]; then
  echo "[parallel] 错误：缺少 ${QUESTION_FILE}" >&2
  exit 1
fi
if [[ ! -f "${ANNOTATION_FILE}" ]]; then
  echo "[parallel] 错误：缺少 ${ANNOTATION_FILE}" >&2
  exit 1
fi
if [[ ! -d "${IMAGE_FOLDER}" ]]; then
  echo "[parallel] 错误：缺少图像目录 ${IMAGE_FOLDER}" >&2
  exit 1
fi
# Full SEED includes video items as middle-frame stills; do not drop them.
video_frame_dir="${IMAGE_FOLDER}/SEED-Bench-video-image"
if grep -q 'SEED-Bench-video-image' "${QUESTION_FILE}"; then
  video_frame_count=0
  if [[ -d "$video_frame_dir" ]]; then
    video_frame_count="$(find "$video_frame_dir" -type f | wc -l | tr -d ' ')"
  fi
  if [[ "$video_frame_count" -eq 0 ]]; then
    echo "[parallel] 错误：jsonl 含 video 题，但 ${video_frame_dir} 为空。" >&2
    echo "[parallel] 请用 playground/data/eval/seed_bench/extract_video_frames.py 抽中间帧，勿丢弃 video。" >&2
    exit 1
  fi
fi

echo "[parallel] SEED diff eval"
echo "[parallel]   MODEL_PATH=${MODEL_PATH}"
echo "[parallel]   NUM_GPUS=${NUM_GPUS} GPU_IDS=${GPU_IDS:-<0..$((NUM_GPUS - 1))>}"
echo "[parallel]   KEEP_TOKENS=${KEEP_TOKENS} FASTV_R=${FASTV_R}"
echo "[parallel]   CKPT=${CKPT}"
echo "[parallel]   lambda_tt=${LAMBDA_TT} stage2_offset=${STAGE2_LAYER_OFFSET} gamma=${STAGE2_DIVERSITY_GAMMA}"

mkdir -p "$(dirname "$MERGED_JSONL")" "$(dirname "$UPLOAD_JSONL")" "$PART_DIR"
rm -f "$PART_DIR"/part_*.jsonl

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
    echo "[parallel] 错误：GPU_IDS 须有 ${NUM_GPUS} 个编号（当前 ${#_GPU_ARR[@]} 个）：${GPU_IDS}" >&2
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
  python -m llava.eval.model_vqa_loader_diff \
    "${_mb[@]}" \
    --model-path "${MODEL_PATH}" \
    --question-file "${QUESTION_FILE}" \
    --image-folder "${IMAGE_FOLDER}" \
    --answers-file "${PART_DIR}/part_${i}.jsonl" \
    --temperature 0 \
    --conv-mode vicuna_v1 \
    --fastv-k "${FASTV_K}" \
    --fastv-r "${FASTV_R}" \
    --fastv-sys-len "${FASTV_SYS_LEN}" \
    --fastv-image-len "${FASTV_IMAGE_LEN}" \
    --fastv-rope-positions-after-prune "${FASTV_ROPE_POSITIONS}" \
    --fastv-rope-table-len "${FASTV_ROPE_TABLE_LEN}" \
    --fastv-diff-lambda-tt "${LAMBDA_TT}" \
    --fastv-diff-stage2-layer-offset "${STAGE2_LAYER_OFFSET}" \
    --fastv-diff-stage2-diversity-gamma "${STAGE2_DIVERSITY_GAMMA}" \
    --num-chunks "${NUM_GPUS}" \
    --chunk-idx "${i}" &
  pids+=($!)
done

wait_fail=0
set +e
for pid in "${pids[@]}"; do
  wait "$pid"
  s=$?
  if [[ $s -ne 0 ]]; then
    wait_fail=$s
    echo "[parallel] worker pid=${pid} exit=${s}" >&2
    break
  fi
done
set -e
if [[ $wait_fail -ne 0 ]]; then
  _parallel_kill_workers
  exit "$wait_fail"
fi
trap - INT TERM

echo "[parallel] 合并到 ${MERGED_JSONL}"
: > "${MERGED_JSONL}"
for j in $(seq 0 $((NUM_GPUS - 1))); do
  cat "${PART_DIR}/part_${j}.jsonl" >> "${MERGED_JSONL}"
done

python scripts/convert_seed_for_submission.py \
  --annotation-file "${ANNOTATION_FILE}" \
  --result-file "${MERGED_JSONL}" \
  --result-upload-file "${UPLOAD_JSONL}"

echo "[parallel] 完成。merge=${MERGED_JSONL} upload=${UPLOAD_JSONL}"
