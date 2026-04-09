#!/usr/bin/env bash
# 多卡并行：PruMerge LoRA 做 TextVQA 评测。
#
# 用法（在项目根目录）：
#   NUM_GPUS=4 bash scripts/v1_5/eval/textvqa_parallel.sh
# 指定物理 GPU（逗号分隔，条数须等于 NUM_GPUS），例如四卡 0/1/6/7：
#   NUM_GPUS=4 GPU_IDS=0,1,6,7 bash scripts/v1_5/eval/textvqa_parallel.sh
#
# 可选环境变量：
#   MODEL_BASE, MODEL_PATH, NUM_GPUS, GPU_IDS, MERGED_JSONL, PART_DIR

set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

NUM_GPUS="${NUM_GPUS:-4}"
GPU_IDS="${GPU_IDS:-}"
MODEL_BASE="${MODEL_BASE:-lmsys/vicuna-7b-v1.5}"
MODEL_PATH="${MODEL_PATH:-checkpoints/llava-v1.5-7b-lora-prunemerge}"
MERGED_JSONL="${MERGED_JSONL:-./playground/data/eval/textvqa/answers/llava-v1.5-7b.jsonl}"
PART_DIR="${PART_DIR:-./playground/data/eval/textvqa/answers/_v1_5_parallel_parts}"

mkdir -p "$PART_DIR"
rm -f "$PART_DIR"/part_*.jsonl

pids=()

_parallel_kill_workers() {
  local p
  for p in "${pids[@]:-}"; do
    if kill -0 "$p" 2>/dev/null; then
      kill -TERM "$p" 2>/dev/null || true
    fi
  done
  for p in "${pids[@]:-}"; do
    wait "$p" 2>/dev/null || true
  done
}

trap '_parallel_kill_workers; echo "[parallel] 已发送 SIGTERM 给所有 worker 并退出。"; exit 130' INT
trap '_parallel_kill_workers; echo "[parallel] 已发送 SIGTERM 给所有 worker（SIGTERM）"; exit 143' TERM

if [[ -n "$GPU_IDS" ]]; then
  IFS=',' read -ra _GPU_ARR <<< "$GPU_IDS"
  if [[ ${#_GPU_ARR[@]} -ne "$NUM_GPUS" ]]; then
    echo "[parallel] 错误：GPU_IDS 须有 ${NUM_GPUS} 个 GPU 编号（当前 ${#_GPU_ARR[@]} 个）：${GPU_IDS}" >&2
    exit 1
  fi
fi

for i in $(seq 0 $((NUM_GPUS - 1))); do
  if [[ -n "$GPU_IDS" ]]; then
    _PHYS="${_GPU_ARR[$i]}"
    export CUDA_VISIBLE_DEVICES="${_PHYS// /}"
  else
    export CUDA_VISIBLE_DEVICES=$i
  fi
  echo "[parallel] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}  chunk ${i}/${NUM_GPUS}"
  python -m llava.eval.model_vqa_loader \
    --model-base "${MODEL_BASE}" \
    --model-path "${MODEL_PATH}" \
    --question-file ./playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl \
    --image-folder ./playground/data/eval/textvqa/train_images \
    --answers-file "${PART_DIR}/part_${i}.jsonl" \
    --temperature 0 \
    --conv-mode vicuna_v1 \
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
    echo "[parallel] worker pid=${pid} 退出码=${s}，正在终止其余 worker..."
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
for i in $(seq 0 $((NUM_GPUS - 1))); do
  cat "${PART_DIR}/part_${i}.jsonl" >> "${MERGED_JSONL}"
done

python -m llava.eval.eval_textvqa \
  --annotation-file ./playground/data/eval/textvqa/TextVQA_0.5.1_val.json \
  --result-file "${MERGED_JSONL}"

echo "[parallel] 完成。"
