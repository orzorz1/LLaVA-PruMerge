#!/usr/bin/env bash
# 多卡并行：与 scripts/eval_fastv/textvqa_parallel.sh 相同结构，入口为 model_vqa_loader_diff。
#
#   NUM_GPUS=4 bash scripts/eval_diff/textvqa_parallel.sh
#
# 指定物理 GPU（逗号分隔，条数须等于 NUM_GPUS），例如四卡 0/1/6/7：
#   NUM_GPUS=4 GPU_IDS=0,1,6,7 bash scripts/eval_diff/textvqa_parallel.sh
#
# 可选：MODEL_PATH, NUM_GPUS, GPU_IDS, DISABLE_PRUMERGE, MERGED_JSONL, PART_DIR
#      FASTV_K, FASTV_R, FASTV_SYS_LEN, FASTV_IMAGE_LEN
#      FASTV_DIFF_LAMBDA_TT, FASTV_DIFF_STAGE2_LAYER_OFFSET, FASTV_DIFF_STAGE2_DIVERSITY_GAMMA

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

NUM_GPUS="${NUM_GPUS:-4}"
GPU_IDS="${GPU_IDS:-}"
MODEL_PATH="${MODEL_PATH:-liuhaotian/llava-v1.5-7b}"
MERGED_JSONL="${MERGED_JSONL:-./playground/data/eval/textvqa/answers/llava-v1.5-7b-fastv-diff.jsonl}"
PART_DIR="${PART_DIR:-./playground/data/eval/textvqa/answers/_fastv_diff_parallel_parts}"
export DISABLE_PRUMERGE=1

# 第一阶段从第几层开始剪枝；对应 FastV 里的 K。
FASTV_K="${FASTV_K:-2}"
# 图像 token 丢弃比例；最终保留数约为 image_len * (1 - FASTV_R)。
FASTV_R="${FASTV_R:-0.9}"
# 图像块前面的系统/文本 token 数；需和实际 prompt 模板匹配。
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
# 视觉 token 总数；LLaVA-1.5 336 分辨率通常为 576。
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
# 双差分里图像内部项 c 的权重：score = lambda_tt * c + r（建议 0.2–0.5）。
LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-0.3}"
# 第二阶段层偏移；第二阶段实际层号 = FASTV_K + offset。若为 0，则关闭第二阶段，直接单阶段压缩。
STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
# diversity-aware greedy 的去重惩罚强度，当前第一、第二阶段共用，越大越避免重复。
STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-1.00}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-absolute}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-1000}"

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

trap '_parallel_kill_workers; echo "[parallel] SIGINT，已终止 worker。"; exit 130' INT
trap '_parallel_kill_workers; echo "[parallel] SIGTERM"; exit 143' TERM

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
  python -m llava.eval.model_vqa_loader_diff \
    --model-path "${MODEL_PATH}" \
    --question-file ./playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl \
    --image-folder ./playground/data/eval/textvqa/train_images \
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
    echo "[parallel] worker pid=${pid} 退出码=${s}"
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
