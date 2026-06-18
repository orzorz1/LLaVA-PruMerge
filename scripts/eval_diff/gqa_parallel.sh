#!/usr/bin/env bash
# GQA testdev_balanced：多卡并行 model_vqa_loader_diff，合并后本地 eval。
#   NUM_GPUS=4 bash scripts/eval_diff/gqa_parallel.sh
# 需已按 docs/Evaluation.md 配置 gqa/data（images、questions1.2 等）；算分用 scripts/gqa_eval/eval_llava.py（无需 sceneGraphs）。

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

NUM_GPUS="${NUM_GPUS:-4}"
GPU_IDS="${GPU_IDS:-}"
MODEL_PATH="${MODEL_PATH:-liuhaotian/llava-v1.5-7b}"
MODEL_BASE="${MODEL_BASE:-}"
SPLIT="${SPLIT:-llava_gqa_testdev_balanced}"
CKPT="${CKPT:-llava-v1.5-7b-fastv-diff}"
GQADIR="${GQADIR:-./playground/data/eval/gqa/data}"
MERGED_JSONL="${MERGED_JSONL:-./playground/data/eval/gqa/answers/${SPLIT}/${CKPT}/merge.jsonl}"
PART_DIR="${PART_DIR:-./playground/data/eval/gqa/answers/${SPLIT}/${CKPT}/_fastv_diff_parallel_parts}"
export DISABLE_PRUMERGE=1

FASTV_K="${FASTV_K:-2}"
FASTV_R="${FASTV_R:-0.9}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-0.3}"
STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-1.00}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-absolute}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-1000}"

mkdir -p "$(dirname "$MERGED_JSONL")" "$PART_DIR"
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
    echo "[parallel] 错误：GPU_IDS 须有 ${NUM_GPUS} 个编号" >&2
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
    --question-file "./playground/data/eval/gqa/${SPLIT}.jsonl" \
    --image-folder ./playground/data/eval/gqa/data/images \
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
  if [[ $s -ne 0 ]]; then wait_fail=$s; echo "[parallel] worker exit=${s}"; break; fi
done
set -e
if [[ $wait_fail -ne 0 ]]; then _parallel_kill_workers; exit "$wait_fail"; fi
trap - INT TERM

echo "[parallel] 合并到 ${MERGED_JSONL}"
: > "${MERGED_JSONL}"
for j in $(seq 0 $((NUM_GPUS - 1))); do cat "${PART_DIR}/part_${j}.jsonl" >> "${MERGED_JSONL}"; done

python scripts/convert_gqa_for_eval.py --src "$MERGED_JSONL" --dst "${GQADIR}/testdev_balanced_predictions.json"
bash scripts/gqa_eval/run_eval.sh

echo "[parallel] 完成。"
