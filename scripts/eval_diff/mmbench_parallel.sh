#!/usr/bin/env bash
# MMBench 英文：多卡 model_vqa_mmbench_diff。

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

NUM_GPUS="${NUM_GPUS:-4}"
GPU_IDS="${GPU_IDS:-}"
MODEL_PATH="${MODEL_PATH:-liuhaotian/llava-v1.5-7b}"
MODEL_BASE="${MODEL_BASE:-}"
MODEL_SIZE="${MODEL_SIZE:-7b}"
SPLIT="${SPLIT:-mmbench_dev_20230712}"
EXPERIMENT="${EXPERIMENT:-llava-v1.5-${MODEL_SIZE}-fastv-diff}"
MERGED_JSONL="${MERGED_JSONL:-./playground/data/eval/mmbench/answers/${SPLIT}/${EXPERIMENT}.jsonl}"
PART_DIR="${PART_DIR:-./playground/data/eval/mmbench/answers/${SPLIT}/_fastv_diff_parallel_parts}"
export DISABLE_PRUMERGE=1

FASTV_K="${FASTV_K:-2}"
FASTV_R="${FASTV_R:-0.9}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-0.3}"
STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-3.00}"
FASTV_ROPE_POSITIONS="${FASTV_ROPE_POSITIONS:-absolute}"
FASTV_ROPE_TABLE_LEN="${FASTV_ROPE_TABLE_LEN:-1000}"
FASTV_PRUNE_LAYERS="${FASTV_PRUNE_LAYERS:-}"
FASTV_PRUNE_SCHEDULE="${FASTV_PRUNE_SCHEDULE:-}"

mkdir -p "$(dirname "$MERGED_JSONL")" "$PART_DIR" "playground/data/eval/mmbench/answers_upload/${SPLIT}"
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
_prune_layers=()
[[ -n "$FASTV_PRUNE_LAYERS" ]] && _prune_layers=(--fastv-prune-layers "$FASTV_PRUNE_LAYERS")
_prune_schedule=()
[[ -n "$FASTV_PRUNE_SCHEDULE" ]] && _prune_schedule=(--fastv-prune-schedule "$FASTV_PRUNE_SCHEDULE")

for i in $(seq 0 $((NUM_GPUS - 1))); do
  if [[ -n "$GPU_IDS" ]]; then
    export CUDA_VISIBLE_DEVICES="${_GPU_ARR[$i]// /}"
  else
    export CUDA_VISIBLE_DEVICES=$i
  fi
  echo "[parallel] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} chunk ${i}/${NUM_GPUS}"
  python "$ROOT/llava/eval/model_vqa_mmbench_diff.py" \
    "${_mb[@]}" \
    --model-path "${MODEL_PATH}" \
    --question-file "./playground/data/eval/mmbench/${SPLIT}.tsv" \
    --answers-file "${PART_DIR}/part_${i}.jsonl" \
    --single-pred-prompt \
    --temperature 0 \
    --conv-mode vicuna_v1 \
    --fastv-k "${FASTV_K}" \
    --fastv-r "${FASTV_R}" \
    --fastv-sys-len "${FASTV_SYS_LEN}" \
    --fastv-image-len "${FASTV_IMAGE_LEN}" \
    "${_prune_layers[@]}" \
    "${_prune_schedule[@]}" \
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

# 与 MERGED_JSONL 同目录（避免 SPLIT 与自定义 MERGED_JSONL 路径不一致时找不到 jsonl）
RESULT_DIR="$(cd "$(dirname "$MERGED_JSONL")" && pwd)"
python scripts/convert_mmbench_for_submission.py \
  --annotation-file "./playground/data/eval/mmbench/${SPLIT}.tsv" \
  --result-dir "${RESULT_DIR}" \
  --upload-dir "./playground/data/eval/mmbench/answers_upload/${SPLIT}" \
  --experiment "${EXPERIMENT}"

MMBENCH_TSV="./playground/data/eval/mmbench/${SPLIT}.tsv"
METRIC_TXT="${METRIC_TXT:-${MERGED_JSONL%.jsonl}_metric.txt}"

if [[ -f "${MMBENCH_TSV}" ]] && python - "${MMBENCH_TSV}" <<'PY'
import sys
import pandas as pd

tsv = sys.argv[1]
cols = pd.read_table(tsv, nrows=1).columns
raise SystemExit(0 if "answer" in cols else 1)
PY
then
  echo "[parallel] 本地评测：${MMBENCH_TSV}"
  python scripts/eval_mmbench_local.py \
    --tsv "${MMBENCH_TSV}" \
    --result "${MERGED_JSONL}" | tee "${METRIC_TXT}"
else
  echo "[parallel] 跳过本地评测（${MMBENCH_TSV} 无 answer 列或未找到 TSV）" >&2
fi

echo "[parallel] 完成。"
