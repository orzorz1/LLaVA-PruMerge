#!/usr/bin/env bash
# VizWiz：多卡并行 model_vqa_loader_diff，合并后生成 EvalAI 上传文件。
#   NUM_GPUS=4 bash scripts/eval_diff/vizwiz_parallel.sh

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

NUM_GPUS="${NUM_GPUS:-4}"
GPU_IDS="${GPU_IDS:-}"
MODEL_PATH="${MODEL_PATH:-liuhaotian/llava-v1.5-7b}"
MODEL_BASE="${MODEL_BASE:-}"
MERGED_JSONL="${MERGED_JSONL:-./playground/data/eval/vizwiz/answers/llava-v1.5-7b-fastv-diff.jsonl}"
UPLOAD_JSON="${UPLOAD_JSON:-./playground/data/eval/vizwiz/answers_upload/llava-v1.5-7b-fastv-diff.json}"
PART_DIR="${PART_DIR:-./playground/data/eval/vizwiz/answers/_fastv_diff_parallel_parts}"
export DISABLE_PRUMERGE=1

FASTV_K="${FASTV_K:-2}"
FASTV_R="${FASTV_R:-0.5556}"
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-0.3}"
STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-1.00}"

mkdir -p "$(dirname "$MERGED_JSONL")" "$(dirname "$UPLOAD_JSON")" "$PART_DIR"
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
    --question-file ./playground/data/eval/vizwiz/llava_test.jsonl \
    --image-folder ./playground/data/eval/vizwiz/test \
    --answers-file "${PART_DIR}/part_${i}.jsonl" \
    --temperature 0 \
    --conv-mode vicuna_v1 \
    --fastv-k "${FASTV_K}" \
    --fastv-r "${FASTV_R}" \
    --fastv-sys-len "${FASTV_SYS_LEN}" \
    --fastv-image-len "${FASTV_IMAGE_LEN}" \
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

python scripts/convert_vizwiz_for_submission.py \
  --annotation-file ./playground/data/eval/vizwiz/llava_test.jsonl \
  --result-file "${MERGED_JSONL}" \
  --result-upload-file "${UPLOAD_JSON}"

VQA_GT_FILE="${VQA_GT_FILE:-./playground/data/eval/vizwiz/VQA_test.json}"
METRIC_TXT="${METRIC_TXT:-${MERGED_JSONL%.jsonl}_metric.txt}"
EVAL_REPORT="${EVAL_REPORT:-${MERGED_JSONL%.jsonl}_eval_report.json}"

if [[ -f "${VQA_GT_FILE}" ]]; then
  echo "[parallel] 本地评测：${VQA_GT_FILE}"
  TQDM_DISABLE=1 python playground/data/eval/vizwiz/eval_vqa.py \
    --gt-file "${VQA_GT_FILE}" \
    --result-file "${UPLOAD_JSON}" \
    --split test \
    --save-report "${EVAL_REPORT}" | tee "${METRIC_TXT}"
else
  echo "[parallel] 未找到 ${VQA_GT_FILE}，跳过本地准确率（可将 VQA_test.json 放到 playground/data/eval/vizwiz/）" >&2
fi

echo "[parallel] 完成。上传：${UPLOAD_JSON}"
