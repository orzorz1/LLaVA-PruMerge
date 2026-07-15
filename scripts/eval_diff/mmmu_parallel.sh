#!/usr/bin/env bash
# MMMU validation/test evaluation for FastV + diff/PruMerge.

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

NUM_GPUS="${NUM_GPUS:-4}"
GPU_IDS="${GPU_IDS:-}"
MODEL_PATH="${MODEL_PATH:-liuhaotian/llava-v1.5-7b}"
MODEL_BASE="${MODEL_BASE:-}"
MODEL_SIZE="${MODEL_SIZE:-7b}"
DATA_PATH="${DATA_PATH:-MMMU/MMMU}"
SPLIT="${SPLIT:-validation}"
SUBJECTS="${SUBJECTS:-ALL}"
CACHE_DIR="${CACHE_DIR:-./playground/data/eval/mmmu/hf_cache}"
EXPERIMENT="${EXPERIMENT:-llava-v1.5-${MODEL_SIZE}-fastv-diff}"
OUT_DIR="${OUT_DIR:-./playground/data/eval/mmmu/answers/${SPLIT}/${EXPERIMENT}}"
PART_DIR="${PART_DIR:-${OUT_DIR}/_parts}"
MERGED_JSON="${MERGED_JSON:-${OUT_DIR}/predictions.json}"
RAW_JSONL="${RAW_JSONL:-${OUT_DIR}/raw_responses.jsonl}"
METRIC_JSON="${METRIC_JSON:-${OUT_DIR}/metric.json}"
METRIC_TXT="${METRIC_TXT:-${OUT_DIR}/metric.txt}"
export DISABLE_PRUMERGE="${DISABLE_PRUMERGE:-1}"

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
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MULTI_IMAGE_MODE="${MULTI_IMAGE_MODE:-grid}"

mkdir -p "$PART_DIR" "$OUT_DIR"
rm -f "$PART_DIR"/part_*.json "$PART_DIR"/part_*.jsonl "$MERGED_JSON" "$RAW_JSONL"

# Pre-generate the HF dataset cache serially before spawning workers.
# Concurrent load_dataset generation from N workers races on the cache
# filelocks and can deadlock silently mid-subject.
echo "[parallel] warming MMMU dataset cache (single process)"
python - "$DATA_PATH" "$SPLIT" "$SUBJECTS" "$CACHE_DIR" <<'PY'
import sys
sys.path.insert(0, ".")
from llava.eval.mmmu_utils import load_mmmu_dataset, parse_subjects

data_path, split, subjects, cache_dir = sys.argv[1:5]
load_mmmu_dataset(data_path, split, parse_subjects(subjects), cache_dir=cache_dir)
print("[parallel] dataset cache ready")
PY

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
  python "$ROOT/llava/eval/model_vqa_mmmu_diff.py" \
    "${_mb[@]}" \
    --model-path "$MODEL_PATH" \
    --data-path "$DATA_PATH" \
    --split "$SPLIT" \
    --subjects "$SUBJECTS" \
    --cache-dir "$CACHE_DIR" \
    --answers-file "${PART_DIR}/part_${i}.json" \
    --raw-answers-file "${PART_DIR}/part_${i}.jsonl" \
    --temperature 0 \
    --conv-mode vicuna_v1 \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --multi-image-mode "$MULTI_IMAGE_MODE" \
    --fastv-k "$FASTV_K" \
    --fastv-r "$FASTV_R" \
    --fastv-sys-len "$FASTV_SYS_LEN" \
    --fastv-image-len "$FASTV_IMAGE_LEN" \
    "${_prune_layers[@]}" \
    "${_prune_schedule[@]}" \
    --fastv-rope-positions-after-prune "$FASTV_ROPE_POSITIONS" \
    --fastv-rope-table-len "$FASTV_ROPE_TABLE_LEN" \
    --fastv-diff-lambda-tt "$LAMBDA_TT" \
    --fastv-diff-stage2-layer-offset "$STAGE2_LAYER_OFFSET" \
    --fastv-diff-stage2-diversity-gamma "$STAGE2_DIVERSITY_GAMMA" \
    --num-chunks "$NUM_GPUS" \
    --chunk-idx "$i" &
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

python - "$MERGED_JSON" "$PART_DIR"/part_*.json <<'PY'
import json
import sys

out_path = sys.argv[1]
merged = {}
for path in sys.argv[2:]:
    with open(path, "r", encoding="utf-8") as f:
        merged.update(json.load(f))
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(merged, f, indent=2, ensure_ascii=False)
print(f"[parallel] merged {len(merged)} predictions -> {out_path}")
PY

: > "$RAW_JSONL"
for j in $(seq 0 $((NUM_GPUS - 1))); do
  cat "${PART_DIR}/part_${j}.jsonl" >> "$RAW_JSONL"
done

python "$ROOT/llava/eval/eval_mmmu.py" \
  --output-path "$MERGED_JSON" \
  --data-path "$DATA_PATH" \
  --split "$SPLIT" \
  --subjects "$SUBJECTS" \
  --cache-dir "$CACHE_DIR" \
  --result-path "$METRIC_JSON" | tee "$METRIC_TXT"

echo "[parallel] 完成：${OUT_DIR}"
