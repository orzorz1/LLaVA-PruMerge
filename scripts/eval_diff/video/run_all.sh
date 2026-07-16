#!/usr/bin/env bash
# One-click SparseVLM+ video suite: Video-LLaVA + FastV/diff pruning on the four
# Video-ChatGPT zero-shot QA benchmarks (MSVD / MSRVTT / TGIF / ActivityNet).
#
# Usage examples:
#   bash scripts/eval_diff/video/run_all.sh                          # keep=198 (paper setting)
#   KEEP_TOKENS=512 bash scripts/eval_diff/video/run_all.sh
#   DATASETS="msvd tgif" CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_diff/video/run_all.sh
#   OPENAI_API_KEY=sk-... bash scripts/eval_diff/video/run_all.sh    # + GPT eval
set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

DATASETS="${DATASETS:-msvd msrvtt tgif activitynet}"
KEEP_TOKENS="${KEEP_TOKENS:-198}"

echo "[video-suite] datasets=${DATASETS} keep_tokens=${KEEP_TOKENS}"
FAILED_RUNS=()

for dataset in $DATASETS; do
  script="scripts/eval_diff/video/run_qa_${dataset}.sh"
  if [ ! -f "$script" ]; then
    echo "[video-suite][ERROR] unknown dataset '${dataset}' (no ${script})" >&2
    exit 1
  fi
  echo
  echo "[video-suite] ===== ${dataset} (keep=${KEEP_TOKENS}) ====="
  set +e
  KEEP_TOKENS="$KEEP_TOKENS" bash "$script"
  status=$?
  set -e
  if [ "$status" -eq 130 ] || [ "$status" -eq 143 ]; then
    echo "[video-suite] interrupted at dataset=${dataset}; stopping"
    exit "$status"
  fi
  if [ "$status" -ne 0 ]; then
    echo "[video-suite][WARN] dataset=${dataset} failed with exit=${status}; continuing"
    FAILED_RUNS+=("${dataset}:exit${status}")
  fi
done

echo
if [ "${#FAILED_RUNS[@]}" -ne 0 ]; then
  echo "[video-suite][ERROR] failed runs:"
  printf '  - %s\n' "${FAILED_RUNS[@]}"
  exit 1
fi
echo "[video-suite] all datasets completed"
