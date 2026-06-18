#!/usr/bin/env bash
# GQA testdev_balanced 本地算分（LLaVA 修补版 eval，不依赖 sceneGraphs/choices）。
# 用法：
#   bash scripts/gqa_eval/run_eval.sh
#   PREDICTIONS=./playground/data/eval/gqa/data/testdev_balanced_predictions.json bash scripts/gqa_eval/run_eval.sh

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GQADIR="${GQADIR:-${ROOT}/playground/data/eval/gqa/data}"
TIER="${TIER:-testdev_balanced}"
PREDICTIONS="${PREDICTIONS:-${GQADIR}/${TIER}_predictions.json}"

QUESTIONS=""
for candidate in \
  "${GQADIR}/questions1.2/${TIER}_questions.json" \
  "${GQADIR}/${TIER}_questions.json"; do
  if [[ -f "$candidate" ]]; then
    QUESTIONS="$candidate"
    break
  fi
done

if [[ -z "$QUESTIONS" ]]; then
  echo "[gqa-eval] 找不到 ${TIER}_questions.json" >&2
  echo "[gqa-eval] 请从 https://cs.stanford.edu/people/dorarad/gqa/download.html 下载 Questions，" >&2
  echo "[gqa-eval] 放到 ${GQADIR}/questions1.2/ 或 ${GQADIR}/" >&2
  exit 1
fi

if [[ ! -f "$PREDICTIONS" ]]; then
  echo "[gqa-eval] 找不到 predictions: $PREDICTIONS" >&2
  exit 1
fi

echo "[gqa-eval] questions:   $QUESTIONS"
echo "[gqa-eval] predictions: $PREDICTIONS"
python "${ROOT}/scripts/gqa_eval/eval_llava.py" \
  --tier "$TIER" \
  --questions "$QUESTIONS" \
  --predictions "$PREDICTIONS"
