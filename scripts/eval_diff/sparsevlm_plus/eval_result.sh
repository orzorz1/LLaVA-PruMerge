#!/usr/bin/env bash

set -e

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Load repo-root .env (e.g. OPENAI_API_KEY for the MathVista scorer) without
# overriding variables already set in the environment.
ENV_FILE="${ENV_FILE:-${ROOT}/.env}"
if [[ -f "$ENV_FILE" ]]; then
  echo "[metric] loading env from ${ENV_FILE}"
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%%$'\r'}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    line="${line#export }"
    key="${line%%=*}"
    val="${line#*=}"
    [[ "$line" != *=* || -z "$key" ]] && continue
    # strip surrounding quotes from the value
    val="${val%\"}"; val="${val#\"}"
    val="${val%\'}"; val="${val#\'}"
    # environment takes precedence over .env
    [[ -z "${!key:-}" ]] && export "$key=$val"
  done < "$ENV_FILE"
fi

DATASET_NAME="${DATASET_NAME:?DATASET_NAME is required}"
ANSWERS_FILE="${ANSWERS_FILE:?ANSWERS_FILE is required}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR is required}"
DATA_ROOT="${DATA_ROOT:-playground/data/eval}"
EXPERIMENT="${EXPERIMENT:-$(basename "$OUTPUT_DIR")}"

dataset_lc="$(printf "%s" "$DATASET_NAME" | tr '[:upper:]' '[:lower:]')"
metric_txt="${METRIC_TXT:-${OUTPUT_DIR}/metric.txt}"
metric_json="${METRIC_JSON:-${OUTPUT_DIR}/metric.json}"
mkdir -p "$OUTPUT_DIR"

echo "[metric] dataset=${DATASET_NAME}"
echo "[metric] answers=${ANSWERS_FILE}"
echo "[metric] metric_txt=${metric_txt}"

if [[ ! -f "$ANSWERS_FILE" ]]; then
  echo "[metric][WARN] missing answers file; skip evaluation"
  exit 0
fi

case "$dataset_lc" in
  gqa)
    predictions="${OUTPUT_DIR}/gqa_predictions.json"
    python scripts/convert_gqa_for_eval.py --src "$ANSWERS_FILE" --dst "$predictions"
    GQADIR="${GQADIR:-${DATA_ROOT}/gqa/data}" \
    PREDICTIONS="$predictions" \
    bash scripts/gqa_eval/run_eval.sh | tee "$metric_txt"
    ;;

  pope)
    python llava/eval/eval_pope.py \
      --annotation-dir "${DATA_ROOT}/pope/coco" \
      --question-file "${DATA_ROOT}/pope/llava_pope_test.jsonl" \
      --result-file "$ANSWERS_FILE" | tee "$metric_txt"
    ;;

  mme)
    mme_dir="${DATA_ROOT}/MME"
    mme_answers_dir="${mme_dir}/answers"
    mkdir -p "$mme_answers_dir"
    cp "$ANSWERS_FILE" "${mme_answers_dir}/${EXPERIMENT}.jsonl"
    (
      cd "$mme_dir"
      python convert_answer_to_mme.py --experiment "$EXPERIMENT"
      cd eval_tool
      python calculation.py --results_dir "answers/${EXPERIMENT}"
    ) | tee "$metric_txt"
    ;;

  seed|seed_bench)
    python scripts/convert_seed_for_submission.py \
      --annotation-file "${DATA_ROOT}/seed_bench/SEED-Bench.json" \
      --result-file "$ANSWERS_FILE" \
      --result-upload-file "${OUTPUT_DIR}/seed_upload.jsonl" | tee "$metric_txt"
    ;;

  textvqa)
    python -m llava.eval.eval_textvqa \
      --annotation-file "${DATA_ROOT}/textvqa/TextVQA_0.5.1_val.json" \
      --result-file "$ANSWERS_FILE" | tee "$metric_txt"
    ;;

  mmbench)
    split="${MMBENCH_SPLIT:-mmbench_dev_20230712}"
    tsv="${DATA_ROOT}/mmbench/${split}.tsv"
    upload_dir="${OUTPUT_DIR}/mmbench_upload"
    mkdir -p "$upload_dir"
    python scripts/convert_mmbench_for_submission.py \
      --annotation-file "$tsv" \
      --result-dir "$OUTPUT_DIR" \
      --upload-dir "$upload_dir" \
      --experiment "$EXPERIMENT"
    if python - "$tsv" <<'PY'
import sys
import pandas as pd
cols = pd.read_table(sys.argv[1], nrows=1).columns
raise SystemExit(0 if "answer" in cols else 1)
PY
    then
      python scripts/eval_mmbench_local.py --tsv "$tsv" --result "$ANSWERS_FILE" | tee "$metric_txt"
    else
      echo "[metric][WARN] ${tsv} has no answer column; wrote submission only" | tee "$metric_txt"
    fi
    ;;

  mmmu)
    if [[ -f "$metric_txt" ]]; then
      cat "$metric_txt"
    else
      echo "[metric][WARN] MMMU runner did not produce ${metric_txt}"
    fi
    ;;

  mathvista)
    metadata="${DATA_ROOT}/mathvista/metadata.jsonl"
    if [[ ! -f "$metadata" ]]; then
      echo "[metric][WARN] missing metadata file: ${metadata}; skip evaluation" | tee "$metric_txt"
      exit 0
    fi
    # Official-aligned scorer: extract_answer (GPT) + normalize + safe_equal.
    # Requires OPENAI_API_KEY (optionally OPENAI_BASE_URL / OPENAI_MODEL).
    python scripts/eval_mathvista_official.py \
      --answers-file "$ANSWERS_FILE" \
      --metadata-file "$metadata" \
      --metric-out "$metric_json" | tee "$metric_txt"
    ;;

  ai2d|chartqa|mmstar|mmvp|realworldqa)
    metadata="${DATA_ROOT}/${dataset_lc}/metadata.jsonl"
    if [[ ! -f "$metadata" ]]; then
      echo "[metric][WARN] missing metadata file: ${metadata}; skip evaluation" | tee "$metric_txt"
      exit 0
    fi
    python scripts/eval_sparsevlm_plus_jsonl.py \
      --answers-file "$ANSWERS_FILE" \
      --metadata-file "$metadata" \
      --metric-out "$metric_json" \
      --dataset-name "$dataset_lc" | tee "$metric_txt"
    ;;

  *)
    echo "[metric][WARN] no evaluator registered for dataset=${DATASET_NAME}" | tee "$metric_txt"
    ;;
esac

echo "[metric] done"
