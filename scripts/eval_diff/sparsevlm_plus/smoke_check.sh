#!/usr/bin/env bash
# Smoke-test SparseVLM+ backbone/dataset pairs without keeping eval outputs.
#
# The script runs one sample per backbone/dataset pair and writes only a compact
# TSV report. Temporary answers/logs are created under /tmp and removed on exit.

set -u

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

source scripts/eval_diff/sparsevlm_plus/common.sh

DATA_ROOT="${DATA_ROOT:-playground/data/eval}"
REPORT_FILE="${REPORT_FILE:-work_dirs/sparsevlm_plus/smoke_check_report.tsv}"
ERROR_DIR="${ERROR_DIR:-$(dirname "$REPORT_FILE")/smoke_check_errors}"
SMOKE_MAX_NEW_TOKENS="${SMOKE_MAX_NEW_TOKENS:-1}"
SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-1800}"
SMOKE_BACKBONES="${SMOKE_BACKBONES:-cambrian}"
SMOKE_NUM_CHUNKS="${SMOKE_NUM_CHUNKS:-999999}"
SMOKE_CHUNK_IDX="${SMOKE_CHUNK_IDX:-0}"
SMOKE_GPU_ID="${SMOKE_GPU_ID:-${CUDA_VISIBLE_DEVICES:-0}}"
SMOKE_MMMU_SUBJECTS="${SMOKE_MMMU_SUBJECTS:-acc}"
SMOKE_MMMU_SPLIT="${SMOKE_MMMU_SPLIT:-validation}"
SMOKE_MMMU_DATA_PATH="${SMOKE_MMMU_DATA_PATH:-MMMU/MMMU}"
SMOKE_MMMU_CACHE_DIR="${SMOKE_MMMU_CACHE_DIR:-${DATA_ROOT}/mmmu/hf_cache}"
SMOKE_MMMU_OFFLINE="${SMOKE_MMMU_OFFLINE:-1}"
SMOKE_MMBENCH_SPLIT="${SMOKE_MMBENCH_SPLIT:-mmbench_dev_20230712}"

if ! [[ "${OMP_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then
  export OMP_NUM_THREADS=1
fi

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/sparsevlm_plus_smoke.XXXXXX")"
CURRENT_SMOKE_PID=""
CURRENT_SMOKE_PGID=""

kill_current_smoke() {
  local pid="${CURRENT_SMOKE_PID:-}" pgid="${CURRENT_SMOKE_PGID:-}"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    if [[ -n "$pgid" ]]; then
      kill -TERM -- "-$pgid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      sleep 2
      kill -KILL -- "-$pgid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    else
      kill -TERM "$pid" 2>/dev/null || true
      sleep 2
      kill -KILL "$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
  fi
  CURRENT_SMOKE_PID=""
  CURRENT_SMOKE_PGID=""
}

cleanup() {
  kill_current_smoke
  rm -rf "$TMP_ROOT"
}
handle_interrupt() {
  printf "\n[smoke] interrupted; stopping current worker and exiting\n" >&2
  kill_current_smoke
  exit 130
}
handle_term() {
  printf "\n[smoke] terminated; stopping current worker and exiting\n" >&2
  kill_current_smoke
  exit 143
}
trap cleanup EXIT
trap handle_interrupt INT
trap handle_term TERM

mkdir -p "$(dirname "$REPORT_FILE")" "$ERROR_DIR"
rm -f "$ERROR_DIR"/*.log 2>/dev/null || true
printf "backbone\tdataset\tkeep\tstatus\tdetail\n" > "$REPORT_FILE"

save_error_log() {
  local backbone="$1" dataset="$2" detail="$3" log_file="${4:-}"
  local error_file="${ERROR_DIR}/${backbone}_${dataset}.log"
  {
    printf "=== smoke check failure: %s / %s ===\n\n" "$backbone" "$dataset"
    if [[ -n "$detail" ]]; then
      printf "%s\n\n" "$detail"
    fi
    if [[ -n "$log_file" && -f "$log_file" ]]; then
      printf "=== full log (%s) ===\n" "$log_file"
      cat "$log_file"
    fi
  } > "$error_file"
}

log_result() {
  local backbone="$1" dataset="$2" keep="$3" status="$4" detail="$5" log_file="${6:-}"
  local clean_detail error_file

  if [[ "$status" != "OK" ]]; then
    save_error_log "$backbone" "$dataset" "$detail" "$log_file"
    error_file="${ERROR_DIR}/${backbone}_${dataset}.log"
  fi

  clean_detail="$(printf "%s" "$detail" | tr '\t\r\n' '   ' | sed 's/[[:space:]][[:space:]]*/ /g' | cut -c 1-240)"
  printf "%s\t%s\t%s\t%s\t%s\n" "$backbone" "$dataset" "$keep" "$status" "$clean_detail" >> "$REPORT_FILE"

  if [[ "$status" == "OK" ]]; then
    printf "[smoke] PASS  %-16s %-12s keep=%s\n" "$backbone" "$dataset" "$keep"
  else
    printf "[smoke] FAIL  %-16s %-12s keep=%s\n" "$backbone" "$dataset" "$keep"
    printf "[smoke]       error -> %s\n" "$error_file"
  fi
}

should_run_backbone() {
  local target="$1"
  local item
  for item in $SMOKE_BACKBONES; do
    if [[ "$item" == "$target" ]]; then
      return 0
    fi
  done
  return 1
}

checkpoint_model_type() {
  local model_path="$1"
  local config_path="${model_path}/config.json"
  if [[ ! -f "$config_path" ]]; then
    return 1
  fi
  python -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("model_type", ""))' "$config_path"
}

convllava_vision_tower_dir() {
  local model_path="$1"
  local model_parent
  model_parent="$(dirname "$model_path")"

  printf "%s\n" \
    "${CONVLLAVA_VISION_TOWER:-checkpoints/convllava-convnext-1536}" \
    "checkpoints/convllava-convnext-1536" \
    "checkpoints/ConvLLaVA-ConvNeXt-1536" \
    "checkpoints/ConvLLaVA/ConvLLaVA-ConvNeXt-1536" \
    "${model_parent}/convllava-convnext-1536" \
    "${model_parent}/ConvLLaVA-ConvNeXt-1536" \
    "${model_parent}/ConvLLaVA/ConvLLaVA-ConvNeXt-1536" |
    while IFS= read -r candidate; do
      [[ -z "$candidate" ]] && continue
      if [[ -f "${candidate}/config.json" ]]; then
        printf "%s\n" "$candidate"
        return 0
      fi
    done
}

check_convllava_ready() {
  local model_path="$1" found
  found="$(convllava_vision_tower_dir "$model_path" | head -n 1)"
  if [[ -n "$found" ]]; then
    export CONVLLAVA_VISION_TOWER="$found"
    return 0
  fi
  printf "missing ConvLLaVA ConvNeXt vision tower config.json; expected checkpoints/convllava-convnext-1536/config.json or set CONVLLAVA_VISION_TOWER=/path/to/ConvLLaVA-ConvNeXt-1536"
  return 1
}

check_cambrian_ready() {
  local code_path="${CAMBRIAN_CODE_PATH:-}" status
  if [[ -n "$code_path" && -f "${code_path}/cambrian/model/language_model/cambrian_llama.py" ]]; then
    return 0
  fi
  python - <<'PY' >/dev/null 2>&1
import cambrian.model.language_model.cambrian_llama  # noqa: F401
PY
  status=$?
  if [[ "$status" -eq 0 ]]; then
    return 0
  fi
  printf "missing Cambrian official Python package; install it or set CAMBRIAN_CODE_PATH=/path/to/official/Cambrian"
  return 1
}

print_summary() {
  local total ok fail error_file
  total="$(awk 'END { print NR - 1 }' "$REPORT_FILE")"
  ok="$(awk -F'\t' 'NR > 1 && $4 == "OK" { c++ } END { print c + 0 }' "$REPORT_FILE")"
  fail=$((total - ok))

  printf "\n[smoke] ===== summary (%s/%s passed, %s failed) =====\n" "$ok" "$total" "$fail"
  while IFS=$'\t' read -r backbone dataset keep status detail; do
    [[ "$backbone" == "backbone" ]] && continue
    if [[ "$status" == "OK" ]]; then
      printf "[smoke] PASS  %-16s %-12s keep=%s\n" "$backbone" "$dataset" "$keep"
    else
      printf "[smoke] FAIL  %-16s %-12s keep=%s\n" "$backbone" "$dataset" "$keep"
      error_file="${ERROR_DIR}/${backbone}_${dataset}.log"
      if [[ -f "$error_file" ]]; then
        printf "[smoke]       error -> %s\n" "$error_file"
      else
        printf "[smoke]       %s\n" "$detail"
      fi
    fi
  done < "$REPORT_FILE"

  printf "[smoke] report -> %s\n" "$REPORT_FILE"
  if [[ "$fail" -gt 0 ]]; then
    printf "[smoke] errors -> %s/\n" "$ERROR_DIR"
    return 1
  fi
  return 0
}

calc_r() {
  awk -v keep="$1" -v total="$2" 'BEGIN { printf "%.10f", 1.0 - keep / total }'
}

run_smoke_command() {
  local log_file="$1"
  local status
  shift

  python - "$log_file" "${SMOKE_TIMEOUT:-0}" "$@" <<'PY' &
import os
import signal
import subprocess
import sys

log_file = sys.argv[1]
timeout_arg = sys.argv[2]
cmd = sys.argv[3:]

try:
    timeout = float(timeout_arg) if timeout_arg else 0.0
except ValueError:
    timeout = 0.0
if timeout <= 0:
    timeout = None

proc = None


def stop_child(exit_code: int):
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    raise SystemExit(exit_code)


def handle_term(_signum, _frame):
    stop_child(143)


def handle_int(_signum, _frame):
    stop_child(130)


signal.signal(signal.SIGTERM, handle_term)
signal.signal(signal.SIGINT, handle_int)

with open(log_file, "wb") as log:
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            log.write(f"\n[smoke][ERROR] timeout after {timeout_arg}s\n".encode("utf-8"))
            log.flush()
            stop_child(124)
        if rc < 0:
            raise SystemExit(128 + (-rc))
        raise SystemExit(rc)
    except FileNotFoundError as exc:
        log.write(f"[smoke][ERROR] failed to start command: {exc}\n".encode("utf-8"))
        raise SystemExit(127)
PY
  CURRENT_SMOKE_PID=$!
  CURRENT_SMOKE_PGID=""

  wait "$CURRENT_SMOKE_PID"
  status=$?

  CURRENT_SMOKE_PID=""
  CURRENT_SMOKE_PGID=""
  return "$status"
}

resolve_jsonl_dataset() {
  local dataset="$1"
  local dataset_dir="${DATA_ROOT}/${dataset}"
  local question_file="${dataset_dir}/questions.jsonl"
  local image_folder="${dataset_dir}/images"
  local dataset_lc
  dataset_lc="$(printf "%s" "$dataset" | tr '[:upper:]' '[:lower:]')"

  if [[ ! -f "$question_file" ]]; then
    case "$dataset_lc" in
      gqa)
        question_file="${DATA_ROOT}/gqa/llava_gqa_testdev_balanced.jsonl"
        image_folder="${DATA_ROOT}/gqa/data/images"
        ;;
      pope)
        question_file="${DATA_ROOT}/pope/llava_pope_test.jsonl"
        image_folder="${DATA_ROOT}/pope/val2014"
        ;;
      mme)
        question_file="${DATA_ROOT}/MME/llava_mme.jsonl"
        image_folder="${DATA_ROOT}/MME/MME_Benchmark_release_version"
        ;;
      seed|seed_bench)
        question_file="${DATA_ROOT}/seed_bench/llava-seed-bench.jsonl"
        image_folder="${DATA_ROOT}/seed_bench"
        ;;
      textvqa)
        question_file="${DATA_ROOT}/textvqa/llava_textvqa_val_v051_ocr.jsonl"
        image_folder="${DATA_ROOT}/textvqa/train_images"
        ;;
    esac
  fi

  if [[ ! -f "$question_file" ]]; then
    printf "missing question file: %s" "$question_file"
    return 1
  fi
  if [[ ! -d "$image_folder" ]]; then
    printf "missing image folder: %s" "$image_folder"
    return 1
  fi

  printf "%s|%s" "$question_file" "$image_folder"
}

write_first_jsonl() {
  local src="$1" dst="$2"
  python - "$src" "$dst" <<'PY'
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
with open(src, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "question_id" not in row:
            row["question_id"] = row.get("id", "smoke_0")
        if "text" not in row:
            row["text"] = row.get("question", row.get("query", "Answer the question."))
        if "image" not in row:
            raise SystemExit("first row has no image field")
        with open(dst, "w", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        raise SystemExit(0)
raise SystemExit("empty question file")
PY
}

write_first_tsv() {
  local src="$1" dst="$2"
  python - "$src" "$dst" <<'PY'
import sys
import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
df = pd.read_table(src)
if df.empty:
    raise SystemExit("empty MMBench tsv")
df.head(1).to_csv(dst, sep="\t", index=False)
PY
}

run_jsonl_smoke() {
  local backbone="$1" model_path="$2" model_base="$3" dataset="$4" keep="$5" image_len="$6" schedule="$7" conv_mode="$8" processor_max_pixels="$9"
  local resolved question_file image_folder sample_file answers_file log_file fastv_r status detail

  resolved="$(resolve_jsonl_dataset "$dataset")"
  status=$?
  if [[ "$status" -ne 0 ]]; then
    log_result "$backbone" "$dataset" "$keep" "FAIL" "$resolved"
    return
  fi
  question_file="${resolved%%|*}"
  image_folder="${resolved#*|}"
  sample_file="${TMP_ROOT}/${backbone}_${dataset}_question.jsonl"
  answers_file="${TMP_ROOT}/${backbone}_${dataset}_answers.jsonl"
  log_file="${TMP_ROOT}/${backbone}_${dataset}.log"

  detail="$(write_first_jsonl "$question_file" "$sample_file" 2>&1)"
  status=$?
  if [[ "$status" -ne 0 ]]; then
    log_result "$backbone" "$dataset" "$keep" "FAIL" "$detail"
    return
  fi

  fastv_r="$(calc_r "$keep" "$image_len")"
  set +e
  run_smoke_command "$log_file" env CUDA_VISIBLE_DEVICES="$SMOKE_GPU_ID" CAMBRIAN_CODE_PATH="${CAMBRIAN_CODE_PATH:-}" python -m llava.eval.model_vqa_loader_hf_diff \
    --model-path "$model_path" \
    ${model_base:+--model-base "$model_base"} \
    --question-file "$sample_file" \
    --image-folder "$image_folder" \
    --answers-file "$answers_file" \
    --temperature 0 \
    --num_beams 1 \
    --max_new_tokens "$SMOKE_MAX_NEW_TOKENS" \
    --fastv-k 2 \
    --fastv-r "$fastv_r" \
    --fastv-sys-len 35 \
    --fastv-image-len "$image_len" \
    --fastv-prune-schedule "$schedule" \
    --fastv-rope-positions-after-prune absolute \
    --fastv-rope-table-len 1000 \
    --fastv-diff-lambda-tt 1.0 \
    --fastv-diff-stage2-layer-offset 2 \
    --fastv-diff-stage2-diversity-gamma 3.0 \
    ${processor_max_pixels:+--processor-max-pixels "$processor_max_pixels"}
  status=$?
  set +e

  if [[ "$status" -eq 0 && -s "$answers_file" ]]; then
    log_result "$backbone" "$dataset" "$keep" "OK" "one-sample inference passed"
  else
    detail="$(tail -40 "$log_file" 2>/dev/null || true)"
    if [[ "$status" -eq 124 ]]; then
      detail="timeout after ${SMOKE_TIMEOUT}s; ${detail}"
    fi
    log_result "$backbone" "$dataset" "$keep" "FAIL" "exit=${status}; ${detail}" "$log_file"
  fi
}

run_native_jsonl_smoke() {
  local backbone="$1" model_path="$2" model_base="$3" dataset="$4" keep="$5" image_len="$6" schedule="$7" conv_mode="$8"
  local resolved question_file image_folder sample_file answers_file log_file fastv_r status detail

  resolved="$(resolve_jsonl_dataset "$dataset")"
  status=$?
  if [[ "$status" -ne 0 ]]; then
    log_result "$backbone" "$dataset" "$keep" "FAIL" "$resolved"
    return
  fi
  question_file="${resolved%%|*}"
  image_folder="${resolved#*|}"
  sample_file="${TMP_ROOT}/${backbone}_${dataset}_question.jsonl"
  answers_file="${TMP_ROOT}/${backbone}_${dataset}_answers.jsonl"
  log_file="${TMP_ROOT}/${backbone}_${dataset}.log"

  detail="$(write_first_jsonl "$question_file" "$sample_file" 2>&1)"
  status=$?
  if [[ "$status" -ne 0 ]]; then
    log_result "$backbone" "$dataset" "$keep" "FAIL" "$detail"
    return
  fi

  fastv_r="$(calc_r "$keep" "$image_len")"
  set +e
  run_smoke_command "$log_file" env CUDA_VISIBLE_DEVICES="$SMOKE_GPU_ID" CONVLLAVA_VISION_TOWER="${CONVLLAVA_VISION_TOWER:-checkpoints/convllava-convnext-1536}" CAMBRIAN_CODE_PATH="${CAMBRIAN_CODE_PATH:-}" python -m llava.eval.model_vqa_loader_diff \
    --model-path "$model_path" \
    ${model_base:+--model-base "$model_base"} \
    --question-file "$sample_file" \
    --image-folder "$image_folder" \
    --answers-file "$answers_file" \
    --conv-mode "$conv_mode" \
    --temperature 0 \
    --num_beams 1 \
    --max_new_tokens "$SMOKE_MAX_NEW_TOKENS" \
    --fastv-k 2 \
    --fastv-r "$fastv_r" \
    --fastv-sys-len 35 \
    --fastv-image-len "$image_len" \
    --fastv-prune-schedule "$schedule" \
    --fastv-rope-positions-after-prune absolute \
    --fastv-rope-table-len 1000 \
    --fastv-diff-lambda-tt 1.0 \
    --fastv-diff-stage2-layer-offset 2 \
    --fastv-diff-stage2-diversity-gamma 3.0
  status=$?
  set +e

  if [[ "$status" -eq 0 && -s "$answers_file" ]]; then
    log_result "$backbone" "$dataset" "$keep" "OK" "one-sample native inference passed"
  else
    detail="$(tail -40 "$log_file" 2>/dev/null || true)"
    if [[ "$status" -eq 124 ]]; then
      detail="timeout after ${SMOKE_TIMEOUT}s; ${detail}"
    fi
    log_result "$backbone" "$dataset" "$keep" "FAIL" "exit=${status}; ${detail}" "$log_file"
  fi
}

run_mmmu_smoke() {
  local backbone="$1" model_path="$2" model_base="$3" dataset="$4" keep="$5" image_len="$6" schedule="$7" conv_mode="$8"
  local answers_file raw_file log_file fastv_r status detail
  answers_file="${TMP_ROOT}/${backbone}_${dataset}_predictions.json"
  raw_file="${TMP_ROOT}/${backbone}_${dataset}_raw.jsonl"
  log_file="${TMP_ROOT}/${backbone}_${dataset}.log"
  fastv_r="$(calc_r "$keep" "$image_len")"

  set +e
  run_smoke_command "$log_file" env HF_DATASETS_OFFLINE="$SMOKE_MMMU_OFFLINE" CUDA_VISIBLE_DEVICES="$SMOKE_GPU_ID" CONVLLAVA_VISION_TOWER="${CONVLLAVA_VISION_TOWER:-checkpoints/convllava-convnext-1536}" CAMBRIAN_CODE_PATH="${CAMBRIAN_CODE_PATH:-}" python llava/eval/model_vqa_mmmu_diff.py \
    --model-path "$model_path" \
    ${model_base:+--model-base "$model_base"} \
    --data-path "$SMOKE_MMMU_DATA_PATH" \
    --split "$SMOKE_MMMU_SPLIT" \
    --subjects "$SMOKE_MMMU_SUBJECTS" \
    --cache-dir "$SMOKE_MMMU_CACHE_DIR" \
    --answers-file "$answers_file" \
    --raw-answers-file "$raw_file" \
    --conv-mode "$conv_mode" \
    --num-chunks "$SMOKE_NUM_CHUNKS" \
    --chunk-idx "$SMOKE_CHUNK_IDX" \
    --temperature 0 \
    --max_new_tokens "$SMOKE_MAX_NEW_TOKENS" \
    --multi-image-mode grid \
    --fastv-k 2 \
    --fastv-r "$fastv_r" \
    --fastv-sys-len 35 \
    --fastv-image-len "$image_len" \
    --fastv-prune-schedule "$schedule" \
    --fastv-rope-positions-after-prune absolute \
    --fastv-rope-table-len 1000 \
    --fastv-diff-lambda-tt 1.0 \
    --fastv-diff-stage2-layer-offset 2 \
    --fastv-diff-stage2-diversity-gamma 3.0
  status=$?
  set +e

  if [[ "$status" -eq 0 && -s "$answers_file" ]]; then
    log_result "$backbone" "$dataset" "$keep" "OK" "one-sample MMMU inference passed"
  else
    detail="$(tail -40 "$log_file" 2>/dev/null || true)"
    if [[ "$status" -eq 124 ]]; then
      detail="timeout after ${SMOKE_TIMEOUT}s; ${detail}"
    fi
    log_result "$backbone" "$dataset" "$keep" "FAIL" "exit=${status}; ${detail}" "$log_file"
  fi
}

run_mmbench_smoke() {
  local backbone="$1" model_path="$2" model_base="$3" dataset="$4" keep="$5" image_len="$6" schedule="$7" conv_mode="$8"
  local source_tsv sample_tsv answers_file log_file fastv_r status detail
  source_tsv="${DATA_ROOT}/mmbench/${SMOKE_MMBENCH_SPLIT}.tsv"
  sample_tsv="${TMP_ROOT}/${backbone}_${dataset}.tsv"
  answers_file="${TMP_ROOT}/${backbone}_${dataset}_answers.jsonl"
  log_file="${TMP_ROOT}/${backbone}_${dataset}.log"

  if [[ ! -f "$source_tsv" ]]; then
    log_result "$backbone" "$dataset" "$keep" "FAIL" "missing MMBench tsv: ${source_tsv}"
    return
  fi

  detail="$(write_first_tsv "$source_tsv" "$sample_tsv" 2>&1)"
  status=$?
  if [[ "$status" -ne 0 ]]; then
    log_result "$backbone" "$dataset" "$keep" "FAIL" "$detail"
    return
  fi

  fastv_r="$(calc_r "$keep" "$image_len")"
  set +e
  run_smoke_command "$log_file" env CUDA_VISIBLE_DEVICES="$SMOKE_GPU_ID" CONVLLAVA_VISION_TOWER="${CONVLLAVA_VISION_TOWER:-checkpoints/convllava-convnext-1536}" CAMBRIAN_CODE_PATH="${CAMBRIAN_CODE_PATH:-}" python llava/eval/model_vqa_mmbench_diff.py \
    --model-path "$model_path" \
    ${model_base:+--model-base "$model_base"} \
    --question-file "$sample_tsv" \
    --answers-file "$answers_file" \
    --single-pred-prompt \
    --temperature 0 \
    --conv-mode "$conv_mode" \
    --fastv-k 2 \
    --fastv-r "$fastv_r" \
    --fastv-sys-len 35 \
    --fastv-image-len "$image_len" \
    --fastv-prune-schedule "$schedule" \
    --fastv-rope-positions-after-prune absolute \
    --fastv-rope-table-len 1000 \
    --fastv-diff-lambda-tt 1.0 \
    --fastv-diff-stage2-layer-offset 2 \
    --fastv-diff-stage2-diversity-gamma 3.0
  status=$?
  set +e

  if [[ "$status" -eq 0 && -s "$answers_file" ]]; then
    log_result "$backbone" "$dataset" "$keep" "OK" "one-sample MMBench inference passed"
  else
    detail="$(tail -40 "$log_file" 2>/dev/null || true)"
    if [[ "$status" -eq 124 ]]; then
      detail="timeout after ${SMOKE_TIMEOUT}s; ${detail}"
    fi
    log_result "$backbone" "$dataset" "$keep" "FAIL" "exit=${status}; ${detail}" "$log_file"
  fi
}

run_pair() {
  local backbone="$1" model_path="$2" model_base="$3" dataset="$4" keep="$5" image_len="$6" conv_mode="$7" processor_max_pixels="${8:-}"
  local schedule dataset_lc model_type
  schedule="$(sparsevlm_prune_schedule "$backbone" "$keep")"
  dataset_lc="$(printf "%s" "$dataset" | tr '[:upper:]' '[:lower:]')"
  printf "[smoke] RUN   %-16s %-12s keep=%s schedule=%s timeout=%ss\n" "$backbone" "$dataset" "$keep" "$schedule" "$SMOKE_TIMEOUT"
  if [[ "$backbone" == "llava_onevision" ]]; then
    model_type="$(checkpoint_model_type "$model_path" 2>/dev/null || true)"
    if [[ "$model_type" == "llava" || "$model_type" == "llava_qwen" ]]; then
      log_result "$backbone" "$dataset" "$keep" "FAIL" "unsupported original LLaVA-NeXT llava_qwen checkpoint at ${model_path}; use llava-hf/llava-onevision-qwen2-7b-ov-hf or a dedicated adapter"
      return
    fi
  fi
  if [[ "$backbone" == "llava_16" ]]; then
    model_type="$(checkpoint_model_type "$model_path" 2>/dev/null || true)"
    if [[ "$model_type" == "llava" || "$model_type" == "llava_llama" ]]; then
      log_result "$backbone" "$dataset" "$keep" "FAIL" "unsupported original liuhaotian LLaVA-1.6 checkpoint at ${model_path}; use the Transformers-native llava-hf/llava-v1.6-34b-hf (model_type=llava_next)"
      return
    fi
  fi
  case "$dataset_lc" in
    mmmu)
      run_mmmu_smoke "$backbone" "$model_path" "$model_base" "$dataset" "$keep" "$image_len" "$schedule" "$conv_mode"
      ;;
    mmbench)
      run_mmbench_smoke "$backbone" "$model_path" "$model_base" "$dataset" "$keep" "$image_len" "$schedule" "$conv_mode"
      ;;
    *)
      if [[ "$backbone" == "convllava" || "$backbone" == "cambrian" ]]; then
        run_native_jsonl_smoke "$backbone" "$model_path" "$model_base" "$dataset" "$keep" "$image_len" "$schedule" "$conv_mode"
      else
        run_jsonl_smoke "$backbone" "$model_path" "$model_base" "$dataset" "$keep" "$image_len" "$schedule" "$conv_mode" "$processor_max_pixels"
      fi
      ;;
  esac
}

QWEN25_VL_MODEL_PATH="${QWEN25_VL_MODEL_PATH:-checkpoints/qwen2.5-vl-7b-instruct}"
LLAVA_ONEVISION_MODEL_PATH="${LLAVA_ONEVISION_MODEL_PATH:-checkpoints/llava-onevision-qwen2-7b-ov-hf}"
LLAVA_16_MODEL_PATH="${LLAVA_16_MODEL_PATH:-checkpoints/llava-v1.6-34b-hf}"
CONVLLAVA_MODEL_PATH="${CONVLLAVA_MODEL_PATH:-checkpoints/convllava-7b}"
CAMBRIAN_MODEL_PATH="${CAMBRIAN_MODEL_PATH:-checkpoints/cambrian-13b}"

QWEN25_VL_DATASETS="${QWEN25_VL_DATASETS:-mathvista mmstar ai2d pope gqa}"
LLAVA_ONEVISION_DATASETS="${LLAVA_ONEVISION_DATASETS:-mmstar mme ai2d gqa seed}"
LLAVA_16_DATASETS="${LLAVA_16_DATASETS:-pope seed textvqa gqa}"
CONVLLAVA_DATASETS="${CONVLLAVA_DATASETS:-realworldqa mmmu textvqa seed}"
CAMBRIAN_DATASETS="${CAMBRIAN_DATASETS:-mmvp mathvista chartqa mmbench}"

if should_run_backbone qwen25_vl; then
  for dataset in $QWEN25_VL_DATASETS; do
    run_pair qwen25_vl "$QWEN25_VL_MODEL_PATH" "${QWEN25_VL_MODEL_BASE:-}" "$dataset" "${QWEN25_VL_KEEP:-256}" 1296 processor_chat_template "${QWEN25_VL_PROCESSOR_MAX_PIXELS:-1016064}"
  done
fi

if should_run_backbone llava_onevision; then
  for dataset in $LLAVA_ONEVISION_DATASETS; do
    run_pair llava_onevision "$LLAVA_ONEVISION_MODEL_PATH" "${LLAVA_ONEVISION_MODEL_BASE:-}" "$dataset" "${LLAVA_ONEVISION_KEEP:-146}" 729 processor_chat_template "${LLAVA_ONEVISION_PROCESSOR_MAX_PIXELS:-}"
  done
fi

if should_run_backbone llava_16; then
  for dataset in $LLAVA_16_DATASETS; do
    run_pair llava_16 "$LLAVA_16_MODEL_PATH" "${LLAVA_16_MODEL_BASE:-}" "$dataset" "${LLAVA_16_KEEP:-128}" 1176 processor_chat_template "${LLAVA_16_PROCESSOR_MAX_PIXELS:-}"
  done
fi

if should_run_backbone convllava; then
  convllava_preflight="$(check_convllava_ready "$CONVLLAVA_MODEL_PATH")"
  if [[ "$?" -ne 0 ]]; then
    for dataset in $CONVLLAVA_DATASETS; do
      log_result convllava "$dataset" "${CONVLLAVA_KEEP:-64}" "FAIL" "$convllava_preflight"
    done
  else
    for dataset in $CONVLLAVA_DATASETS; do
      run_pair convllava "$CONVLLAVA_MODEL_PATH" "${CONVLLAVA_MODEL_BASE:-}" "$dataset" "${CONVLLAVA_KEEP:-64}" 576 vicuna_v1 "${CONVLLAVA_PROCESSOR_MAX_PIXELS:-}"
    done
  fi
fi

if should_run_backbone cambrian; then
  cambrian_preflight="$(check_cambrian_ready)"
  if [[ "$?" -ne 0 ]]; then
    for dataset in $CAMBRIAN_DATASETS; do
      log_result cambrian "$dataset" "${CAMBRIAN_KEEP:-64}" "FAIL" "$cambrian_preflight"
    done
  else
    for dataset in $CAMBRIAN_DATASETS; do
      run_pair cambrian "$CAMBRIAN_MODEL_PATH" "${CAMBRIAN_MODEL_BASE:-}" "$dataset" "${CAMBRIAN_KEEP:-64}" 576 vicuna_v1 "${CAMBRIAN_PROCESSOR_MAX_PIXELS:-}"
    done
  fi
fi

print_summary
exit $?
