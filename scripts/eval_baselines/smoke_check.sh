#!/usr/bin/env bash
# Static smoke check for the SparseVLM+ baseline suite (no GPU / no model load).
#
# Verifies, without running any model:
#   1. every suite .sh parses (bash -n) and sources common.sh;
#   2. common.sh exposes the schedule functions and returns a value for every
#      (backbone, keep) the suites actually request;
#   3. every ENTRY_MODULE the runners dispatch to exists as a Python file and
#      imports (ast.parse) cleanly;
#   4. the runner dispatch (hf/native) knows every BASELINE_METHOD we use.
# Exit non-zero on the first category with a failure; prints a summary.

set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
COMMON="scripts/eval_baselines/common.sh"
FAILS=0
note() { printf "%-6s %s\n" "$1" "$2"; }

echo "== 1. bash -n every suite script =="
for f in scripts/eval_baselines/*/*.sh scripts/eval_baselines/run_all.sh; do
  [ -f "$f" ] || continue
  if bash -n "$f" 2>/tmp/smoke_bn; then note "OK" "$f"; else note "FAIL" "$f"; cat /tmp/smoke_bn; FAILS=$((FAILS+1)); fi
done

echo
echo "== 2. common.sh schedule coverage =="
# shellcheck disable=SC1090
source "$COMMON"
# (method, schedule-fn, backbone:keep ...) tuples the suites request.
_check_sched() {
  local label="$1" fn="$2"; shift 2
  for key in "$@"; do
    local backbone="${key%%:*}" keep="${key##*:}"
    local out; out="$("$fn" "$backbone" "$keep" 2>/tmp/smoke_sch)"
    if [ -n "$out" ]; then note "OK" "${label} ${key} -> ${out}"; else note "FAIL" "${label} ${key}"; cat /tmp/smoke_sch; FAILS=$((FAILS+1)); fi
  done
}
_check_sched "fastv"          fastv_keep_avg \
  qwen25_vl:512 qwen25_vl:384 qwen25_vl:256 \
  llava_onevision:292 llava_onevision:219 llava_onevision:146
_check_sched "vispruner"      vispruner_visual_token_num \
  qwen25_vl:512 qwen25_vl:384 qwen25_vl:256 \
  llava_onevision:292 llava_onevision:219 llava_onevision:146
_check_sched "sparsevlm"      sparsevlm_prune_schedule \
  qwen25_vl:512 qwen25_vl:384 qwen25_vl:256 \
  llava_onevision:292 llava_onevision:219 llava_onevision:146 \
  convllava:192 convllava:128 convllava:64 cambrian:192 cambrian:128 cambrian:64
_check_sched "sparsevlm_plus" sparsevlm_plus_prune_schedule \
  qwen25_vl:512 qwen25_vl:384 qwen25_vl:256 \
  llava_onevision:292 llava_onevision:219 llava_onevision:146 \
  convllava:192 convllava:128 convllava:64 cambrian:192 cambrian:128 cambrian:64
_check_sched "pdrop"          pdrop_prune_schedule \
  convllava:192 convllava:128 convllava:64 cambrian:192 cambrian:128 cambrian:64

echo
echo "== 3. ENTRY_MODULE python files exist + parse =="
ENTRY_MODULES="
llava/eval/model_vqa_loader_hf_fastv_baseline.py
llava/eval/model_vqa_loader_hf_vispruner.py
llava/eval/model_vqa_loader_hf_sparsevlm.py
llava/eval/model_vqa_loader_hf_sparsevlm_plus.py
llava/eval/model_vqa_loader_sparsevlm.py
llava/eval/model_vqa_loader_sparsevlm_plus.py
llava/eval/model_vqa_loader_pdrop.py
"
for m in $ENTRY_MODULES; do
  if [ ! -f "$m" ]; then note "FAIL" "missing $m"; FAILS=$((FAILS+1)); continue; fi
  if python3 -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$m" 2>/tmp/smoke_ast; then
    note "OK" "$m"; else note "FAIL" "$m"; cat /tmp/smoke_ast; FAILS=$((FAILS+1)); fi
done

echo
echo "== 4. runner dispatch knows every BASELINE_METHOD =="
HF_RUNNER="scripts/eval_diff/hf_jsonl_parallel.sh"
NATIVE_RUNNER="scripts/eval_diff/native_jsonl_parallel.sh"
# Dispatch labels may be alternations, e.g. `sparsevlm|sparsevlm_plus)`; match
# the method as a case-label token bounded by `(`, `|`, or start, and `)`/`|`.
_dispatch_has() {
  # $1 runner file, $2 method
  grep -qE "(^|[(|[:space:]])$2(\)|\|)" "$1"
}
for meth in fastv_baseline vispruner sparsevlm sparsevlm_plus; do
  if _dispatch_has "$HF_RUNNER" "$meth"; then note "OK" "hf dispatch: ${meth}"; else note "FAIL" "hf dispatch missing: ${meth}"; FAILS=$((FAILS+1)); fi
done
for meth in sparsevlm sparsevlm_plus pdrop; do
  if _dispatch_has "$NATIVE_RUNNER" "$meth"; then note "OK" "native dispatch: ${meth}"; else note "FAIL" "native dispatch missing: ${meth}"; FAILS=$((FAILS+1)); fi
done

echo
if [ "$FAILS" -eq 0 ]; then
  echo "[smoke] ALL CHECKS PASSED"
else
  echo "[smoke] ${FAILS} FAILURE(S)"
fi
exit $([ "$FAILS" -eq 0 ] && echo 0 || echo 1)
