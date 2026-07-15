#!/usr/bin/env bash
# Run all SparseVLM+ new-backbone jsonl suites.

set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

#SUITES="${SUITES:-llava_onevision}"
SUITES="${SUITES:-llava_onevision convllava}"
#SUITES="${SUITES:-cambrian}"
SUITE_TIMEOUT="${SUITE_TIMEOUT:-}"
FAILED_SUITES=()

# Log everything (stdout+stderr, including suite sub-scripts) to a timestamped
# file under workspace/, while still printing to the terminal as usual.
LOG_DIR="${LOG_DIR:-${ROOT}/workspace}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/run_all_$(date +%Y%m%d_%H%M%S).log"
echo "[run_all] logging to ${LOG_FILE}"
exec > >(tee -a "$LOG_FILE") 2>&1

# Shut the machine down once this script exits, no matter how (all suites
# succeeded, some failed, or a fatal error hit before the loop even started).
# Off by default; set AUTO_SHUTDOWN=1 to opt in.
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
SHUTDOWN_BIN="/usr/bin/shutdown"

on_exit() {
  local exit_code=$?
  echo "[run_all] exiting with code=${exit_code}"
  if [ "$AUTO_SHUTDOWN" = "1" ]; then
    echo "[run_all] shutting down now"
    sleep 1
    if [ -x "$SHUTDOWN_BIN" ]; then
      "$SHUTDOWN_BIN" now
    else
      echo "[run_all][WARN] ${SHUTDOWN_BIN} not found or not executable; shutdown skipped" >&2
    fi
  fi
}
trap on_exit EXIT

echo "[run_all] suites=${SUITES}"
if [ -n "$SUITE_TIMEOUT" ]; then
  echo "[run_all] suite_timeout=${SUITE_TIMEOUT}s"
fi

for suite in $SUITES; do
  echo "[run_all] starting ${suite}"
  set +e
  if [ -n "$SUITE_TIMEOUT" ] && command -v timeout >/dev/null 2>&1; then
    timeout "$SUITE_TIMEOUT" bash "scripts/eval_diff/sparsevlm_plus/${suite}.sh"
  else
    bash "scripts/eval_diff/sparsevlm_plus/${suite}.sh"
  fi
  status=$?
  set -e
  if [ "$status" -eq 130 ] || [ "$status" -eq 143 ]; then
    echo "[run_all] interrupted while running ${suite} exit=${status}; stopping"
    exit "$status"
  fi
  if [ "$status" -eq 124 ]; then
    echo "[run_all][WARN] ${suite} timed out after ${SUITE_TIMEOUT}s; continuing"
    FAILED_SUITES+=("${suite}:timeout${SUITE_TIMEOUT}s")
    continue
  fi
  if [ "$status" -ne 0 ]; then
    echo "[run_all][WARN] ${suite} failed with exit=${status}; continuing"
    FAILED_SUITES+=("${suite}:exit${status}")
  else
    echo "[run_all] finished ${suite}"
  fi
done

if [ "${#FAILED_SUITES[@]}" -ne 0 ]; then
  echo "[run_all][ERROR] failed suites:"
  printf '  - %s\n' "${FAILED_SUITES[@]}"
  exit 1
fi

echo "[run_all] all suites completed successfully"
