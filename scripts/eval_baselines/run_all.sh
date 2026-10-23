#!/usr/bin/env bash
# Orchestrator for the SparseVLM+ backbone-comparison baseline suite.
#
# Runs every (method, backbone) pair in the confirmed comparison matrix by
# invoking the per-backbone suite scripts under scripts/eval_baselines/<method>/.
# Each suite script owns its own KEEP_TOKENS / prune schedule / dataset defaults
# (all sourced from common.sh), so this orchestrator only decides WHICH pairs to
# run and threads through the shared knobs (MODEL_PATH_*, DATASETS, GPU_IDS, ...).
#
# Confirmed matrix (see README.md):
#   fastv           : qwen25_vl, llava_onevision
#   vispruner       : qwen25_vl, llava_onevision
#   sparsevlm       : qwen25_vl, llava_onevision, convllava, cambrian
#   sparsevlm_plus  : qwen25_vl, llava_onevision, convllava, cambrian
#   pdrop           : convllava, cambrian
#
# Usage:
#   bash scripts/eval_baselines/run_all.sh                 # whole matrix
#   METHODS="fastv vispruner" bash .../run_all.sh          # subset of methods
#   BACKBONES="qwen25_vl" bash .../run_all.sh              # subset of backbones
#   DATASETS="gqa" DRY_RUN=1 bash .../run_all.sh           # print the plan only
#
# Every knob a suite script reads (MODEL_PATH, DATASETS, KEEP_TOKENS, GPU_IDS,
# NUM_GPUS, VISPRUNER_IMPORTANT_RATIO, ...) is passed through from this env.
# Per-backbone model paths can be given via MODEL_PATH_<BACKBONE> (uppercased),
# e.g. MODEL_PATH_QWEN25_VL=/abs/path.

set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

METHODS="${METHODS:-fastv vispruner sparsevlm sparsevlm_plus pdrop}"
BACKBONES="${BACKBONES:-}"   # empty -> each method's full backbone set
DRY_RUN="${DRY_RUN:-}"

# method -> its full backbone set (space separated), matching the file tree.
_backbones_for() {
  case "$1" in
    fastv)          echo "qwen25_vl llava_onevision" ;;
    vispruner)      echo "qwen25_vl llava_onevision" ;;
    sparsevlm)      echo "qwen25_vl llava_onevision convllava cambrian" ;;
    sparsevlm_plus) echo "qwen25_vl llava_onevision convllava cambrian" ;;
    pdrop)          echo "convllava cambrian" ;;
    *)              echo "" ;;
  esac
}

# Optional per-backbone MODEL_PATH override: MODEL_PATH_<UPPER(backbone)>.
_model_path_for() {
  local backbone_uc
  backbone_uc="$(printf "%s" "$1" | tr '[:lower:]' '[:upper:]')"
  local var="MODEL_PATH_${backbone_uc}"
  printf "%s" "${!var:-}"
}

FAILED_SUITES=()
RAN=0
SKIPPED=()

for method in $METHODS; do
  method_backbones="$(_backbones_for "$method")"
  if [ -z "$method_backbones" ]; then
    echo "[run_all][WARN] unknown method '${method}', skipping"
    continue
  fi
  for backbone in $method_backbones; do
    # If BACKBONES was set, only run the intersection.
    if [ -n "$BACKBONES" ]; then
      case " $BACKBONES " in *" $backbone "*) : ;; *) continue ;; esac
    fi
    suite="scripts/eval_baselines/${method}/${backbone}.sh"
    if [ ! -f "$suite" ]; then
      echo "[run_all][skip] no suite for ${method}/${backbone} (not in matrix)"
      SKIPPED+=("${method}/${backbone}")
      continue
    fi

    mp="$(_model_path_for "$backbone")"
    echo "======================================================================"
    echo "[run_all] method=${method} backbone=${backbone} suite=${suite}"
    [ -n "$mp" ] && echo "[run_all] MODEL_PATH override=${mp}"
    echo "======================================================================"
    if [ -n "$DRY_RUN" ]; then
      echo "[run_all][dry-run] would run: bash ${suite}"
      RAN=$((RAN + 1))
      continue
    fi

    # Thread MODEL_PATH override only when provided; otherwise the suite default.
    if [ -n "$mp" ]; then
      MODEL_PATH="$mp" bash "$suite"
    else
      bash "$suite"
    fi
    status=$?
    if [ "$status" -eq 130 ] || [ "$status" -eq 143 ]; then
      echo "[run_all] interrupted at ${method}/${backbone} (exit ${status}); stopping"
      exit "$status"
    fi
    if [ "$status" -ne 0 ]; then
      echo "[run_all][WARN] ${method}/${backbone} failed (exit ${status}); continuing"
      FAILED_SUITES+=("${method}/${backbone}:exit${status}")
    fi
    RAN=$((RAN + 1))
  done
done

echo "======================================================================"
echo "[run_all] suites run=${RAN}"
[ "${#SKIPPED[@]}" -ne 0 ] && printf '[run_all] skipped: %s\n' "${SKIPPED[*]}"
if [ "${#FAILED_SUITES[@]}" -ne 0 ]; then
  echo "[run_all][ERROR] failed suites:"
  printf '  - %s\n' "${FAILED_SUITES[@]}"
  exit 1
fi
echo "[run_all] all suites completed successfully"
