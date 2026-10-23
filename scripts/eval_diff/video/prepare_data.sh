#!/usr/bin/env bash
# Download and lay out the four Video-ChatGPT zero-shot QA eval datasets in the
# official Video-LLaVA structure (TRAIN_AND_VALIDATE.md):
#
#   eval/GPT_Zero_Shot_QA
#   ├── Activitynet_Zero_Shot_QA/{all_test, test_q.json, test_a.json}
#   ├── MSRVTT_Zero_Shot_QA/{videos/all, test_q.json, test_a.json}
#   ├── MSVD_Zero_Shot_QA/{videos, test_q.json, test_a.json}
#   └── TGIF_Zero_Shot_QA/{mp4, test_q.json, test_a.json}
#
# Sources are the official processed archives released by the Video-LLaVA team
# (annotations already in Video-ChatGPT format):
#   MSVD   Google Drive 1_q4eiSdb7i8P3Hmh4lCfgY1uBGyzU_7X
#   MSRVTT Google Drive 1yXh9lz7flQ5Ui2IRSd6Qi6RqSEeUJwl3
#   TGIF   Google Drive 1so6L9rg_gdC8Segur7rKML-ffd4Ix_I6
#   ActivityNet: only released via Baidu Disk
#     https://pan.baidu.com/s/1d_AVx9Mz_57nA3exhQZGyA?pwd=9amr
#   (Baidu mirrors also exist for the other three -- see the README.)
#
# Requires: pip install gdown; unzip.
set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

EVAL_ROOT="${EVAL_ROOT:-eval/GPT_Zero_Shot_QA}"
DL_DIR="${DL_DIR:-downloads/video_qa}"
mkdir -p "$EVAL_ROOT" "$DL_DIR"

if ! command -v gdown >/dev/null 2>&1; then
  echo "[data] gdown not found; installing (pip install gdown)..."
  pip install gdown
fi
if ! command -v unzip >/dev/null 2>&1; then
  echo "[data][ERROR] 'unzip' is required. Install it first (e.g. apt install unzip / brew install unzip)." >&2
  exit 1
fi

download_and_extract() {
  local name="$1"
  local gdrive_id="$2"
  local zip_path="${DL_DIR}/${name}.zip"

  if [ -d "${EVAL_ROOT}/${name}" ] && [ -f "${EVAL_ROOT}/${name}/test_q.json" ]; then
    echo "[data] ${name}: already prepared, skipping."
    return 0
  fi

  if [ ! -f "$zip_path" ]; then
    echo "[data] ${name}: downloading from Google Drive (${gdrive_id})..."
    gdown --id "$gdrive_id" -O "$zip_path" || {
      echo "[data][WARN] ${name}: Google Drive download failed (quota or network)." >&2
      echo "[data][WARN] Download it manually (Baidu links in scripts/eval_diff/video/README.md)," >&2
      echo "[data][WARN] save the zip to ${zip_path}, then re-run this script." >&2
      return 1
    }
  fi

  echo "[data] ${name}: extracting..."
  unzip -q -o "$zip_path" -d "$DL_DIR/extract_${name}"

  # The archive may contain the dataset folder itself or its contents directly.
  if [ -d "${DL_DIR}/extract_${name}/${name}" ]; then
    mkdir -p "$EVAL_ROOT"
    rm -rf "${EVAL_ROOT:?}/${name}"
    mv "${DL_DIR}/extract_${name}/${name}" "${EVAL_ROOT}/${name}"
  else
    mkdir -p "${EVAL_ROOT}/${name}"
    mv "${DL_DIR}/extract_${name}"/* "${EVAL_ROOT}/${name}/"
  fi
  rm -rf "${DL_DIR}/extract_${name}"
  echo "[data] ${name}: done -> ${EVAL_ROOT}/${name}"
}

status=0
download_and_extract "MSVD_Zero_Shot_QA"   "1_q4eiSdb7i8P3Hmh4lCfgY1uBGyzU_7X" || status=1
download_and_extract "MSRVTT_Zero_Shot_QA" "1yXh9lz7flQ5Ui2IRSd6Qi6RqSEeUJwl3" || status=1
download_and_extract "TGIF_Zero_Shot_QA"   "1so6L9rg_gdC8Segur7rKML-ffd4Ix_I6" || status=1

if [ -d "${EVAL_ROOT}/Activitynet_Zero_Shot_QA" ] && [ -f "${EVAL_ROOT}/Activitynet_Zero_Shot_QA/test_q.json" ]; then
  echo "[data] Activitynet_Zero_Shot_QA: already prepared."
else
  ACT_ZIP="${DL_DIR}/Activitynet_Zero_Shot_QA.zip"
  if [ -f "$ACT_ZIP" ]; then
    echo "[data] Activitynet_Zero_Shot_QA: extracting local zip..."
    unzip -q -o "$ACT_ZIP" -d "$DL_DIR/extract_Activitynet_Zero_Shot_QA"
    if [ -d "${DL_DIR}/extract_Activitynet_Zero_Shot_QA/Activitynet_Zero_Shot_QA" ]; then
      rm -rf "${EVAL_ROOT:?}/Activitynet_Zero_Shot_QA"
      mv "${DL_DIR}/extract_Activitynet_Zero_Shot_QA/Activitynet_Zero_Shot_QA" "${EVAL_ROOT}/"
    else
      mkdir -p "${EVAL_ROOT}/Activitynet_Zero_Shot_QA"
      mv "${DL_DIR}/extract_Activitynet_Zero_Shot_QA"/* "${EVAL_ROOT}/Activitynet_Zero_Shot_QA/"
    fi
    rm -rf "${DL_DIR}/extract_Activitynet_Zero_Shot_QA"
    echo "[data] Activitynet_Zero_Shot_QA: done."
  else
    echo "[data][WARN] Activitynet_Zero_Shot_QA is only released via Baidu Disk:"
    echo "[data][WARN]   https://pan.baidu.com/s/1d_AVx9Mz_57nA3exhQZGyA?pwd=9amr"
    echo "[data][WARN] Download it manually, save as ${ACT_ZIP}, then re-run this script."
    status=1
  fi
fi

echo
echo "[data] final layout check:"
for name in MSVD_Zero_Shot_QA MSRVTT_Zero_Shot_QA TGIF_Zero_Shot_QA Activitynet_Zero_Shot_QA; do
  q="${EVAL_ROOT}/${name}/test_q.json"
  a="${EVAL_ROOT}/${name}/test_a.json"
  if [ -f "$q" ] && [ -f "$a" ]; then
    echo "[data]   OK      ${name}"
  else
    echo "[data]   MISSING ${name} (expect ${q} and ${a})"
  fi
done

exit "$status"
