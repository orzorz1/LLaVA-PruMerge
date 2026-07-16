#!/usr/bin/env bash
# Download all model weights needed for the Video-LLaVA + FastV/diff video suite.
#
#   bash scripts/eval_diff/video/download_weights.sh
#
# Downloads (about 30 GB total):
#   1. LanguageBind/Video-LLaVA-7B            -> checkpoints/Video-LLaVA-7B   (main model)
#   2. LanguageBind/LanguageBind_Video_merge  -> ./cache_dir                  (video tower)
#   3. LanguageBind/LanguageBind_Image        -> ./cache_dir                  (image tower)
#
# The tower repos go into ./cache_dir because the official Video-LLaVA tower
# loader calls from_pretrained(name, cache_dir='./cache_dir'); pre-populating
# that cache makes the eval run fully offline afterwards.
#
# In mainland China you can set a mirror first:
#   export HF_ENDPOINT=https://hf-mirror.com
set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

MODEL_DIR="${MODEL_DIR:-checkpoints/Video-LLaVA-7B}"
CACHE_DIR="${CACHE_DIR:-./cache_dir}"

mkdir -p "$MODEL_DIR" "$CACHE_DIR"

echo "[weights] 1/3 LanguageBind/Video-LLaVA-7B -> ${MODEL_DIR}"
python3 - "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="LanguageBind/Video-LLaVA-7B",
    local_dir=sys.argv[1],
    local_dir_use_symlinks=False,
    resume_download=True,
)
PY

echo "[weights] 2/3 LanguageBind/LanguageBind_Video_merge -> ${CACHE_DIR} (HF cache layout)"
python3 - "$CACHE_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="LanguageBind/LanguageBind_Video_merge",
    cache_dir=sys.argv[1],
    resume_download=True,
)
PY

echo "[weights] 3/3 LanguageBind/LanguageBind_Image -> ${CACHE_DIR} (HF cache layout)"
python3 - "$CACHE_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="LanguageBind/LanguageBind_Image",
    cache_dir=sys.argv[1],
    resume_download=True,
)
PY

echo "[weights] done."
echo "[weights]   main model : ${MODEL_DIR}"
echo "[weights]   towers     : ${CACHE_DIR} (used automatically via cache_dir='./cache_dir')"
