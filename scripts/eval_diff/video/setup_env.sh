#!/usr/bin/env bash
# Install the extra dependencies needed by the Video-LLaVA video experiments on
# top of the existing LLaVA-PruMerge environment (torch==2.0.1,
# transformers==4.31.0 -- the same pins as official Video-LLaVA).
#
#   bash scripts/eval_diff/video/setup_env.sh
set -e

echo "[env] installing video preprocessing deps (decord / opencv / pytorchvideo)..."
pip install decord==0.6.0 opencv-python einops

# Official Video-LLaVA pins this pytorchvideo commit; fall back to PyPI if git
# is unavailable (pytorchvideo==0.1.5 also works with torchvision 0.15.x).
pip install "git+https://github.com/facebookresearch/pytorchvideo.git@28fe037d212663c6a24f373b94cc5d478c8c1a1d" \
  || pip install pytorchvideo==0.1.5

echo "[env] installing GPT-eval + data tooling..."
# eval_video_qa.py uses the legacy openai.ChatCompletion API -> openai<1.0.
pip install "openai==0.28.1" gdown

python3 - <<'PY'
import cv2, decord, pytorchvideo, openai  # noqa: F401
import torchvision.transforms._transforms_video  # noqa: F401
print("[env] all video-suite imports OK")
PY
