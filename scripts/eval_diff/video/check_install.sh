#!/usr/bin/env bash
# Server-side self-check for the Video-LLaVA + FastV/diff video suite.
# Run this FIRST on the server (after setup_env.sh, before downloading weights):
#
#   bash scripts/eval_diff/video/check_install.sh
#
# It needs the python environment but neither GPU nor model weights.
set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

echo "[check] 1/4 shell script syntax..."
for f in scripts/eval_diff/video/*.sh; do
  bash -n "$f"
done
echo "[check]     OK"

echo "[check] 2/4 python byte-compile (videollava + fastv/diff stack)..."
python3 -m compileall -q videollava llava/model/language_model
echo "[check]     OK"

echo "[check] 3/4 import chain + Auto registry double-registration..."
python3 - <<'PY'
import transformers, torch
print(f"[check]     torch=={torch.__version__}, transformers=={transformers.__version__}")
if not transformers.__version__.startswith("4.31"):
    print("[check][WARN] official Video-LLaVA pins transformers==4.31.0; "
          f"you have {transformers.__version__} -- the plain LlavaLlamaForCausalLM "
          "generation path may break on >=4.36.")

# videollava first (registers 'llava_llama'), then the shared llava stack
# (registers it again) -- mirrors the real import order in builder_diff.
from videollava.model import LlavaLlamaForCausalLM  # noqa: F401
from videollava.model.builder_diff import load_pretrained_model_diff  # noqa: F401
from llava.model.language_model.llama_model_diff import (  # noqa: F401
    LlamaModelFastVDiff,
    configure_llama_fastv_diff,
    patch_llama_like_model_fastv_diff,
)
from llava.model.language_model.backbone_diff_common import (
    get_all_diff_backbone_specs,
    parse_prune_schedule,
)
from llava.model.language_model.videollava_diff import VIDEOLLAVA_DIFF_SPEC, videollava_prune_schedule

names = [spec.name for spec in get_all_diff_backbone_specs()]
assert "video-llava-7b" in names, names
print(f"[check]     backbone specs: {names}")
print("[check]     OK")
PY

echo "[check] 4/4 prune schedule math (SparseVLM layer-averaging convention)..."
python3 - <<'PY'
from llava.model.language_model.videollava_diff import VIDEOLLAVA_DIFF_SPEC, videollava_prune_schedule

# avg = (2*N + 4*t1 + 9*t2 + 17*t3) / 32 for prune layers (2, 6, 15), N=2048.
N = VIDEOLLAVA_DIFF_SPEC.image_token_length
for keep, schedule in sorted(VIDEOLLAVA_DIFF_SPEC.prune_schedules.items()):
    (l1, t1), (l2, t2), (l3, t3) = schedule
    assert (l1, l2, l3) == (2, 6, 15), schedule
    avg = (2 * N + (l2 - l1) * t1 + (l3 - l2) * t2 + (32 - l3) * t3) / 32
    line = f"[check]     keep={keep:>4}: schedule={schedule} -> avg {avg:.1f}"
    if keep < N:
        assert abs(avg - keep) < 6, line
    print(line)
    assert videollava_prune_schedule(keep) == list(schedule)
print("[check]     OK")
PY

echo
echo "[check] all good. Next steps:"
echo "[check]   bash scripts/eval_diff/video/download_weights.sh"
echo "[check]   bash scripts/eval_diff/video/prepare_data.sh"
echo "[check]   CUDA_VISIBLE_DEVICES=0 bash scripts/eval_diff/video/run_qa_msvd.sh"
