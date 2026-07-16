"""FastV + diff preset for Video-LLaVA 7B (SparseVLM+ video experiments).

Video-LLaVA (PKU-YuanGroup) samples 8 frames per video with the LanguageBind
video tower; each 224x224 frame yields 256 patch features (nominally 8 * 256 =
2048 visual tokens, the number quoted in papers).  The official
``LanguageBindVideoTower.feature_select`` actually returns all 257 per-frame
hidden states (CLS included), so the runtime span is 8 * 257 = 2056 contiguous
visual tokens in the Vicuna-7B (32-layer) decoder -- the video eval entry
measures this at runtime and overrides the span accordingly.

Prune schedules follow the SparseVLM layer-averaging convention used by the
image experiments (layers 0-1 full, then (2, t1), (6, t2), (15, t3)):

    avg = (2 * 2048 + 4 * t1 + 9 * t2 + 17 * t3) / 32

SparseVLM+ reports the video setting "2048 -> 198 retained tokens (90.3%
reduction)"; keep=198 is the paper-matching default.  The other keys are the
2048/576-scaled equivalents of the image budgets 64/96/128/192/256 plus the
classic FastV 25% / 50% budgets.
"""

from __future__ import annotations

from .backbone_diff_common import DiffBackboneSpec, build_backbone_prune_schedule, scaled_prune_layers


VIDEOLLAVA_DIFF_SPEC = DiffBackboneSpec(
    name="video-llava-7b",
    aliases=("video-llava", "video_llava", "videollava"),
    num_hidden_layers=32,
    image_token_length=2048,
    keep_tokens=(198,),
    default_conv_mode="llava_v1",
    model_source="LanguageBind/Video-LLaVA-7B",
    prune_schedules={
        # SparseVLM+ paper video setting: 2048 -> avg 198 (90.3% reduction).
        198: ((2, 162), (6, 84), (15, 49)),
        # 2048/576-scaled equivalents of the LLaVA-1.5 image budgets.
        228: ((2, 235), (6, 121), (15, 71)),     # ~64  * 2048/576
        341: ((2, 875), (6, 192), (15, 100)),    # ~96  * 2048/576
        455: ((2, 846), (6, 384), (15, 213)),    # ~128 * 2048/576
        683: ((2, 1067), (6, 711), (15, 420)),   # ~192 * 2048/576
        910: ((2, 1394), (6, 946), (15, 644)),   # ~256 * 2048/576
        # Classic FastV-style 25% / 50% average budgets.
        512: ((2, 994), (6, 451), (15, 250)),
        1024: ((2, 1718), (6, 1145), (15, 676)),
        # No pruning (upper-bound / sanity check).
        2048: ((2, 2048), (6, 2048), (15, 2048)),
    },
    notes=(
        "SparseVLM+ video experiments run on Video-LLaVA-7B with the "
        "Video-ChatGPT GPT-assisted protocol on MSVD/MSRVTT/TGIF/ActivityNet QA; "
        "2048 video tokens are pruned to an average of 198."
    ),
)


def videollava_prune_layers():
    return scaled_prune_layers(VIDEOLLAVA_DIFF_SPEC.num_hidden_layers)


def videollava_prune_schedule(keep_tokens: int):
    return build_backbone_prune_schedule(VIDEOLLAVA_DIFF_SPEC, keep_tokens)
