"""FastV + diff preset for LLaVA-OneVision 7B."""

from __future__ import annotations

from .backbone_diff_common import DiffBackboneSpec, build_backbone_prune_schedule, scaled_prune_layers


LLAVA_ONEVISION_DIFF_SPEC = DiffBackboneSpec(
    name="llava-onevision-7b",
    aliases=("llava-onevision", "llava_onevision", "onevision", "llava-ov", "llava_ov"),
    num_hidden_layers=28,
    image_token_length=729,
    keep_tokens=(292, 219, 146),
    default_conv_mode="processor_chat_template",
    model_source="llava-hf/llava-onevision-qwen2-7b-ov-hf",
    prune_schedules={
        # Absolute targets designed for a 729-token (384x384 SigLIP) reference.
        # At runtime these are scaled by n_img/729 so AnyRes keeps the same ratio.
        146: ((2, 283), (5, 110), (13, 60)),
        219: ((2, 334), (5, 219), (13, 128)),
        292: ((2, 439), (5, 304), (13, 198)),
    },
    prune_schedule_ref_image_len=729,
    notes=(
        "SparseVLM+ Table 5 controls this model by pruning ratio instead of a fixed token count. "
        "Schedules are authored for 729 reference tokens (40/30/20% average keep) and scaled to "
        "the runtime visual token count via prune_schedule_ref_image_len."
    ),
)


def llava_onevision_prune_layers():
    return scaled_prune_layers(LLAVA_ONEVISION_DIFF_SPEC.num_hidden_layers)


def llava_onevision_prune_schedule(keep_tokens: int):
    return build_backbone_prune_schedule(LLAVA_ONEVISION_DIFF_SPEC, keep_tokens)
