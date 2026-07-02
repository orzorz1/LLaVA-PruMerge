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
    model_source="lmms-lab/llava-onevision-qwen2-7b-ov",
    notes=(
        "SparseVLM+ Table 5 controls this model by pruning ratio instead of a fixed token count. "
        "The preset maps 40/30/20 percent retained ratios to 729 dynamic-resolution tokens."
    ),
)


def llava_onevision_prune_layers():
    return scaled_prune_layers(LLAVA_ONEVISION_DIFF_SPEC.num_hidden_layers)


def llava_onevision_prune_schedule(keep_tokens: int):
    return build_backbone_prune_schedule(LLAVA_ONEVISION_DIFF_SPEC, keep_tokens)
