"""FastV + diff preset for Qwen2.5-VL 7B."""

from __future__ import annotations

from .backbone_diff_common import DiffBackboneSpec, build_backbone_prune_schedule, scaled_prune_layers


QWEN25_VL_DIFF_SPEC = DiffBackboneSpec(
    name="qwen2.5-vl-7b",
    aliases=("qwen2.5-vl", "qwen2_5_vl", "qwen25-vl", "qwen25_vl"),
    num_hidden_layers=28,
    image_token_length=1296,
    keep_tokens=(512, 384, 256),
    default_conv_mode="processor_chat_template",
    model_source="Qwen/Qwen2.5-VL-7B-Instruct",
    prune_schedules={
        256: ((2, 506), (5, 189), (13, 103)),
        384: ((2, 420), (5, 300)),
        512: ((2, 641), (5, 427)),
    },
    notes="SparseVLM+ Table 4 uses 1008x1008 inputs, which produce 1296 visual tokens.",
)


def qwen25_vl_prune_layers():
    return scaled_prune_layers(QWEN25_VL_DIFF_SPEC.num_hidden_layers)


def qwen25_vl_prune_schedule(keep_tokens: int):
    return build_backbone_prune_schedule(QWEN25_VL_DIFF_SPEC, keep_tokens)
