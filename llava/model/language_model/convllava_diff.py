"""FastV + diff preset for ConvLLaVA 7B."""

from __future__ import annotations

from .backbone_diff_common import DiffBackboneSpec, build_backbone_prune_schedule, scaled_prune_layers


CONVLLAVA_DIFF_SPEC = DiffBackboneSpec(
    name="convllava-7b",
    aliases=("convllava", "conv-llava"),
    num_hidden_layers=32,
    image_token_length=576,
    keep_tokens=(192, 128, 64),
    default_conv_mode="vicuna_v1",
    model_source="ConvLLaVA/ConvLLaVA-7B",
    notes="SparseVLM+ Table 6 evaluates ConvLLaVA 7B with 576 original visual tokens.",
)


def convllava_prune_layers():
    return scaled_prune_layers(CONVLLAVA_DIFF_SPEC.num_hidden_layers)


def convllava_prune_schedule(keep_tokens: int):
    return build_backbone_prune_schedule(CONVLLAVA_DIFF_SPEC, keep_tokens)
