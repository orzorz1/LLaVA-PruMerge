"""FastV + diff preset for Cambrian-1 13B."""

from __future__ import annotations

from .backbone_diff_common import DiffBackboneSpec, build_backbone_prune_schedule, scaled_prune_layers


CAMBRIAN_DIFF_SPEC = DiffBackboneSpec(
    name="cambrian-1-13b",
    aliases=("cambrian-1", "cambrian1", "cambrian"),
    num_hidden_layers=40,
    image_token_length=576,
    keep_tokens=(192, 128, 96, 64),
    default_conv_mode="vicuna_v1",
    model_source="nyu-visionx/cambrian-13b",
    prune_schedules={
        64: ((2, 102), (8, 34), (19, 20)),
        96: ((2, 251), (8, 54), (19, 28)),
        128: ((2, 253), (8, 108), (19, 60)),
        192: ((2, 308), (8, 200), (19, 118)),
    },
    notes=(
        "SparseVLM+ Table 7 evaluates Cambrian-1 13B with four vision encoders "
        "and 576 original visual tokens."
    ),
)


def cambrian_prune_layers():
    return scaled_prune_layers(CAMBRIAN_DIFF_SPEC.num_hidden_layers)


def cambrian_prune_schedule(keep_tokens: int):
    return build_backbone_prune_schedule(CAMBRIAN_DIFF_SPEC, keep_tokens)
