"""FastV + diff preset for LLaVA-1.6 (LLaVA-NeXT) 34B."""

from __future__ import annotations

from .backbone_diff_common import DiffBackboneSpec, build_backbone_prune_schedule, scaled_prune_layers


LLAVA_NEXT_34B_DIFF_SPEC = DiffBackboneSpec(
    name="llava-1.6-34b",
    aliases=(
        "llava-v1.6",
        "llava_v1.6",
        "llava-1.6",
        "llava_1.6",
        "llava_v1_6",
        "llava-v1-6",
        "llava-next-34b",
        "llava_next_34b",
    ),
    num_hidden_layers=60,
    image_token_length=1176,
    keep_tokens=(384, 256, 128),
    default_conv_mode="processor_chat_template",
    model_source="llava-hf/llava-v1.6-34b-hf",
    prune_schedules={
        # SparseVLM+ Table 3 fixes the vanilla vision token count to 1176
        # (AnyRes grid restricted to one 336x336 tile: 576 base + 24x(24+1)
        # tile-with-newline = 1176; builder_diff pins image_grid_pinpoints to
        # [[336, 336]] for this preset).  Stage targets follow the same
        # convention as the other SparseVLM+ backbones: stage-2/3 come from the
        # 576-token LLaVA-1.5 reference table (linearly interpolated at the
        # 576-equivalent keep level, then scaled by 1176/576), and stage-1 is
        # solved so the layer-weighted average keep over the 60 decoder layers
        # matches the paper keep setting.
        128: ((2, 321), (11, 68), (28, 40)),
        256: ((2, 629), (11, 212), (28, 117)),
        384: ((2, 717), (11, 397), (28, 234)),
    },
    # AnyRes unpadding still trims non-square images below 1176 tokens, so
    # schedule targets are scaled by n_img/1176 at runtime (same ratio mode as
    # LLaVA-OneVision).
    prune_schedule_ref_image_len=1176,
    notes=(
        "SparseVLM+ Table 3 evaluates LLaVA-1.6 34B on POPE/SEED/TextVQA/GQA "
        "with 1176 vanilla vision tokens and keep settings 384/256/128. "
        "Prune layers (2, 11, 28) are the 32-layer reference (2, 6, 15) scaled "
        "to the 60-layer Yi-34B decoder."
    ),
)


def llava_next_34b_prune_layers():
    return scaled_prune_layers(LLAVA_NEXT_34B_DIFF_SPEC.num_hidden_layers)


def llava_next_34b_prune_schedule(keep_tokens: int):
    return build_backbone_prune_schedule(LLAVA_NEXT_34B_DIFF_SPEC, keep_tokens)
