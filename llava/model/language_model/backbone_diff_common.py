"""Backbone presets for FastV + diff pruning.

The existing LLaVA-1.5 implementation uses Llama-7B's 32 decoder layers as
the reference.  The helpers here keep the same token budgets and rescale only
the layer locations for other backbones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple


LLAVA15_REFERENCE_LAYERS = 32
LLAVA15_REFERENCE_PRUNE_LAYERS = (2, 8, 19)


@dataclass(frozen=True)
class DiffBackboneSpec:
    name: str
    aliases: Tuple[str, ...]
    num_hidden_layers: int
    image_token_length: int
    keep_tokens: Tuple[int, ...]
    default_conv_mode: str
    model_source: str
    notes: str = ""

    def matches(self, model_name: str) -> bool:
        model_name = (model_name or "").lower()
        return any(alias in model_name for alias in self.aliases)


def scaled_prune_layers(
    num_hidden_layers: int,
    *,
    reference_layers: int = LLAVA15_REFERENCE_LAYERS,
    reference_prune_layers: Sequence[int] = LLAVA15_REFERENCE_PRUNE_LAYERS,
) -> Tuple[int, int, int]:
    """Scale LLaVA-1.5 7B pruning layers to a new decoder depth."""
    if num_hidden_layers <= 0:
        raise ValueError("num_hidden_layers must be positive")

    max_layer = num_hidden_layers - 1
    layers = []
    for layer in reference_prune_layers:
        scaled = int(layer * num_hidden_layers / reference_layers + 0.5)
        layers.append(max(0, min(max_layer, scaled)))

    # Keep the stages strictly increasing when shallow models round together.
    for idx in range(1, len(layers)):
        if layers[idx] <= layers[idx - 1]:
            layers[idx] = min(max_layer, layers[idx - 1] + 1)
    return tuple(layers)


def geometric_token_schedule(image_token_length: int, final_keep: int) -> Tuple[int, int, int]:
    """Build a smooth three-stage token schedule for non-576-token backbones."""
    image_token_length = int(image_token_length)
    final_keep = int(final_keep)
    if image_token_length <= 0:
        raise ValueError("image_token_length must be positive")
    if final_keep <= 0:
        raise ValueError("final_keep must be positive")
    final_keep = min(final_keep, image_token_length)
    if final_keep == image_token_length:
        return (final_keep, final_keep, final_keep)

    ratio = final_keep / float(image_token_length)
    stage1 = int(round(image_token_length * (ratio ** (1.0 / 3.0))))
    stage2 = int(round(image_token_length * (ratio ** (2.0 / 3.0))))
    stage1 = max(final_keep, min(image_token_length, stage1))
    stage2 = max(final_keep, min(stage1, stage2))
    return (stage1, stage2, final_keep)


def build_backbone_prune_schedule(spec: DiffBackboneSpec, keep_tokens: int):
    layers = scaled_prune_layers(spec.num_hidden_layers)
    targets = geometric_token_schedule(spec.image_token_length, keep_tokens)
    return list(zip(layers, targets))


def resolve_backbone_spec(model_name: str, specs: Iterable[DiffBackboneSpec]) -> Optional[DiffBackboneSpec]:
    for spec in specs:
        if spec.matches(model_name):
            return spec
    return None


def get_all_diff_backbone_specs() -> Tuple[DiffBackboneSpec, ...]:
    from .cambrian_diff import CAMBRIAN_DIFF_SPEC
    from .convllava_diff import CONVLLAVA_DIFF_SPEC
    from .llava_onevision_diff import LLAVA_ONEVISION_DIFF_SPEC
    from .qwen25_vl_diff import QWEN25_VL_DIFF_SPEC

    return (
        QWEN25_VL_DIFF_SPEC,
        LLAVA_ONEVISION_DIFF_SPEC,
        CONVLLAVA_DIFF_SPEC,
        CAMBRIAN_DIFF_SPEC,
    )
