"""Backbone presets for FastV + diff pruning.

The existing LLaVA-1.5 implementation uses Llama-7B's 32 decoder layers as
the reference.  The helpers here keep the same token budgets and rescale only
the layer locations for other backbones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence, Tuple


LLAVA15_REFERENCE_LAYERS = 32
LLAVA15_REFERENCE_PRUNE_LAYERS = (2, 6, 15)


@dataclass(frozen=True)
class DiffBackboneSpec:
    name: str
    aliases: Tuple[str, ...]
    num_hidden_layers: int
    image_token_length: int
    keep_tokens: Tuple[int, ...]
    default_conv_mode: str
    model_source: str
    prune_schedules: Optional[Mapping[int, Tuple[Tuple[int, int], ...]]] = None
    # When set, schedule targets are treated as absolute counts designed for this
    # reference image length and scaled to the runtime image token count:
    # target = round(schedule_target * n_img / prune_schedule_ref_image_len).
    # Used by LLaVA-OneVision (AnyRes); leave None for fixed-token backbones.
    prune_schedule_ref_image_len: Optional[int] = None
    notes: str = ""

    def matches(self, model_name: str) -> bool:
        model_name = (model_name or "").lower()
        return any(alias in model_name for alias in self.aliases)


def scaled_prune_layers(
    num_hidden_layers: int,
    *,
    reference_layers: int = LLAVA15_REFERENCE_LAYERS,
    reference_prune_layers: Sequence[int] = LLAVA15_REFERENCE_PRUNE_LAYERS,
) -> Tuple[int, ...]:
    """Scale LLaVA-1.5 7B pruning layers to a new decoder depth.

    Layer numbers are 0-indexed.  The first pruning stage stays fixed at
    layer 2.  Later stages are scaled from the 32-layer SparseVLM reference
    by total decoder depth, matching the 7B -> 13B mapping 6->8 and 15->19.
    """
    if num_hidden_layers <= 0:
        raise ValueError("num_hidden_layers must be positive")

    max_layer = num_hidden_layers - 1
    first = int(reference_prune_layers[0])
    layers = [max(0, min(max_layer, first))]
    for layer in reference_prune_layers[1:]:
        scaled = int((int(layer) * num_hidden_layers / reference_layers) + 0.5)
        layers.append(max(0, min(max_layer, scaled)))

    # Keep the stages strictly increasing when shallow models round together.
    for idx in range(1, len(layers)):
        if layers[idx] <= layers[idx - 1]:
            layers[idx] = min(max_layer, layers[idx - 1] + 1)
    return tuple(layers)


def geometric_token_schedule(image_token_length: int, final_keep: int, num_stages: int = 3) -> Tuple[int, ...]:
    """Build a smooth N-stage token schedule for non-576-token backbones."""
    image_token_length = int(image_token_length)
    final_keep = int(final_keep)
    num_stages = int(num_stages)
    if image_token_length <= 0:
        raise ValueError("image_token_length must be positive")
    if final_keep <= 0:
        raise ValueError("final_keep must be positive")
    if num_stages <= 0:
        raise ValueError(f"num_stages must be positive, got: {num_stages}")
    final_keep = min(final_keep, image_token_length)
    if final_keep == image_token_length:
        return tuple(final_keep for _ in range(num_stages))

    ratio = final_keep / float(image_token_length)
    targets = [
        int(round(image_token_length * (ratio ** (stage_idx / float(num_stages)))))
        for stage_idx in range(1, num_stages)
    ]
    targets.append(final_keep)

    previous = image_token_length
    clipped = []
    for target in targets:
        target = max(final_keep, min(previous, target))
        clipped.append(target)
        previous = target
    return tuple(clipped)


def build_backbone_prune_schedule(spec: DiffBackboneSpec, keep_tokens: int):
    explicit = getattr(spec, "prune_schedules", None)
    if explicit and int(keep_tokens) in explicit:
        return list(explicit[int(keep_tokens)])
    layers = scaled_prune_layers(spec.num_hidden_layers)
    targets = geometric_token_schedule(spec.image_token_length, keep_tokens)
    return list(zip(layers, targets))


def parse_prune_layers(value) -> Optional[Tuple[int, ...]]:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        parts = [x.strip() for x in value.replace(";", ",").split(",") if x.strip()]
    else:
        parts = list(value)
    if not parts:
        raise ValueError(f"fastv_prune_layers must contain at least 1 layer, got: {value}")
    layers = tuple(int(x) for x in parts)
    if any(x < 0 for x in layers):
        raise ValueError(f"fastv_prune_layers must be non-negative, got: {value}")
    if any(left >= right for left, right in zip(layers, layers[1:])):
        raise ValueError(f"fastv_prune_layers must be strictly increasing, got: {value}")
    return layers


def build_prune_schedule_from_layers(image_token_length: int, keep_tokens: int, layers):
    layers = parse_prune_layers(layers)
    if layers is None:
        return None
    targets = geometric_token_schedule(image_token_length, keep_tokens, num_stages=len(layers))
    return list(zip(layers, targets))


def parse_prune_schedule(value):
    if value is None or value == "":
        return None
    if isinstance(value, str):
        parts = [x.strip() for x in value.replace(";", ",").split(",") if x.strip()]
        schedule = []
        for part in parts:
            if ":" in part:
                layer, target = part.split(":", 1)
            elif "=" in part:
                layer, target = part.split("=", 1)
            else:
                fields = part.split()
                if len(fields) != 2:
                    raise ValueError(f"Invalid prune schedule item: {part}")
                layer, target = fields
            schedule.append((int(layer), int(target)))
    else:
        schedule = [(int(layer), int(target)) for layer, target in value]
    if not schedule:
        raise ValueError(f"fastv_prune_schedule must contain at least 1 stage, got: {value}")
    layers = [layer for layer, _ in schedule]
    targets = [target for _, target in schedule]
    if any(layer < 0 for layer in layers) or any(target <= 0 for target in targets):
        raise ValueError(f"Invalid fastv_prune_schedule values: {value}")
    if any(left >= right for left, right in zip(layers, layers[1:])):
        raise ValueError(f"fastv_prune_schedule layers must be strictly increasing, got: {value}")
    if any(left < right for left, right in zip(targets, targets[1:])):
        raise ValueError(f"fastv_prune_schedule targets must be non-increasing, got: {value}")
    return schedule


def resolve_backbone_spec(model_name: str, specs: Iterable[DiffBackboneSpec]) -> Optional[DiffBackboneSpec]:
    for spec in specs:
        if spec.matches(model_name):
            return spec
    return None


def get_all_diff_backbone_specs() -> Tuple[DiffBackboneSpec, ...]:
    from .videollava_diff import VIDEOLLAVA_DIFF_SPEC

    specs = [VIDEOLLAVA_DIFF_SPEC]
    # Image-backbone presets live on the ablation/backbone branch; import them
    # when present so this branch stays usable for those runs too.
    try:
        from .cambrian_diff import CAMBRIAN_DIFF_SPEC
        from .convllava_diff import CONVLLAVA_DIFF_SPEC
        from .llava_onevision_diff import LLAVA_ONEVISION_DIFF_SPEC
        from .qwen25_vl_diff import QWEN25_VL_DIFF_SPEC
    except ImportError:
        pass
    else:
        specs.extend(
            (
                QWEN25_VL_DIFF_SPEC,
                LLAVA_ONEVISION_DIFF_SPEC,
                CONVLLAVA_DIFF_SPEC,
                CAMBRIAN_DIFF_SPEC,
            )
        )
    return tuple(specs)
