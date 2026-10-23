# Copyright 2023 Haotian Liu and FastV authors (PKU NLP).
# FastV logic adapted from https://github.com/pkunlp-icler/FastV (ECCV 2024).
# This file is a standalone extension for LLaVA-PruMerge; does not modify upstream transformers.

"""LlamaModel + FastV inplace 剪枝，视觉 token 排名使用双差分（``fastv_diff``）。

Requires ``output_attentions=True`` internally during prefill to read layer (K-1) attentions.
Use ``model.generate(..., use_cache=False)`` — KV cache is incompatible with inplace pruning.
"""

from typing import List, Optional, Tuple, Union
import functools
import inspect
import os
import types

import torch

from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, logger

from llava.constants import IMAGE_TOKEN_INDEX

from .fastv_diff import fastv_image_topk_indices_diverse

# --- SparseVLM+ optional scoring tweaks (env-gated, default OFF) --------------
# Both are opt-in and only change the token-scoring reduction; when unset the
# behavior is byte-identical to plain head-mean scoring, so no other backbone /
# experiment is affected unless the env var is explicitly set.
#   FASTV_PRIORITY_HEADS_K > 0  -> SparseVLM+ §4.3 select_attn_head_by_sum:
#       average only the top-K heads ranked by text->visual attention mass.
#   FASTV_GRAVITY_CORRECTION=1  -> SparseVLM+ §4.2 attention gravity correction:
#       divide attention by the pure-RoPE positional kernel before scoring.
_FASTV_PRIORITY_HEADS_K = int(os.environ.get("FASTV_PRIORITY_HEADS_K", "0") or 0)
_FASTV_GRAVITY_CORRECTION = os.environ.get("FASTV_GRAVITY_CORRECTION", "0").strip() == "1"

if _FASTV_PRIORITY_HEADS_K > 0 or _FASTV_GRAVITY_CORRECTION:
    print(
        f"[FastV+diff] scoring tweaks ACTIVE: priority_heads_k={_FASTV_PRIORITY_HEADS_K}, "
        f"gravity_correction={_FASTV_GRAVITY_CORRECTION}"
    )

_FASTV_GRAVITY_WARNED = set()


def _fastv_gravity_warn_once(key, msg):
    if key not in _FASTV_GRAVITY_WARNED:
        _FASTV_GRAVITY_WARNED.add(key)
        print(f"[FastV+diff][WARN] {msg}")


def _fastv_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _fastv_rope_gravity_kernel(position_embeddings, model=None):
    """SparseVLM+ §4.2: positional attention kernel of all-ones q/k under RoPE.

    Mirrors the official code (ones q/k -> apply RoPE -> q @ k^T / sqrt(d)). The
    kernel is identical across heads (all-ones inputs share cos/sin), so a
    single [L, L] matrix is returned.

    Supported rotary shapes:
    - standard 1D RoPE: cos/sin [L, D] or [B, L, D]
    - Qwen2.5-VL M-RoPE: cos/sin [3, B, L, D]; the effective cos/sin is composed
      from the (temporal, height, width) components per config
      rope_scaling["mrope_section"], exactly like apply_multimodal_rotary_pos_emb,
      so the kernel matches the positional bias the attention actually applies.

    Any other shape (or missing mrope metadata) warns once and returns None so
    callers skip the correction instead of crashing.
    """
    if position_embeddings is None:
        return None
    cos, sin = position_embeddings
    cos = cos.to(dtype=torch.float32)
    sin = sin.to(dtype=torch.float32)
    if cos.dim() == 2:  # [L, D] -> [1, L, D]
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    elif cos.dim() == 4 and int(cos.shape[0]) == 3:
        # Qwen2.5-VL M-RoPE: interleave the 3 components along head_dim the same
        # way apply_multimodal_rotary_pos_emb does (mrope_section covers half the
        # head_dim; the list is doubled because cos/sin store [freqs, freqs]).
        rope_scaling = getattr(getattr(model, "config", None), "rope_scaling", None)
        mrope_section = rope_scaling.get("mrope_section") if isinstance(rope_scaling, dict) else None
        if not mrope_section:
            _fastv_gravity_warn_once(
                "mrope_section",
                "gravity correction: M-RoPE cos/sin detected but config.rope_scaling['mrope_section'] "
                "is unavailable; skipping correction.",
            )
            return None
        sections = list(mrope_section) * 2
        if sum(sections) != int(cos.shape[-1]):
            _fastv_gravity_warn_once(
                "mrope_sum",
                f"gravity correction: mrope_section {mrope_section} does not cover head_dim "
                f"{int(cos.shape[-1])}; skipping correction.",
            )
            return None
        cos = torch.cat([chunk[i % 3] for i, chunk in enumerate(cos.split(sections, dim=-1))], dim=-1)
        sin = torch.cat([chunk[i % 3] for i, chunk in enumerate(sin.split(sections, dim=-1))], dim=-1)
    if cos.dim() != 3:
        _fastv_gravity_warn_once(
            f"shape:{tuple(cos.shape)}",
            f"gravity correction: unsupported rotary embedding shape {tuple(cos.shape)}; skipping correction.",
        )
        return None
    head_dim = int(cos.shape[-1])
    ones = torch.ones((1, cos.shape[-2], head_dim), device=cos.device, dtype=torch.float32)
    q_rot = ones * cos[:1] + _fastv_rotate_half(ones) * sin[:1]
    kernel = (q_rot[0] @ q_rot[0].transpose(0, 1)) / (head_dim ** 0.5)  # [L, L]
    return kernel


def _fastv_scoring_head_mean(attn_weights, sys_len, n_img, gravity_kernel=None):
    """Reduce per-head attention [B, H, L, L] to the [L, L] scoring matrix.

    Default path is exactly ``torch.mean(attn_weights, dim=1)[0]`` (all heads,
    the pre-existing behavior). Optional tweaks:

    - Priority heads (§4.3): with FASTV_PRIORITY_HEADS_K > 0, rank heads by total
      text->visual attention mass and average only the top-K. Head selection runs
      on the raw (pre-gravity) attention, matching official select_attn_head_by_sum,
      and reduces H before any fp32 work.
    - Gravity correction (§4.2): with a gravity_kernel, divide the head-mean by the
      (head-identical) kernel. Equivalent to per-head division since the kernel is
      shared and division is linear -- a single [L, L] op instead of an fp32
      [H, L, L] copy, so ~H x less VRAM.
    """
    attn = attn_weights[0]  # [H, L, L]; FastV scoring assumes batch size 1
    k = _FASTV_PRIORITY_HEADS_K
    seq_len = int(attn.shape[-1])
    img_start = max(0, min(int(sys_len), seq_len))
    img_end = max(img_start, min(img_start + int(n_img), seq_len))
    if 0 < k < int(attn.shape[0]) and img_start < img_end < seq_len:
        head_mass = attn[:, img_end:, img_start:img_end].sum(dim=(1, 2))
        top_heads = head_mass.topk(k).indices
        attn = attn.index_select(0, top_heads)
    elif k > 0:
        # K was requested but unusable -- say so once instead of silently
        # falling back to the all-head mean (indistinguishable from baseline).
        _fastv_gravity_warn_once(
            "priority_heads_skip",
            f"priority heads: K={k} requested but skipped "
            f"(heads={int(attn.shape[0])}, sys_len={img_start}, img_end={img_end}, seq_len={seq_len}).",
        )
    scores = attn.mean(dim=0)  # [L, L]; reduce heads first to keep fp32 work tiny
    if gravity_kernel is not None and gravity_kernel.shape[-1] == scores.shape[-1]:
        scores = scores.to(dtype=torch.float32) / gravity_kernel
        # The ones-RoPE kernel can cross zero at some relative distances;
        # neutralize the resulting inf/NaN entries instead of propagating them.
        scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    return scores


def _past_key_values_has_content(past_key_values) -> bool:
    """True only when KV cache actually contains tokens.

    Newer transformers may pass an empty ``DynamicCache`` even with
    ``use_cache=False``; treat that as no past so FastV prefill still runs.
    """
    if past_key_values is None:
        return False
    get_seq_length = getattr(past_key_values, "get_seq_length", None)
    if callable(get_seq_length):
        try:
            return int(get_seq_length()) > 0
        except Exception:
            pass
    if isinstance(past_key_values, (list, tuple)):
        return len(past_key_values) > 0
    return True


def _apply_cambrian_sva_after_layer(
    model,
    layer_idx: int,
    hidden_states: torch.Tensor,
    vision_tower_aux_feature_list,
    vision_tower_aux_attention_masks_list,
    final_vision_feature_size,
    global_context_feature,
) -> torch.Tensor:
    """Run Cambrian mid-layer Spatial Vision Aggregator if this layer is an SVA step.

    FastV replaces ``CambrianLlamaModel.forward`` and would otherwise skip SVA,
    leaving vision tokens as unrefined queries (often empty / degenerate answers).
    After FastV has changed the image-token layout, callers should stop invoking this.
    """
    if vision_tower_aux_feature_list is None:
        return hidden_states
    if getattr(model.config, "connector_only", True):
        return hidden_states
    sampler_layers = getattr(model, "vision_sampler_layers", None)
    if sampler_layers is None or len(sampler_layers) == 0:
        return hidden_states

    cross_layers_start_idx = int(model.config.start_of_vision_sampler_layers)
    cross_index_step = int(model.config.stride_of_vision_sampler_layers)
    cross_layers_start_idx_list = [
        cross_layers_start_idx + cross_index * cross_index_step for cross_index in range(len(sampler_layers))
    ]
    if layer_idx not in cross_layers_start_idx_list:
        return hidden_states

    sampler = sampler_layers[(layer_idx - cross_layers_start_idx) // cross_index_step]
    latent_query_start_idx = int(getattr(model, "_fastv_runtime_image_start", model.config.image_position))

    if final_vision_feature_size is None:
        image_token_len_per_side = int(model.config.image_token_len**0.5)
        latent_query_newline_num = int(model.config.image_token_len) + image_token_len_per_side
        latent_query_num = int(model.config.image_token_len)
        if hidden_states.shape[1] < latent_query_start_idx + latent_query_newline_num:
            return hidden_states
        latent_query_with_newline = hidden_states[
            :, latent_query_start_idx : latent_query_start_idx + latent_query_newline_num, :
        ].clone()
        bs = latent_query_with_newline.shape[0]
        latent_query_with_newline = latent_query_with_newline.view(
            bs, image_token_len_per_side, image_token_len_per_side + 1, -1
        )
        latent_query = latent_query_with_newline[:, :, :-1, :]
        newline_embd = latent_query_with_newline[:, :, -1:, :]
        vision_feats = [feat.to(latent_query.dtype) for feat in vision_tower_aux_feature_list]
        latent_query = latent_query.view(bs * latent_query_num, 1, -1)
        latent_query = sampler(
            latent_query,
            global_context_feature,
            *vision_feats,
            *vision_tower_aux_attention_masks_list,
        )
        latent_query = latent_query.view(bs, image_token_len_per_side, image_token_len_per_side, -1)
        latent_query_with_newline = torch.cat([latent_query, newline_embd], 2).flatten(1, 2)
        hidden_states = hidden_states.clone()
        hidden_states[
            :, latent_query_start_idx : latent_query_start_idx + latent_query_newline_num
        ] = latent_query_with_newline
        return hidden_states

    bs = len(final_vision_feature_size)
    latent_query_num_list = []
    newline_embd_list = []
    latent_query_list = []
    for batch_i in range(bs):
        cur_h, cur_w = final_vision_feature_size[batch_i]
        cur_latent_query_newline_num = cur_h * (cur_w + 1)
        if hidden_states.shape[1] < latent_query_start_idx + cur_latent_query_newline_num:
            return hidden_states
        cur_latent_query_with_newline = hidden_states[
            batch_i : batch_i + 1,
            latent_query_start_idx : latent_query_start_idx + cur_latent_query_newline_num,
            :,
        ].clone()
        cur_latent_query_with_newline = cur_latent_query_with_newline.view(1, cur_h, cur_w + 1, -1)
        cur_latent_query = cur_latent_query_with_newline[:, :, :-1, :]
        cur_newline_embd = cur_latent_query_with_newline[:, :, -1:, :]
        latent_query_num_list.append(cur_h * cur_w)
        latent_query_list.append(cur_latent_query.contiguous().view(cur_h * cur_w, 1, -1))
        newline_embd_list.append(cur_newline_embd)

    latent_query = torch.cat(latent_query_list, 0)
    vision_feats = [feat.to(latent_query.dtype) for feat in vision_tower_aux_feature_list]
    latent_query = sampler(
        latent_query,
        global_context_feature,
        *vision_feats,
        *vision_tower_aux_attention_masks_list,
    )
    latent_query = torch.split(latent_query, latent_query_num_list, 0)
    hidden_states = hidden_states.clone()
    for batch_i in range(bs):
        cur_h, cur_w = final_vision_feature_size[batch_i]
        cur_latent_query = latent_query[batch_i].view(1, cur_h, cur_w, -1)
        cur_newline_embd = newline_embd_list[batch_i]
        cur_latent_query_newline_num = cur_h * (cur_w + 1)
        cur_latent_query_with_newline = torch.cat([cur_latent_query, cur_newline_embd], 2).flatten(1, 2)
        hidden_states[
            batch_i : batch_i + 1,
            latent_query_start_idx : latent_query_start_idx + cur_latent_query_newline_num,
        ] = cur_latent_query_with_newline
    return hidden_states


def _apply_cambrian_subset_sva_after_layer(
    model,
    layer_idx: int,
    hidden_states: torch.Tensor,
    vision_tower_aux_feature_list,
    vision_tower_aux_attention_masks_list,
    final_vision_feature_size,
    global_context_feature,
    sys_length: int,
    kept_patch_ids,
    kept_patch_block_locals,
):
    """SVA refinement after pruning has shrunk the Cambrian visual block.

    ``_apply_cambrian_sva_after_layer`` requires a full HxW patch grid, which no
    longer exists once pruning drops patches. Here we rebuild a full-size latent
    query (grid order), overwrite the surviving-patch rows with their current
    hidden states, run the *unmodified* sampler (so its per-query indexing into
    the vision features stays valid), then scatter only the surviving-patch
    outputs back into the compacted block. Pruned rows are computed but dropped.

    Returns ``(hidden_states, sva_ok)``. ``sva_ok`` is set False (and the update
    skipped) whenever the layout cannot be safely reconstructed, so callers fall
    back to the pre-fix behavior of skipping later SVA rather than corrupting it.
    """
    if vision_tower_aux_feature_list is None:
        return hidden_states, True
    if getattr(model.config, "connector_only", True):
        return hidden_states, True
    sampler_layers = getattr(model, "vision_sampler_layers", None)
    if sampler_layers is None or len(sampler_layers) == 0:
        return hidden_states, True

    cross_layers_start_idx = int(model.config.start_of_vision_sampler_layers)
    cross_index_step = int(model.config.stride_of_vision_sampler_layers)
    cross_layers_start_idx_list = [
        cross_layers_start_idx + cross_index * cross_index_step for cross_index in range(len(sampler_layers))
    ]
    if layer_idx not in cross_layers_start_idx_list:
        return hidden_states, True

    if kept_patch_ids is None or kept_patch_block_locals is None:
        return hidden_states, False

    # Cambrian's prepare_inputs always returns final_vision_feature_size (a
    # per-sample (h, w) list, unpadded to the image aspect ratio) even for single
    # images. The pruner tracks patch ids in that same HxW row-major space, so we
    # size the rebuilt latent-query grid from it. FastV pruning itself only
    # supports batch size 1; anything else falls back to skipping later SVA.
    latent_query_num = int(model.config.image_token_len)  # square-grid fallback
    if final_vision_feature_size is not None:
        if len(final_vision_feature_size) != 1 or int(hidden_states.shape[0]) != 1:
            if not getattr(model, "_fastv_warned_subset_sva_batched", False):
                print(
                    "[FastV+diff][WARN] Cambrian subset-SVA supports batch size 1 only; "
                    "skipping SVA after pruning."
                )
                model._fastv_warned_subset_sva_batched = True
            return hidden_states, False
        cur_h, cur_w = final_vision_feature_size[0]
        if int(cur_h) <= 0 or int(cur_w) <= 0:
            return hidden_states, False
        latent_query_num = int(cur_h) * int(cur_w)

    sampler = sampler_layers[(layer_idx - cross_layers_start_idx) // cross_index_step]
    image_start = int(sys_length)

    device = hidden_states.device
    kept_patch_ids = kept_patch_ids.to(device=device, dtype=torch.long)
    kept_patch_block_locals = kept_patch_block_locals.to(device=device, dtype=torch.long)
    n_kept = int(kept_patch_ids.numel())
    if n_kept == 0 or int(kept_patch_block_locals.numel()) != n_kept:
        return hidden_states, False

    seq_len = int(hidden_states.shape[1])
    kept_global = image_start + kept_patch_block_locals
    if int(kept_global.max().item()) >= seq_len or int(kept_global.min().item()) < 0:
        return hidden_states, False
    if int(kept_patch_ids.max().item()) >= latent_query_num or int(kept_patch_ids.min().item()) < 0:
        return hidden_states, False

    bs = int(hidden_states.shape[0])
    hidden_dim = int(hidden_states.shape[-1])

    # Build full-size latent query (bs, 576, C). Surviving patches carry their
    # current hidden state at their original grid id; pruned slots are zero
    # placeholders whose sampler outputs we discard. Safe because the sampler is
    # per-query cross-attention (query seq len == 1, no query<->query attention),
    # so a zero placeholder row cannot leak into a surviving patch's output.
    full_latent = hidden_states.new_zeros((bs, latent_query_num, hidden_dim))
    survivor_hidden = hidden_states[:, kept_global, :]  # (bs, n_kept, C)
    full_latent[:, kept_patch_ids, :] = survivor_hidden

    latent_query = full_latent.view(bs * latent_query_num, 1, hidden_dim)
    vision_feats = [feat.to(latent_query.dtype) for feat in vision_tower_aux_feature_list]
    try:
        refined = sampler(
            latent_query,
            global_context_feature,
            *vision_feats,
            *vision_tower_aux_attention_masks_list,
        )
    except Exception as exc:  # pragma: no cover - defensive: unexpected sampler contract
        if not getattr(model, "_fastv_warned_subset_sva_error", False):
            print(f"[FastV+diff][WARN] Cambrian subset-SVA sampler call failed ({exc}); skipping later SVA.")
            model._fastv_warned_subset_sva_error = True
        return hidden_states, False

    refined = refined.view(bs, latent_query_num, hidden_dim)
    hidden_states = hidden_states.clone()
    hidden_states[:, kept_global, :] = refined[:, kept_patch_ids, :]
    return hidden_states, True


def _compute_llama_position_embeddings(model, hidden_states, position_ids):
    rotary_emb = getattr(model, "rotary_emb", None)
    if rotary_emb is None and hasattr(model, "layers") and len(model.layers) > 0:
        rotary_emb = getattr(model.layers[0].self_attn, "rotary_emb", None)
    if rotary_emb is None or position_ids is None:
        return None
    params = inspect.signature(rotary_emb.forward).parameters
    if "seq_len" in params and "position_ids" not in params:
        # Video-LLaVA's transformers 4.31 returns a full cached rotary table;
        # newer backbones return embeddings already indexed by position_ids.
        table_length = int(position_ids.max().item()) + 1
        cos, sin = rotary_emb(hidden_states, seq_len=table_length)
        cos = cos.reshape(-1, cos.shape[-1])
        sin = sin.reshape(-1, sin.shape[-1])
        return cos[position_ids], sin[position_ids]
    try:
        return rotary_emb(hidden_states, position_ids)
    except TypeError:
        return rotary_emb(hidden_states, position_ids=position_ids)


def _wrap_base_forward_with_position_embeddings(original_forward):
    """Make older Cambrian-style Llama forwards work on transformers>=4.49.

    Those forwards call decoder layers without ``position_embeddings``, but new
    ``LlamaAttention`` requires ``(cos, sin)``.
    """

    def wrapped(self, *args, **kwargs):
        original_layer_forwards = []

        def _make_layer_forward(orig_fwd):
            params = inspect.signature(orig_fwd).parameters
            accepts_positions = "position_embeddings" in params or any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
            def layer_forward(hidden_states, *layer_args, **layer_kwargs):
                if accepts_positions and layer_kwargs.get("position_embeddings") is None:
                    pos_ids = layer_kwargs.get("position_ids")
                    if pos_ids is None:
                        pos_ids = kwargs.get("position_ids")
                    pos_emb = _compute_llama_position_embeddings(self, hidden_states, pos_ids)
                    if pos_emb is not None:
                        layer_kwargs["position_embeddings"] = pos_emb
                return orig_fwd(hidden_states, *layer_args, **layer_kwargs)

            return layer_forward

        try:
            for layer in getattr(self, "layers", []):
                original_layer_forwards.append(layer.forward)
                layer.forward = _make_layer_forward(layer.forward)
            call_kwargs = kwargs
            try:
                sig = inspect.signature(original_forward)
                if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                    allowed = {name for name in sig.parameters if name != "self"}
                    call_kwargs = {k: v for k, v in kwargs.items() if k in allowed}
            except (TypeError, ValueError):
                pass
            return original_forward(self, *args, **call_kwargs)
        finally:
            for layer, orig in zip(getattr(self, "layers", []), original_layer_forwards):
                layer.forward = orig

    return wrapped

# 显式多阶段剪枝：在 layer 执行完成后剪枝（layer 从 0 计数）
# key = 最终保留视觉 token 数；value = [(layer, target_keep), ...]
# _FASTV_PRUNE_SCHEDULES = {
#     20: [(2, 66), (6, 34), (15, 20)],
#     28: [(2, 246), (6, 54), (15, 28)],
#     60: [(2, 238), (6, 108), (15, 60)],
#     118: [(2, 300), (6, 200), (15, 118)],
#     181: [(2, 392), (6, 266), (15, 181)],
# }
_FASTV_PRUNE_SCHEDULES = {
    20:  [(2, 102), (8, 34),  (19, 20)],    # 等效 64
    28:  [(2, 251), (8, 54),  (19, 28)],    # 等效 96
    60:  [(2, 253), (8, 108), (19, 60)],    # 等效 128
    118: [(2, 308), (8, 200), (19, 118)],   # 等效 192
    181: [(2, 394), (8, 266), (19, 181)],   # 等效 256
}
# RETAIN_TOKN 配置名 → 上表 key（脚本 KEEP_TOKENS=64 等价于最终 20）
_FASTV_PRUNE_SCHEDULE_ALIASES = {64: 20, 96: 28, 128: 60, 192: 118, 256: 181}

# _FASTV_PRUNE_SCHEDULES = {
#     33:  [(2, 67),  (6, 35),  (15, 33)],    # 等效 64
#     49:  [(2, 242), (6, 55),  (15, 49)],    # 等效 96
#     81:  [(2, 236), (6, 111), (15, 81)],    # 等效 128
#     141: [(2, 303), (6, 199), (15, 141)],   # 等效 192
#     205: [(2, 390), (6, 267), (15, 205)],   # 等效 256
# }
#
# # RETAIN_TOKN 配置名 → 上表 key
# _FASTV_PRUNE_SCHEDULE_ALIASES = {
#     64: 33,
#     96: 49,
#     128: 81,
#     192: 141,
#     256: 205,
# }

def resolve_fastv_prune_schedule(keep_tokens: int):
    key = _FASTV_PRUNE_SCHEDULE_ALIASES.get(int(keep_tokens), int(keep_tokens))
    return _FASTV_PRUNE_SCHEDULES.get(key)


def patch_llama_rotary_emb_for_fastv(llama_inner: LlamaModel, rope_table_len: int = 1000) -> None:
    """对齐 FastV 官方思路 + 处理长 prompt。

    剪枝后 ``position_ids = keep_indexs``，索引可达**剪枝前**全长（TextVQA 带长 OCR 时可能 >1000）。
    仅 ``max(seq_len, rope_table_len)`` 仍会在 ``apply_rotary_pos_emb`` 里 `cos[position_ids]` 越界。
    因此在每条前向里用 ``_fastv_rope_index_ub = keep_indexs.max() + 1`` 动态抬高 RoPE 表长：
    ``seq_len = max(传入, rope_table_len, _fastv_rope_index_ub)``。
    """
    if getattr(llama_inner, "_fastv_rope_forward_patched", False):
        return
    rope_table_len = int(rope_table_len)
    for layer in llama_inner.layers:
        self_attn = getattr(layer, "self_attn", None)
        rope = getattr(self_attn, "rotary_emb", None)
        if rope is None:
            continue
        if getattr(rope, "_fastv_rope_forward_patched", False):
            continue
        orig_forward = rope.forward

        @functools.wraps(orig_forward)
        def _wrapped_fwd(
            *args,
            __orig=orig_forward,
            __min_static=rope_table_len,
            __lm=llama_inner,
            **kwargs,
        ):
            need = __min_static
            dyn = getattr(__lm, "_fastv_rope_index_ub", None)
            if dyn is not None:
                need = max(need, int(dyn))
            if kwargs.get("seq_len", None) is not None:
                kwargs = dict(kwargs)
                kwargs["seq_len"] = max(int(kwargs["seq_len"]), need)
            return __orig(*args, **kwargs)

        rope.forward = _wrapped_fwd
        rope._fastv_rope_forward_patched = True
    llama_inner._fastv_rope_forward_patched = True
    llama_inner.fast_v_rope_table_len = rope_table_len


class LlamaModelFastVDiff(LlamaModel):
    """``LlamaModel`` + FastV inplace；剪枝分数见 ``fastv_diff``（可关 ``use_fastv_diff`` 退回原版注意力）。"""

    def __init__(self, config):
        for name, value in (
            ("attention_dropout", 0.0),
            ("attention_bias", False),
            ("mlp_bias", False),
        ):
            if not hasattr(config, name):
                setattr(config, name, value)
        super().__init__(config)
        # Populated by ``configure_llama_fastv_diff`` after load; all off by default.
        self.use_fast_v = False
        self.fast_v_inplace = True
        self.fast_v_sys_length = 35
        self.fast_v_image_token_length = 576
        self.fast_v_attention_rank = 288
        self.fast_v_agg_layer = 2
        self.fast_v_rope_positions_after_prune = "relative"
        self.use_fastv_diff = True
        self.fastv_diff_lambda_tt = 1.0
        self.fastv_diff_stage2_layer_offset = 2
        self.fastv_diff_stage2_diversity_gamma = 0.20
        self.fastv_prune_schedule = None
        # When set (e.g. OneVision=729), scale schedule targets by n_img/ref_len.
        self.fastv_prune_schedule_ref_image_len = None

    def _call_base_llama_forward(self, **fwd_kwargs):
        """Call the underlying LlamaModel forward.

        For ``LlamaModelFastVDiff`` subclasses this is ``super().forward``.
        For external backbones patched via ``patch_llama_like_model_fastv_diff``,
        ``super()`` is invalid (instance is not a subtype of LlamaModelFastVDiff),
        so we call the saved original unbound forward instead.
        """
        base_forward = getattr(self, "_fastv_base_forward", None)
        unbound = base_forward is not None
        if not unbound:
            base_forward = super().forward
        try:
            sig = inspect.signature(base_forward)
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                fwd_kwargs = {k: v for k, v in fwd_kwargs.items() if k in sig.parameters}
        except (TypeError, ValueError):
            pass
        if unbound:
            return base_forward(self, **fwd_kwargs)
        return base_forward(**fwd_kwargs)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        user_output_attentions = output_attentions

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        use_fastv = getattr(self, "use_fast_v", False) and getattr(self, "fast_v_inplace", True)

        if not use_fastv or _past_key_values_has_content(past_key_values):
            return LlamaModelFastVDiff._call_base_llama_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
                **kwargs,
            )

        # Prefill FastV path: empty DynamicCache must not be indexed like a legacy list.
        past_key_values = None
        if use_cache:
            msg = (
                "FastV inplace pruning is not compatible with use_cache=True. "
                "Forcing use_cache=False for this forward. Prefer model.generate(..., use_cache=False)."
            )
            if hasattr(logger, "warning_once"):
                logger.warning_once(msg)
            else:
                logger.warning(msg)
            use_cache = False

        if self.gradient_checkpointing and self.training:
            return LlamaModelFastVDiff._call_base_llama_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=user_output_attentions if user_output_attentions is not None else output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
                **kwargs,
            )

        # Attention weights from layer (K-1) are needed to select tokens before
        # layer K, but ONLY at the scoring/prune layers -- which the per-layer
        # `layer_out_att` (need_attn_for_prune / prune_map) already turns on.
        # Do NOT force it globally: that made every layer materialize an fp32
        # [B, H, L, L] attention matrix AND retain it in all_self_attns, blowing
        # up VRAM on long visual sequences (e.g. llava_onevision). Honor the
        # caller's request; otherwise fall back to the config default.
        output_attentions = (
            user_output_attentions if user_output_attentions is not None else output_attentions
        )

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
        else:
            raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")

        seq_length_with_past = seq_length
        past_key_values_length = 0

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.long()
            if position_ids.dim() == 2:
                position_ids = position_ids.view(-1, seq_length)

        if cache_position is None or int(cache_position.numel()) != int(seq_length):
            cache_position = torch.arange(seq_length, dtype=torch.long, device=position_ids.device)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        def _prepare_fastv_decoder_attention_mask(mask, cur_batch_size, cur_seq_length, cur_inputs_embeds):
            if hasattr(self, "_prepare_decoder_attention_mask"):
                return self._prepare_decoder_attention_mask(
                    mask, (cur_batch_size, cur_seq_length), cur_inputs_embeds, 0
                )

            dtype = cur_inputs_embeds.dtype
            device = cur_inputs_embeds.device
            min_dtype = torch.finfo(dtype).min
            # torch<2.1 CUDA triu does not support bfloat16; build in float32 then cast.
            causal_mask = torch.full(
                (cur_seq_length, cur_seq_length), min_dtype, dtype=torch.float32, device=device
            )
            causal_mask = torch.triu(causal_mask, diagonal=1).to(dtype)
            causal_mask = causal_mask[None, None, :, :].expand(cur_batch_size, 1, cur_seq_length, cur_seq_length)

            if mask is not None:
                if mask.dim() == 2:
                    padding_mask = mask[:, None, None, :].eq(0)
                    causal_mask = causal_mask.masked_fill(padding_mask[:, :, :, :cur_seq_length], min_dtype)
                elif mask.dim() == 4:
                    causal_mask = causal_mask + mask[:, :, :cur_seq_length, :cur_seq_length].to(dtype=dtype)
            return causal_mask

        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, seq_length_with_past), dtype=torch.bool, device=inputs_embeds.device
            )
        attention_mask = _prepare_fastv_decoder_attention_mask(attention_mask, batch_size, seq_length, inputs_embeds)

        hidden_states = inputs_embeds

        if self.gradient_checkpointing and self.training:
            if use_cache:
                _w = "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                if hasattr(logger, "warning_once"):
                    logger.warning_once(_w)
                else:
                    logger.warning(_w)
                use_cache = False

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        SYS_LENGTH = int(getattr(self, "_fastv_runtime_image_start", self.fast_v_sys_length))
        IMAGE_TOKEN_LENGTH = int(getattr(self, "_fastv_runtime_n_image", self.fast_v_image_token_length))
        FINAL_ATTENTION_RANK = self.fast_v_attention_rank
        # 同 fastv：AGG_LAYER = fastv_k，表示第一阶段从第几层开始做删减图像 token
        AGG_LAYER = self.fast_v_agg_layer
        stage2_offset = int(getattr(self, "fastv_diff_stage2_layer_offset", 2))
        use_two_stage = stage2_offset > 0
        STAGE2_LAYER = min(len(self.layers) - 1, AGG_LAYER + stage2_offset) if use_two_stage else AGG_LAYER
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        # Cambrian SVA kwargs (ignored by plain Llama FastV).
        vision_tower_aux_feature_list = kwargs.get("vision_tower_aux_feature_list")
        vision_tower_aux_attention_masks_list = kwargs.get("vision_tower_aux_attention_masks_list")
        final_vision_feature_size = kwargs.get("final_vision_feature_size")
        global_context_feature = kwargs.get("global_context_feature")
        cambrian_sva_ok = vision_tower_aux_feature_list is not None and hasattr(self, "vision_sampler_layers")
        cambrian_patch_candidate_locals = None
        cambrian_patch_original_ids = None
        if cambrian_sva_ok and hasattr(self.config, "image_token_len"):
            # Cambrian inserts Hx(W+1) tokens (spatial patches + one newline per row).
            # The grid is NOT always square: prepare_inputs unpads vision features to
            # the image aspect ratio and reports the true (H, W) per sample in
            # final_vision_feature_size (e.g. 16x24 for wide ChartQA charts). Deriving
            # the block from config.image_token_len alone (24x24 -> 600 tokens) would
            # extend the "image segment" into the question text, letting the pruner
            # score and delete question tokens as if they were patches.
            grid_side = int(int(self.config.image_token_len) ** 0.5)
            grid_h, grid_w = grid_side, grid_side
            if final_vision_feature_size is not None and len(final_vision_feature_size) == 1:
                fvs = final_vision_feature_size[0]
                if fvs is not None and len(fvs) == 2 and int(fvs[0]) > 0 and int(fvs[1]) > 0:
                    grid_h, grid_w = int(fvs[0]), int(fvs[1])
            IMAGE_TOKEN_LENGTH = grid_h * (grid_w + 1)
            self._fastv_cambrian_visual_token_len = int(IMAGE_TOKEN_LENGTH)
            self._fastv_cambrian_patch_candidate_count = int(grid_h * grid_w)
            self._fastv_cambrian_aux_visual_token_count = int(grid_h)
            if hasattr(self.config, "image_position") and not hasattr(self, "_fastv_runtime_image_start"):
                SYS_LENGTH = int(self.config.image_position)
            cambrian_patch_candidate_locals = torch.tensor(
                [row * (grid_w + 1) + col for row in range(grid_h) for col in range(grid_w)],
                device=device,
                dtype=torch.long,
            )
            # Original patch id (0..H*W-1, row-major over the HxW grid) for each
            # surviving patch, aligned 1:1 with cambrian_patch_candidate_locals.
            # subset-SVA uses these to rebuild the full-grid latent query after
            # pruning has changed the in-block positions.
            cambrian_patch_original_ids = torch.tensor(
                [row * grid_w + col for row in range(grid_h) for col in range(grid_w)],
                device=device,
                dtype=torch.long,
            )

        prune_schedule = getattr(self, "fastv_prune_schedule", None)
        prune_map = {int(layer): int(target) for layer, target in prune_schedule} if prune_schedule else None

        layer_outputs = None
        # 每条序列开始前清掉；若剪枝后需要扩大 RoPE 表长度，会在下面写入最大位置
        self._fastv_rope_index_ub = None
        current_n_img = None
        stage2_enabled = False
        cur_attn_mask = attention_mask
        # Cambrian subset-SVA state: once pruning shrinks the visual block, later
        # SVA steps run only over surviving patches, indexed by their original id.
        cambrian_pruned = False
        cambrian_kept_patch_ids = None

        def _select_positions(values, keep_indexs):
            if values is None:
                return None
            if values.dim() == 3:
                return values[:, :, keep_indexs]
            if values.dim() == 2:
                return values[:, keep_indexs]
            if values.dim() == 1:
                return values[keep_indexs]
            return values

        def _make_relative_position_ids(new_seq_length):
            base = torch.arange(new_seq_length, device=device, dtype=torch.long)
            if position_ids.dim() == 3:
                return base.view(1, 1, -1).expand(position_ids.shape[0], batch_size, -1)
            return base.unsqueeze(0).expand(batch_size, -1)

        def _compute_position_embeddings(cur_hidden_states):
            return _compute_llama_position_embeddings(self, cur_hidden_states, position_ids)

        def _call_decoder_layer(decoder_layer, cur_hidden_states, cur_attention_mask, layer_out_att, past_key_value):
            layer_kwargs = {
                "attention_mask": cur_attention_mask,
                "position_ids": position_ids,
                "past_key_value": past_key_value,
                "output_attentions": layer_out_att,
                "use_cache": use_cache,
                "cache_position": cache_position,
            }
            try:
                params = inspect.signature(decoder_layer.forward).parameters
                accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                if accepts_kwargs or "position_embeddings" in params:
                    pos_emb = _compute_position_embeddings(cur_hidden_states)
                    if pos_emb is not None:
                        layer_kwargs["position_embeddings"] = pos_emb
                if not accepts_kwargs:
                    layer_kwargs = {k: v for k, v in layer_kwargs.items() if k in params}
            except (TypeError, ValueError):
                pass
            return decoder_layer(cur_hidden_states, **layer_kwargs)

        def _apply_token_keeps(cur_hidden_states, keep_indexs):
            nonlocal position_ids, cache_position, cur_attn_mask
            seq_len_now = int(cur_hidden_states.shape[1])
            keep_indexs = keep_indexs.to(device=device)
            keep_indexs = keep_indexs[(keep_indexs >= 0) & (keep_indexs < seq_len_now)]
            keep_indexs = keep_indexs.sort().values
            if keep_indexs.numel() == 0:
                return cur_hidden_states, cur_attn_mask
            new_seq_length = int(keep_indexs.shape[0])
            cur_hidden_states = cur_hidden_states[:, keep_indexs, :]
            pos_mode = getattr(self, "fast_v_rope_positions_after_prune", "relative")
            if pos_mode == "absolute":
                position_ids = _select_positions(position_ids, keep_indexs)
                cache_position = _select_positions(cache_position, keep_indexs)
                if position_ids is not None:
                    self._fastv_rope_index_ub = int(position_ids.max().item()) + 1
            else:
                position_ids = _make_relative_position_ids(new_seq_length)
                cache_position = torch.arange(new_seq_length, device=device, dtype=torch.long)
                self._fastv_rope_index_ub = None
            cur_attn_mask = _prepare_fastv_decoder_attention_mask(None, batch_size, new_seq_length, cur_hidden_states)
            return cur_hidden_states, cur_attn_mask

        def _prune_image_tokens(last_layer_attention_avg, cur_hidden_states, n_img, target_keep, candidate_local_indices=None, patch_original_ids=None):
            nonlocal position_ids, cache_position
            seq_len_now = int(cur_hidden_states.shape[1])
            sys_len_now = max(0, min(int(SYS_LENGTH), seq_len_now))
            n_img = max(0, min(int(n_img), seq_len_now - sys_len_now))
            if n_img <= 0:
                return cur_hidden_states, cur_attn_mask, 0, None, None, None
            img_end = sys_len_now + n_img
            local_to_original = None
            if candidate_local_indices is not None:
                candidate_local_indices = candidate_local_indices.to(device=device, dtype=torch.long)
                if patch_original_ids is not None:
                    # Keep candidate positions paired with their original patch id
                    # before the in-function unique/sort reorders them.
                    patch_original_ids = patch_original_ids.to(device=device, dtype=torch.long)
                    valid = (candidate_local_indices >= 0) & (candidate_local_indices < n_img)
                    cand_v = candidate_local_indices[valid]
                    orig_v = patch_original_ids[valid] if patch_original_ids.numel() == valid.numel() else None
                    order = torch.argsort(cand_v)
                    candidate_local_indices = cand_v[order]
                    if orig_v is not None:
                        orig_sorted = orig_v[order]
                        # Dedup while preserving pairing (unique cand positions).
                        keep_mask = torch.ones_like(candidate_local_indices, dtype=torch.bool)
                        if candidate_local_indices.numel() > 1:
                            keep_mask[1:] = candidate_local_indices[1:] != candidate_local_indices[:-1]
                        candidate_local_indices = candidate_local_indices[keep_mask]
                        orig_sorted = orig_sorted[keep_mask]
                        local_to_original = {
                            int(loc): int(oid)
                            for loc, oid in zip(
                                candidate_local_indices.detach().cpu().tolist(),
                                orig_sorted.detach().cpu().tolist(),
                            )
                        }
                    else:
                        candidate_local_indices = candidate_local_indices.unique(sorted=True)
                else:
                    candidate_local_indices = candidate_local_indices[
                        (candidate_local_indices >= 0) & (candidate_local_indices < n_img)
                    ].unique(sorted=True)
                n_prunable = int(candidate_local_indices.numel())
                if n_prunable <= 0:
                    return cur_hidden_states, cur_attn_mask, 0, None, None, None
                target_keep = max(1, min(int(target_keep), n_prunable))
                self._fastv_last_prunable_visual_tokens = int(n_prunable)
            else:
                target_keep = max(1, min(int(target_keep), n_img))
                self._fastv_last_prunable_visual_tokens = int(n_img)
            image_hidden = cur_hidden_states[0, sys_len_now:img_end, :]
            top_attention_rank_index = fastv_image_topk_indices_diverse(
                last_layer_attention_avg,
                image_hidden,
                sys_len_now,
                n_img,
                target_keep,
                use_diff=bool(getattr(self, "use_fastv_diff", True)),
                lambda_tt=float(getattr(self, "fastv_diff_lambda_tt", 1.0)),
                question_row_index=-1,
                gamma=float(getattr(self, "fastv_diff_stage2_diversity_gamma", 0.20)),
                candidate_local_indices=candidate_local_indices,
            )
            next_patch_original_ids = None
            if candidate_local_indices is not None:
                keep_patch_locals = top_attention_rank_index - sys_len_now
                non_prunable_locals = torch.tensor(
                    sorted(set(range(n_img)) - set(candidate_local_indices.detach().cpu().tolist())),
                    device=device,
                    dtype=torch.long,
                )
                keep_visual_locals = torch.cat((keep_patch_locals, non_prunable_locals)).unique(sorted=True)
                keep_visual_globals = keep_visual_locals + sys_len_now
                self._fastv_last_kept_patch_tokens = int(keep_patch_locals.numel())
                self._fastv_last_kept_aux_visual_tokens = int(non_prunable_locals.numel())
                # Candidate positions for the next pruning stage in the compacted visual block.
                keep_lookup = {int(local): pos for pos, local in enumerate(keep_visual_locals.detach().cpu().tolist())}
                kept_patch_local_list = keep_patch_locals.detach().cpu().tolist()
                next_candidate_local_indices = torch.tensor(
                    [keep_lookup[int(local)] for local in kept_patch_local_list],
                    device=device,
                    dtype=torch.long,
                )
                if local_to_original is not None:
                    # Surviving patches' original ids, aligned with next_candidate_local_indices.
                    next_patch_original_ids = torch.tensor(
                        [local_to_original[int(local)] for local in kept_patch_local_list],
                        device=device,
                        dtype=torch.long,
                    )
            else:
                keep_visual_globals = top_attention_rank_index
                next_candidate_local_indices = None
                self._fastv_last_kept_patch_tokens = int(keep_visual_globals.numel())
                self._fastv_last_kept_aux_visual_tokens = 0

            keep_indexs = torch.cat(
                (
                    torch.arange(sys_len_now, device=device),
                    keep_visual_globals,
                    torch.arange(img_end, cur_hidden_states.shape[1], device=device),
                )
            )
            keep_indexs = keep_indexs.sort().values
            keep_indexs = keep_indexs[(keep_indexs >= 0) & (keep_indexs < seq_len_now)]
            cur_hidden_states, new_attention_mask = _apply_token_keeps(cur_hidden_states, keep_indexs)
            return (
                cur_hidden_states,
                new_attention_mask,
                int(keep_visual_globals.numel()),
                keep_indexs,
                next_candidate_local_indices,
                next_patch_original_ids,
            )

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            past_key_value = past_key_values[idx] if past_key_values is not None else None

            if self.gradient_checkpointing and self.training:

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs, output_attentions, None)

                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(decoder_layer),
                    hidden_states,
                    attention_mask,
                    position_ids,
                    None,
                )
            elif prune_map is not None:
                layer_out_att = output_attentions or (idx in prune_map)
                layer_outputs = _call_decoder_layer(
                    decoder_layer,
                    hidden_states,
                    cur_attn_mask,
                    layer_out_att,
                    past_key_value,
                )
            else:
                # 两阶段剪枝：
                # 1) AGG_LAYER：先粗筛到一个中间规模
                # 2) STAGE2_LAYER：再精筛到最终 token 数
                # 两个阶段都使用同一套“相关性 + 去重”贪心选择。
                need_attn_for_prune = idx == AGG_LAYER - 1 or (use_two_stage and stage2_enabled and idx == STAGE2_LAYER - 1)
                layer_out_att = True if need_attn_for_prune else output_attentions

                if idx < AGG_LAYER:
                    new_attention_mask = attention_mask
                elif idx == AGG_LAYER:
                    if layer_outputs is None:
                        raise RuntimeError("FastV: expected previous layer outputs before agg layer")
                    n_img = int(IMAGE_TOKEN_LENGTH)
                    max_img_span = max(0, hidden_states.shape[1] - int(SYS_LENGTH))
                    n_img = max(1, min(n_img, max_img_span))
                    gravity_kernel = (
                        _fastv_rope_gravity_kernel(_compute_position_embeddings(hidden_states), self)
                        if _FASTV_GRAVITY_CORRECTION
                        else None
                    )
                    last_layer_attention_avg = _fastv_scoring_head_mean(
                        layer_outputs[1], SYS_LENGTH, n_img, gravity_kernel=gravity_kernel
                    )

                    if use_two_stage:
                        target_keep = max(FINAL_ATTENTION_RANK, int(round((n_img * FINAL_ATTENTION_RANK) ** 0.5)))
                        target_keep = min(target_keep, n_img)
                    else:
                        target_keep = FINAL_ATTENTION_RANK

                    if target_keep < n_img:
                        (
                            hidden_states,
                            new_attention_mask,
                            current_n_img,
                            _,
                            cambrian_patch_candidate_locals,
                            cambrian_patch_original_ids,
                        ) = _prune_image_tokens(
                            last_layer_attention_avg,
                            hidden_states,
                            n_img,
                            target_keep,
                            candidate_local_indices=cambrian_patch_candidate_locals,
                            patch_original_ids=cambrian_patch_original_ids,
                        )
                        if cambrian_sva_ok and cambrian_patch_original_ids is not None:
                            cambrian_pruned = True
                            cambrian_kept_patch_ids = cambrian_patch_original_ids
                    else:
                        current_n_img = n_img
                        new_attention_mask = attention_mask

                    stage2_enabled = use_two_stage and current_n_img > FINAL_ATTENTION_RANK and STAGE2_LAYER > AGG_LAYER
                elif use_two_stage and stage2_enabled and idx == STAGE2_LAYER:
                    if layer_outputs is None:
                        raise RuntimeError("FastV: expected previous layer outputs before second prune layer")
                    stage2_n_img = current_n_img if current_n_img is not None else IMAGE_TOKEN_LENGTH
                    gravity_kernel = (
                        _fastv_rope_gravity_kernel(_compute_position_embeddings(hidden_states), self)
                        if _FASTV_GRAVITY_CORRECTION
                        else None
                    )
                    last_layer_attention_avg = _fastv_scoring_head_mean(
                        layer_outputs[1],
                        SYS_LENGTH,
                        current_n_img if current_n_img is not None else IMAGE_TOKEN_LENGTH,
                        gravity_kernel=gravity_kernel,
                    )
                    (
                        hidden_states,
                        new_attention_mask,
                        current_n_img,
                        _,
                        cambrian_patch_candidate_locals,
                        cambrian_patch_original_ids,
                    ) = _prune_image_tokens(
                        last_layer_attention_avg,
                        hidden_states,
                        current_n_img,
                        FINAL_ATTENTION_RANK,
                        candidate_local_indices=cambrian_patch_candidate_locals,
                        patch_original_ids=cambrian_patch_original_ids,
                    )
                    if cambrian_sva_ok and cambrian_patch_original_ids is not None:
                        cambrian_pruned = True
                        cambrian_kept_patch_ids = cambrian_patch_original_ids
                    stage2_enabled = False
                else:
                    new_attention_mask = _prepare_fastv_decoder_attention_mask(
                        None, batch_size, hidden_states.shape[1], hidden_states
                    )

                layer_outputs = _call_decoder_layer(
                    decoder_layer,
                    hidden_states,
                    new_attention_mask,
                    layer_out_att,
                    past_key_value,
                )

            hidden_states = layer_outputs[0]

            if cambrian_sva_ok:
                if not cambrian_pruned:
                    hidden_states = _apply_cambrian_sva_after_layer(
                        self,
                        idx,
                        hidden_states,
                        vision_tower_aux_feature_list,
                        vision_tower_aux_attention_masks_list,
                        final_vision_feature_size,
                        global_context_feature,
                    )
                else:
                    hidden_states, cambrian_sva_ok = _apply_cambrian_subset_sva_after_layer(
                        self,
                        idx,
                        hidden_states,
                        vision_tower_aux_feature_list,
                        vision_tower_aux_attention_masks_list,
                        final_vision_feature_size,
                        global_context_feature,
                        int(SYS_LENGTH),
                        cambrian_kept_patch_ids,
                        cambrian_patch_candidate_locals,
                    )

            if prune_map is not None and idx in prune_map:
                seq_before = int(hidden_states.shape[1])
                layer_keeps = getattr(self, "_fastv_layer_keeps", None)
                len_before_map = getattr(self, "_fastv_len_before_prune", None)
                use_frozen = (
                    bool(getattr(self, "_fastv_cambrian_frozen_pruning", False))
                    and bool(getattr(self, "_fastv_prefill_done", False))
                    and isinstance(layer_keeps, dict)
                    and idx in layer_keeps
                    and isinstance(len_before_map, dict)
                    and idx in len_before_map
                )
                if use_frozen:
                    base_len = int(len_before_map[idx])
                    keep_indexs = layer_keeps[idx].to(device=device)
                    if seq_before > base_len:
                        keep_indexs = torch.cat(
                            (
                                keep_indexs,
                                torch.arange(base_len, seq_before, device=device, dtype=keep_indexs.dtype),
                            )
                        )
                    hidden_states, cur_attn_mask = _apply_token_keeps(hidden_states, keep_indexs)
                    current_n_img = max(1, int(hidden_states.shape[1]) - int(SYS_LENGTH))
                    # Restore frozen subset-SVA state for this decode step.
                    patch_id_map = getattr(self, "_fastv_cambrian_kept_patch_ids", None)
                    patch_loc_map = getattr(self, "_fastv_cambrian_kept_patch_locals", None)
                    if isinstance(patch_id_map, dict) and idx in patch_id_map:
                        cambrian_kept_patch_ids = patch_id_map[idx].to(device=device)
                        cambrian_pruned = True
                        if isinstance(patch_loc_map, dict) and idx in patch_loc_map:
                            cambrian_patch_candidate_locals = patch_loc_map[idx].to(device=device)
                else:
                    n_img = current_n_img if current_n_img is not None else IMAGE_TOKEN_LENGTH
                    max_img_span = max(0, hidden_states.shape[1] - SYS_LENGTH)
                    n_img = max(1, min(int(n_img), max_img_span))
                    gravity_kernel = (
                        _fastv_rope_gravity_kernel(_compute_position_embeddings(hidden_states), self)
                        if _FASTV_GRAVITY_CORRECTION
                        else None
                    )
                    last_layer_attention_avg = _fastv_scoring_head_mean(
                        layer_outputs[1], SYS_LENGTH, n_img, gravity_kernel=gravity_kernel
                    )
                    target_keep = int(prune_map[idx])
                    # OneVision AnyRes: schedule targets are absolute counts for a
                    # fixed reference length (usually 729). Scale to the original
                    # runtime image token count so retain ratios stay stable.
                    ref_image_len = getattr(self, "fastv_prune_schedule_ref_image_len", None)
                    if ref_image_len is not None and int(ref_image_len) > 0:
                        target_keep = max(
                            1,
                            int(round(target_keep * float(IMAGE_TOKEN_LENGTH) / float(ref_image_len))),
                        )
                    if target_keep < n_img:
                        (
                            hidden_states,
                            cur_attn_mask,
                            current_n_img,
                            keep_indexs,
                            cambrian_patch_candidate_locals,
                            cambrian_patch_original_ids,
                        ) = _prune_image_tokens(
                            last_layer_attention_avg,
                            hidden_states,
                            n_img,
                            target_keep,
                            candidate_local_indices=cambrian_patch_candidate_locals,
                            patch_original_ids=cambrian_patch_original_ids,
                        )
                        if cambrian_sva_ok and cambrian_patch_original_ids is not None:
                            cambrian_pruned = True
                            cambrian_kept_patch_ids = cambrian_patch_original_ids
                        if (
                            getattr(self, "_fastv_cambrian_frozen_pruning", False)
                            and keep_indexs is not None
                            and not getattr(self, "_fastv_prefill_done", False)
                        ):
                            if not isinstance(getattr(self, "_fastv_layer_keeps", None), dict):
                                self._fastv_layer_keeps = {}
                            if not isinstance(getattr(self, "_fastv_len_before_prune", None), dict):
                                self._fastv_len_before_prune = {}
                            # Freeze prompt-only keeps (exclude any decode tokens beyond prefill).
                            self._fastv_len_before_prune[idx] = seq_before
                            self._fastv_layer_keeps[idx] = keep_indexs.detach().clone()
                            if cambrian_patch_original_ids is not None:
                                if not isinstance(getattr(self, "_fastv_cambrian_kept_patch_ids", None), dict):
                                    self._fastv_cambrian_kept_patch_ids = {}
                                self._fastv_cambrian_kept_patch_ids[idx] = cambrian_patch_original_ids.detach().clone()
                                if not isinstance(getattr(self, "_fastv_cambrian_kept_patch_locals", None), dict):
                                    self._fastv_cambrian_kept_patch_locals = {}
                                if cambrian_patch_candidate_locals is not None:
                                    self._fastv_cambrian_kept_patch_locals[idx] = (
                                        cambrian_patch_candidate_locals.detach().clone()
                                    )
                    else:
                        current_n_img = n_img

            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)

            if layer_out_att and all_self_attns is not None:
                # Only retained when the caller asked for attentions. The prune
                # layers compute attention for scoring (via layer_outputs[1]) and
                # discard it in-place; accumulating those fp32 [B, H, L, L]
                # tensors across all layers is what caused the OOM.
                all_self_attns += (layer_outputs[1],)

        # Only the Cambrian generate wrapper reuses a frozen layout. Other
        # backbones must score each forward independently, including new samples.
        if getattr(self, "_fastv_cambrian_frozen_pruning", False):
            self._fastv_prefill_done = True

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not user_output_attentions:
            all_self_attns = None

        next_cache = next_decoder_cache if use_cache else None
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


def configure_llama_fastv_diff(
    llama_inner,
    *,
    fastv_k: int = 2,
    fastv_r: float = 0.5,
    sys_len: int = 35,
    image_len: int = 576,
    inplace: bool = True,
    rope_table_len: int = 1000,
    rope_positions_after_prune: str = "relative",
    use_fastv_diff: bool = True,
    fastv_diff_lambda_tt: float = 1.0,
    fastv_diff_stage2_layer_offset: int = 2,
    fastv_diff_stage2_diversity_gamma: float = 0.20,
    fastv_prune_schedule=None,
    fastv_prune_schedule_ref_image_len=None,
) -> None:
    """Attach FastV + diff hyper-parameters to the inner LLaMA (``LlamaModelFastVDiff`` instance)."""
    if fastv_k <= 0:
        raise ValueError("fastv_k (agg layer) must be > 0")
    if rope_positions_after_prune not in ("relative", "absolute"):
        raise ValueError("rope_positions_after_prune must be 'relative' or 'absolute'")
    llama_inner.use_fast_v = True
    llama_inner.fast_v_inplace = inplace
    if inplace and hasattr(llama_inner, "config") and llama_inner.config is not None:
        # DynamicCache + inplace prune is unsafe; keep generate on full recomputes.
        llama_inner.config.use_cache = False
    llama_inner.fast_v_agg_layer = fastv_k
    llama_inner.fast_v_sys_length = sys_len
    llama_inner.fast_v_image_token_length = image_len
    keep_tokens = max(1, int(round(image_len * (1.0 - fastv_r))))
    schedule = fastv_prune_schedule if fastv_prune_schedule is not None else resolve_fastv_prune_schedule(keep_tokens)
    if schedule is not None:
        llama_inner.fastv_prune_schedule = schedule
        llama_inner.fast_v_attention_rank = int(schedule[-1][1])
    else:
        llama_inner.fastv_prune_schedule = None
        llama_inner.fast_v_attention_rank = keep_tokens
    llama_inner.fast_v_rope_positions_after_prune = rope_positions_after_prune
    llama_inner.use_fastv_diff = bool(use_fastv_diff)
    llama_inner.fastv_diff_lambda_tt = float(fastv_diff_lambda_tt)
    llama_inner.fastv_diff_stage2_layer_offset = int(fastv_diff_stage2_layer_offset)
    llama_inner.fastv_diff_stage2_diversity_gamma = float(fastv_diff_stage2_diversity_gamma)
    if fastv_prune_schedule_ref_image_len is None:
        llama_inner.fastv_prune_schedule_ref_image_len = None
    else:
        ref_len = int(fastv_prune_schedule_ref_image_len)
        if ref_len <= 0:
            raise ValueError("fastv_prune_schedule_ref_image_len must be positive when set")
        llama_inner.fastv_prune_schedule_ref_image_len = ref_len
    patch_llama_rotary_emb_for_fastv(llama_inner, rope_table_len=rope_table_len)


def patch_llama_like_model_fastv_diff(llama_inner, **configure_kwargs) -> None:
    """Patch an already-created Llama-compatible decoder instance.

    This is used by external backbones whose official loader builds the model
    class for us.  The instance must expose the Hugging Face LlamaModel surface
    used by ``LlamaModelFastVDiff.forward``.
    """
    required = ("layers", "embed_tokens", "norm")
    missing = [name for name in required if not hasattr(llama_inner, name)]
    if missing:
        raise TypeError(
            "FastV+diff can only patch Llama-like decoder modules; "
            f"missing attributes: {', '.join(missing)}"
        )
    # Save the class's original forward before rebinding.  LlamaModelFastVDiff.forward
    # uses this via _call_base_llama_forward because super() cannot work on a foreign instance.
    if not hasattr(llama_inner, "_fastv_base_forward"):
        original_forward = llama_inner.__class__.forward
        # Cambrian (and similar) custom Llama forwards omit position_embeddings required by
        # transformers>=4.44 LlamaAttention; wrap so the base path stays usable.
        llama_inner._fastv_base_forward = _wrap_base_forward_with_position_embeddings(original_forward)
    llama_inner.forward = types.MethodType(LlamaModelFastVDiff.forward, llama_inner)
    # Tolerate partially synced trees where configure_llama_fastv_diff is older
    # than builder_diff (e.g. missing fastv_prune_schedule_ref_image_len).
    import inspect

    sig = inspect.signature(configure_llama_fastv_diff)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        filtered_kwargs = configure_kwargs
    else:
        filtered_kwargs = {k: v for k, v in configure_kwargs.items() if k in sig.parameters}
        dropped = sorted(set(configure_kwargs) - set(filtered_kwargs))
        if dropped:
            print(
                "[FastV+diff][WARN] configure_llama_fastv_diff ignored unsupported kwargs: "
                + ", ".join(dropped)
            )
    configure_llama_fastv_diff(llama_inner, **filtered_kwargs)


def patch_cambrian_generate_for_fastv(causal_lm) -> None:
    """Bypass Cambrian's ``inputs_embeds`` generate shortcut when FastV inplace is on.

    Official Cambrian generate + ``use_cache=False`` (required by FastV) breaks multimodal
    decode. We instead:
      1) prepare multimodal embeds once
      2) greedily decode while reusing frozen FastV prune indices across steps
    """
    if getattr(causal_lm, "_fastv_cambrian_generate_patched", False):
        return

    cambrian_generate = causal_lm.__class__.generate

    def _reset_fastv_session(decoder) -> None:
        decoder._fastv_cambrian_frozen_pruning = True
        decoder._fastv_prefill_done = False
        decoder._fastv_layer_keeps = {}
        decoder._fastv_len_before_prune = {}
        decoder._fastv_cambrian_kept_patch_ids = {}
        decoder._fastv_cambrian_kept_patch_locals = {}

    @torch.no_grad()
    def generate_wrapped(self, inputs=None, images=None, image_sizes=None, **kwargs):
        if images is None:
            return cambrian_generate(self, inputs, images=images, image_sizes=image_sizes, **kwargs)

        max_new_tokens = int(kwargs.get("max_new_tokens", 128) or 128)
        temperature = float(kwargs.get("temperature", 0.0) or 0.0)
        do_sample = bool(kwargs.get("do_sample", False)) and temperature > 0
        stopping_criteria = kwargs.get("stopping_criteria", None)

        decoder = self.get_model()
        _reset_fastv_session(decoder)
        if inputs is not None:
            image_positions = (inputs[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=False).flatten()
            if image_positions.numel() > 0:
                decoder._fastv_runtime_image_start = int(image_positions[0].item())

        (
            _input_ids,
            position_ids,
            attention_mask,
            _past,
            inputs_embeds,
            _labels,
            vision_tower_aux_feature_list,
            vision_tower_aux_attention_masks_list,
            final_vision_feature_size,
            global_context_feature,
        ) = self.prepare_inputs_labels_for_multimodal(
            inputs,
            None,
            None,
            None,
            None,
            images,
            image_sizes=image_sizes,
        )
        self.vision_tower_aux_feature_list = vision_tower_aux_feature_list
        self.vision_tower_aux_attention_masks_list = vision_tower_aux_attention_masks_list
        self.final_vision_feature_size = final_vision_feature_size
        self.global_context_feature = global_context_feature

        cur_embeds = inputs_embeds
        cur_attn = attention_mask
        cur_pos = position_ids
        if cur_pos is None:
            cur_pos = torch.arange(cur_embeds.shape[1], device=cur_embeds.device, dtype=torch.long).unsqueeze(0)
        if cur_attn is None:
            cur_attn = torch.ones(cur_embeds.shape[:2], device=cur_embeds.device, dtype=torch.long)

        generated = []
        eos_token_id = getattr(self.config, "eos_token_id", None)
        pad_token_id = getattr(self.config, "pad_token_id", None)

        for _ in range(max_new_tokens):
            outputs = self.model(
                inputs_embeds=cur_embeds,
                attention_mask=cur_attn,
                position_ids=cur_pos,
                use_cache=False,
                return_dict=True,
                vision_tower_aux_feature_list=vision_tower_aux_feature_list,
                vision_tower_aux_attention_masks_list=vision_tower_aux_attention_masks_list,
                final_vision_feature_size=final_vision_feature_size,
                global_context_feature=global_context_feature,
            )
            logits = self.lm_head(outputs.last_hidden_state[:, -1, :])
            vocab_size = int(getattr(self.config, "vocab_size", logits.shape[-1]))
            logits = logits[..., :vocab_size]
            # NaN/Inf logits → argmax can pick garbage / OOV ids.
            if not torch.isfinite(logits).all():
                logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)
            if do_sample:
                probs = torch.softmax(logits / max(temperature, 1e-5), dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            else:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)

            next_id = next_id.to(dtype=torch.long).clamp_(0, vocab_size - 1)
            generated.append(next_id)
            if eos_token_id is not None and int(next_id.item()) == int(eos_token_id):
                break
            if pad_token_id is not None and int(next_id.item()) == int(pad_token_id):
                break
            if stopping_criteria is not None:
                cur_output_ids = torch.cat([inputs, *generated], dim=1)
                if callable(stopping_criteria):
                    should_stop = stopping_criteria(cur_output_ids, None)
                else:
                    should_stop = all(criteria(cur_output_ids, None) for criteria in stopping_criteria)
                if should_stop:
                    break

            next_embed = decoder.embed_tokens(next_id).to(dtype=cur_embeds.dtype)
            cur_embeds = torch.cat([cur_embeds, next_embed], dim=1)
            ones = torch.ones((cur_attn.shape[0], 1), device=cur_attn.device, dtype=cur_attn.dtype)
            cur_attn = torch.cat([cur_attn, ones], dim=1)
            next_pos = cur_pos[:, -1:] + 1
            cur_pos = torch.cat([cur_pos, next_pos], dim=1)

        if not generated:
            return inputs
        gen_ids = torch.cat(generated, dim=1)
        return torch.cat([inputs, gen_ids], dim=1)

    causal_lm.generate = types.MethodType(generate_wrapped, causal_lm)
    causal_lm._fastv_cambrian_generate_patched = True
    print("[FastV+diff] Cambrian generate patched for FastV (frozen-prune greedy decode)")
