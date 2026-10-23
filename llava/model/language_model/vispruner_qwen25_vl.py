# VisPruner (CVPR 2025) vision hook for Qwen2.5-VL-7B (HF).
#
# HIGHEST-RISK backbone. The Qwen2.5-VL vision transformer:
#   * reorders patches into windows (get_window_index) before the blocks,
#   * runs windowed attention on most blocks and FULL attention only on
#     ``fullatt_block_indexes`` (e.g. [7,15,23,31] for the 32-deep ViT),
#   * merges every ``spatial_merge_unit`` (=4) patches into one token via the
#     PatchMerger (which is also the projector), then
#   * restores original token order via ``reverse_indices``.
# The blocks do NOT expose attention weights (SDPA / flash), so we cannot read
# them by a hook. We therefore REIMPLEMENT visual.forward faithfully -- calling
# the module's own patch_embed / rot_pos_emb / get_window_index / blocks /
# merger verbatim -- and add ONE extra eager-attention recompute at the deepest
# full-attention block to extract per-patch *received* attention (mean over
# heads & query rows). That importance is aggregated to merged-token
# granularity (mean over the 4 patches per merged unit) and un-permuted with
# ``reverse_indices`` so it lines up row-for-row with the merged embeds the LLM
# consumes.
#
# The keep-mask is built at the END of the patched visual.forward -- this runs
# inside the model's top-level forward BEFORE masked_scatter and BEFORE the
# decoder, so llama_model_vispruner sees a fresh, correctly-ordered mask on
# every prefill and falls back to full attention on text-only decode steps
# (no pixel_values -> visual.forward not called -> mask stays as last set; we
# clear it defensively at the top of visual.forward each call).
#
# Faithful to the official VisPruner two-stage selection:
#   * importance : received attention of the deepest full-attention vision block
#                  (no-CLS adaptation, since Qwen vision has no CLS token).
#   * diversity  : iterative even/odd cosine dedup on the merged token embeds
#                  (Qwen has no separate pre-projector space; the merger IS the
#                  projector, so the merged embed is the natural diversity space
#                  and is what the LLM sees).
#
# Deviations (documented for the comparison):
#   * GLOBAL selection to a fixed TOTAL budget per image (Equal Tokens
#     convention) instead of a fixed per-crop count.
#   * Budget is a fixed token count (no AnyRes ratio scaling) to match the
#     FastV-baseline Qwen convention; images below the budget keep all tokens.

from __future__ import annotations

import math
import types

import torch
import torch.nn.functional as F

from .vispruner_select import vispruner_select_keep_mask


def _find_vispruner_decoder(model):
    candidates = (
        "model.language_model",
        "model.language_model.model",
        "language_model.model",
        "language_model",
        "model",
    )
    for path in candidates:
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "layers") and hasattr(obj, "embed_tokens"):
            return obj
    return None


def _received_attention_full_block(blk, hidden_states, cu_seqlens, cos, sin):
    """Recompute a full-attention block's received attention (per patch).

    Uses the block's OWN weights: norm1 -> qkv -> vision rotary -> full per-image
    attention. Returns (seq_len,) received attention (mean over heads & queries),
    in the current (window-permuted) token order.
    """
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

    attn = blk.attn
    num_heads = attn.num_heads
    normed = blk.norm1(hidden_states)
    seq_length = normed.shape[0]
    q, k, _v = attn.qkv(normed).reshape(seq_length, 3, num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    head_dim = q.shape[-1]
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)  # (seq, heads, hd)

    # Block-diagonal full-attention mask over each image span (cu_seqlens).
    neg = torch.finfo(torch.float32).min
    mask = torch.full((1, seq_length, seq_length), neg, dtype=torch.float32, device=q.device)
    for i in range(1, len(cu_seqlens)):
        a = int(cu_seqlens[i - 1])
        b = int(cu_seqlens[i])
        mask[..., a:b, a:b] = 0.0

    q = q.transpose(0, 1).float()  # (heads, seq, hd)
    k = k.transpose(0, 1).float()
    attn_weights = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(head_dim)  # (heads, seq, seq)
    attn_weights = attn_weights + mask
    attn_weights = F.softmax(attn_weights, dim=-1)
    # received attention: mean over query rows (dim=1) then heads (dim=0).
    received = attn_weights.mean(dim=1).mean(dim=0)  # (seq,)
    return received


def _build_qwen_keep_mask(model, feats, importance, grid_thw):
    """Build and stash the decoder keep-mask from merged feats + importance."""
    decoder = model._vispruner_decoder_ref
    if feats is None or importance is None or grid_thw is None:
        decoder._vispruner_keep_visual_mask = None
        return
    smu = int(model.visual.spatial_merge_unit)
    per_image = [int(t * h * w) // smu for (t, h, w) in grid_thw.tolist()]
    if sum(per_image) != int(feats.shape[0]):
        raise ValueError(
            f"VisPruner Qwen: merged feats {int(feats.shape[0])} != sum per-image {sum(per_image)} "
            f"(grid_thw={grid_thw.tolist()}, smu={smu})."
        )
    feats_split = torch.split(feats, per_image, dim=0)
    imp_split = torch.split(importance, per_image, dim=0)

    masks = []
    for f_i, imp_i in zip(feats_split, imp_split):
        L = int(f_i.shape[0])
        budget = model._vispruner_visual_token_num
        if budget is None:
            masks.append(torch.ones(L, dtype=torch.bool, device=f_i.device))
            continue
        ref = model._vispruner_ref_image_len
        if ref is not None and ref > 0:
            budget = int(round(budget * float(L) / float(ref)))
        budget = max(1, min(int(budget), L))
        m = vispruner_select_keep_mask(
            f_i.float().unsqueeze(0), imp_i.unsqueeze(0), budget, model._vispruner_important_ratio
        )[0]
        masks.append(m)
    decoder._vispruner_keep_visual_mask = torch.cat(masks, dim=0) if masks else None


def _patched_visual_forward_factory(model):
    def patched_visual_forward(self, hidden_states, grid_thw):
        # Defensive: clear stale mask so a failed/short path can't reuse it.
        model._vispruner_decoder_ref._vispruner_keep_visual_mask = None

        # ---- verbatim copy of Qwen2_5_VisionTransformer.forward, with an added
        #      received-attention capture at the deepest full-attention block ----
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        window_index, cu_window_seqlens = self.get_window_index(grid_thw)
        cu_window_seqlens = torch.tensor(
            cu_window_seqlens,
            device=hidden_states.device,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)

        seq_len, _ = hidden_states.size()
        smu = self.spatial_merge_unit
        hidden_states = hidden_states.reshape(seq_len // smu, smu, -1)
        hidden_states = hidden_states[window_index, :, :]
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len // smu, smu, -1)
        rotary_pos_emb = rotary_pos_emb[window_index, :, :]
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        target_block = max(self.fullatt_block_indexes) if len(self.fullatt_block_indexes) else (len(self.blocks) - 1)
        received_patch = None

        for layer_num, blk in enumerate(self.blocks):
            if layer_num in self.fullatt_block_indexes:
                cu_seqlens_now = cu_seqlens
            else:
                cu_seqlens_now = cu_window_seqlens
            if layer_num == target_block:
                cos, sin = position_embeddings
                received_patch = _received_attention_full_block(blk, hidden_states, cu_seqlens, cos, sin)
            hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens_now, position_embeddings=position_embeddings)

        hidden_states = self.merger(hidden_states)
        reverse_indices = torch.argsort(window_index)
        hidden_states = hidden_states[reverse_indices, :]  # (n_merged, out_hidden), original order

        # Aggregate received patch attention -> merged-token importance.
        if received_patch is not None:
            recv_merged = received_patch.reshape(seq_len // smu, smu).mean(dim=-1)  # (n_merged,), window order
            recv_merged = recv_merged[reverse_indices]  # original order, aligns with hidden_states
        else:
            recv_merged = torch.ones(hidden_states.shape[0], device=hidden_states.device, dtype=torch.float32)

        # Build the keep-mask now (before masked_scatter / decoder).
        _build_qwen_keep_mask(model, hidden_states, recv_merged, grid_thw)
        return hidden_states

    return patched_visual_forward


def install_vispruner_qwen25_vl(model, *, visual_token_num, important_ratio=0.5, ref_image_len=None):
    """Monkey-patch a HF Qwen2.5-VL model so it stashes a VisPruner keep-mask.

    ``visual_token_num`` : per-image retained-token budget (fixed count; clamped
                           to the runtime token count). ``ref_image_len``: if
                           set, ratio-scale the budget by n_tokens/ref (default
                           None = fixed budget, matching FastV-baseline Qwen).
    """
    decoder = _find_vispruner_decoder(model)
    if decoder is None:
        raise TypeError("Could not locate the VisPruner-patched Llama-like decoder inside the Qwen2.5-VL model.")
    visual = getattr(model, "visual", None)
    if visual is None:
        raise TypeError("Qwen2.5-VL model has no `visual` tower to patch for VisPruner.")

    model._vispruner_visual_token_num = None if visual_token_num is None else int(visual_token_num)
    model._vispruner_important_ratio = float(important_ratio)
    model._vispruner_ref_image_len = None if ref_image_len is None else int(ref_image_len)
    model._vispruner_decoder_ref = decoder

    visual.forward = types.MethodType(_patched_visual_forward_factory(model), visual)
    print(
        f"[VisPruner][Qwen2.5-VL] installed vision hook: budget={visual_token_num} "
        f"important_ratio={important_ratio} ref_image_len={ref_image_len}"
    )
