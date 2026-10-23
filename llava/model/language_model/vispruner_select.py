# VisPruner (CVPR 2025) core token-selection algorithm for the SparseVLM+
# backbone comparison. Ported VERBATIM from the official implementation
#   https://github.com/Theia-4869/VisPruner  (llava/model/llava_arch.py,
#   method [VisPruner] encode_images)
# so the two-stage selection is bit-for-bit faithful:
#   1) Important tokens  : top-(T*r) by visual received-attention.
#   2) Diverse tokens    : the remaining budget filled by iterative even/odd
#      cosine-similarity dedup over the residual (non-important) tokens.
#
# This module is PURE (no model / no CUDA / no transformers import) so it is
# unit-testable on a CPU-only box. The backbone-specific files
# (vispruner_llava_onevision.py, vispruner_qwen25_vl.py) are responsible for
# producing the two inputs faithfully:
#   * image_features   : (B, N, C) post-vision-tower per-patch features
#                        (used ONLY for the cosine-diversity stage; the value
#                        space must match the official code, i.e. the features
#                        that are fed to the mm projector).
#   * image_attentions : (B, N) per-patch *received* attention (already reduced
#                        over heads and query positions). For CLS-free towers
#                        (SigLIP) this is the mean over all query rows of the
#                        last attention layer -- the agreed no-CLS adaptation.
#
# Budget convention (SparseVLM+): because VisPruner prunes BEFORE the LLM, every
# decoder layer sees the retained set, so the layer-AVERAGED retained token
# count equals ``visual_token_num``. The caller passes the already-resolved
# per-image token budget (optionally AnyRes ratio-scaled).

from __future__ import annotations

import torch


def _iterative_diverse_indices(residual_indices, image_normalized, diverse_token_num):
    """Official VisPruner diversity dedup (verbatim), returns kept residual idx.

    ``residual_indices`` : (B, R) long, the non-important token indices.
    ``image_normalized`` : (B, N, C) L2-normalized features.
    Removes near-duplicate residual tokens 8-at-a-time (even/odd bipartite
    max-cosine matching) until only ``diverse_token_num`` remain.
    """
    B = image_normalized.shape[0]
    device = image_normalized.device
    while diverse_token_num > 0:
        R = residual_indices.shape[1]
        # ``r`` tokens are removed per iteration by discarding the ``r`` least
        # distinct even-slot tokens. The official code uses ``min(8, R - div)``,
        # which is only valid while R stays even and large (its tested regime):
        # for odd or small R, ``R // 2 - r`` (== ``half - r`` here) can go
        # negative and the official indexing crashes. We additionally cap ``r``
        # at the number of removable even-slot tokens ``ceil(R / 2)`` so the
        # dedup is robust for arbitrary backbones/budgets. This is a no-op in the
        # official regime (ceil(R/2) >= 8 for R >= 15) and only changes configs
        # the official implementation could not run at all.
        even_count = (R + 1) // 2  # == ceil(R / 2), the removable even-slot count
        r = min(8, R - diverse_token_num, even_count)
        if r <= 0:
            break

        residual_tokens = image_normalized[
            torch.arange(B, device=device).unsqueeze(-1).expand(-1, R), residual_indices
        ]  # (B, R, C)
        a, b = residual_tokens[..., ::2, :], residual_tokens[..., 1::2, :]  # (B, R//2, C)
        scores = a @ b.transpose(-1, -2)  # (B, R//2, R//2)
        scores = scores.max(dim=-1).values  # (B, R//2)

        distinct_indices = scores.argsort(dim=-1, descending=True)[:, r:]  # (B, R//2 - r)
        even = residual_indices[..., ::2]
        odd = residual_indices[..., 1::2]
        half = even.shape[1]
        residual_indices = torch.cat(
            [
                even[torch.arange(B, device=device).unsqueeze(-1).expand(-1, half - r), distinct_indices],
                odd,
            ],
            dim=-1,
        )  # (B, R - r)
    return residual_indices


def vispruner_select_keep_mask(image_features, image_attentions, visual_token_num, important_ratio):
    """Return a (B, N) boolean keep-mask selecting ``visual_token_num`` tokens.

    Faithful port of the official ``[VisPruner] encode_images`` selection.
    ``image_features``   : (B, N, C) per-patch features (diversity space).
    ``image_attentions`` : (B, N) per-patch received attention (importance).
    ``visual_token_num`` : int T, tokens to keep per row (clamped to [0, N]).
    ``important_ratio``  : float r in [0, 1]; T_imp = int(T*r), T_div = T - T_imp.
    """
    if image_features.dim() != 3:
        raise ValueError(f"image_features must be (B, N, C); got {tuple(image_features.shape)}")
    B, N, C = image_features.shape
    if image_attentions.shape != (B, N):
        raise ValueError(
            f"image_attentions must be (B, N)={(B, N)}; got {tuple(image_attentions.shape)}"
        )
    device = image_features.device

    T = int(max(0, min(int(visual_token_num), N)))
    if T >= N:
        return torch.ones(B, N, dtype=torch.bool, device=device)
    if T <= 0:
        return torch.zeros(B, N, dtype=torch.bool, device=device)

    important_token_num = int(T * float(important_ratio))  # T_imp = T * r
    important_token_num = max(0, min(important_token_num, T))
    diverse_token_num = T - important_token_num  # T_div = T * (1 - r)

    # Stage 1: important tokens by received-attention (official: mean over heads
    # already folded into image_attentions; here we argsort descending).
    token_indices = image_attentions.argsort(dim=-1, descending=True)  # (B, N)
    important_indices = token_indices[:, :important_token_num]  # (B, T_imp)
    residual_indices = token_indices[:, important_token_num:]  # (B, N - T_imp)

    # Stage 2: diverse tokens by iterative even/odd cosine dedup.
    image_normalized = image_features / image_features.norm(dim=-1, keepdim=True)
    residual_indices = _iterative_diverse_indices(residual_indices, image_normalized, diverse_token_num)

    if diverse_token_num > 0:
        selected_indices = torch.cat([important_indices, residual_indices], dim=-1)  # (B, ~T)
    else:
        selected_indices = important_indices  # (B, T)

    index_masks = torch.zeros(B, N, dtype=torch.bool, device=device)
    index_masks.scatter_(1, selected_indices, True)
    return index_masks


def received_attention_from_last_layer(attentions_last_layer):
    """Reduce a CLS-free tower's last attention layer to per-token received attn.

    ``attentions_last_layer`` : (B, H, N, N) softmax attention of the FINAL
    vision layer. Returns (B, N): mean over heads (dim=1) and over query rows
    (dim=-2) -- i.e. how much each key token is attended TO on average. This is
    the agreed SigLIP / no-CLS adaptation (there is no CLS row to read).
    """
    if attentions_last_layer.dim() != 4:
        raise ValueError(
            f"expected (B, H, N, N) attention; got {tuple(attentions_last_layer.shape)}"
        )
    # received attention: average over the query axis first (dim=-2), then heads.
    received = attentions_last_layer.mean(dim=-2)  # (B, H, N)
    received = received.mean(dim=1)  # (B, N)
    return received
