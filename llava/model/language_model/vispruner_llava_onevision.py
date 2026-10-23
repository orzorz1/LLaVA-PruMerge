# VisPruner (CVPR 2025) vision hook for LLaVA-OneVision-7B (HF).
#
# VisPruner selects retained visual tokens from visual cues at the vision stage.
# On the HF LlavaOnevisionForConditionalGeneration the visual tokens are packed
# (base image + AnyRes crops + newline separators) and injected via
# ``masked_scatter``, which REQUIRES feature_count == #<image> placeholders. So
# we keep the full packed visual sequence, compute a boolean keep-mask over it,
# stash the mask on the decoder, and let llama_model_vispruner prune it once
# before decoder layer 0.
#
# Faithful to the official VisPruner two-stage selection
# (github.com/Theia-4869/VisPruner):
#   * importance : SigLIP last-layer *received* attention per patch
#                  (mean over heads & query rows -- the agreed no-CLS
#                  adaptation, since SigLIP has no CLS token to read).
#   * diversity  : iterative even/odd cosine dedup on the pre-projection
#                  SigLIP features (the same value space the official code
#                  feeds to the projector).
#
# Deviation from the official code, REQUIRED for the SparseVLM+ comparison and
# documented here:
#   * Selection is GLOBAL over the whole packed visual span (all crops + base)
#     to hit a fixed TOTAL token budget ``visual_token_num`` (== the layer-
#     averaged budget, since we prune before the LLM), instead of a fixed
#     per-crop T. This is the "Equal Tokens" convention shared by every method
#     in this comparison. Newline separators are structural: always kept and
#     counted toward the budget (they occupy image-token positions in the LLM).
#
# We thread a combined tensor  [preproj_features (Cv) | importance (1) |
# structural (1)]  through a line-for-line copy of HF pack_image_features so the
# per-token importance/structural flags land in EXACT packed order; the keep-
# mask is then computed in that order and stashed. The real (projected) features
# are packed by the stock method untouched -- we never alter what the LLM sees,
# only which positions the decoder later drops.

from __future__ import annotations

import math
import types

import torch
import torch.nn as nn

from .vispruner_select import vispruner_select_keep_mask, received_attention_from_last_layer


_VP_SENTINEL = -1.0e30  # importance value for structural (newline) rows (unused; kept via structural flag)


def _find_vispruner_decoder(model):
    """Return the inner Llama-like decoder that llama_model_vispruner patched."""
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


def _anyres_unpad(image_feature_map, image_size):
    """Copy of transformers.models.llava_onevision.modeling_llava_onevision.unpad_image.

    ``image_feature_map`` : (C, H, W). Removes the padding introduced by the
    square-resize so the crop matches the original aspect ratio.
    """
    from transformers.models.llava_onevision.modeling_llava_onevision import unpad_image

    return unpad_image(image_feature_map, image_size)


def _pack_one_image_with_aux(
    projected_feature,      # (num_crops, N, C_llm) stock projected features for THIS image
    aux_feature,            # (num_crops, N, Cv+2) preproj feats | importance | structural
    image_size,             # (2,) H, W
    height,
    width,
    config,
    image_newline,
    vision_aspect_ratio,
):
    """Reproduce HF pack_image_features for a single image, threading aux channels.

    Returns (packed_projected (L, C_llm), packed_aux (L, Cv+2)) where the aux
    rows are in EXACT correspondence with the packed projected rows.
    """
    from transformers.models.llava_onevision.modeling_llava_onevision import get_anyres_image_grid_shape

    Caux = aux_feature.shape[-1]

    if projected_feature.shape[0] > 1:
        base_proj = projected_feature[0]                 # (N, C_llm)
        base_aux = aux_feature[0]                        # (N, Caux)
        crop_proj = projected_feature[1:]                # (P, N, C_llm)
        crop_aux = aux_feature[1:]                        # (P, N, Caux)

        num_patch_width, num_patch_height = None, None
        num_patch_height, num_patch_width = get_anyres_image_grid_shape(
            image_size, config.image_grid_pinpoints, config.vision_config.image_size
        )

        def _to_map(flat, C):
            # (P, N, C) -> (C, H*nph, W*npw) exactly as HF does.
            m = flat.view(num_patch_height, num_patch_width, height, width, C)
            m = m.permute(4, 0, 2, 1, 3).contiguous()
            m = m.flatten(1, 2).flatten(2, 3)            # (C, nph*H, npw*W)
            return m

        proj_map = _to_map(crop_proj, crop_proj.shape[-1])
        aux_map = _to_map(crop_aux, Caux)

        proj_map = _anyres_unpad(proj_map, image_size)   # (C_llm, H', W')
        aux_map = _anyres_unpad(aux_map, image_size)     # (Caux, H', W')

        # HF optionally bilinear-downsamples when the crop grid is too large.
        max_num_patches = int(vision_aspect_ratio.strip("anyres_max_"))
        channels, curr_height, curr_width = proj_map.shape
        ratio = math.sqrt(curr_height * curr_width / (max_num_patches * height ** 2))
        if ratio > 1.1:
            new_hw = [int(curr_height // ratio), int(curr_width // ratio)]
            proj_map = nn.functional.interpolate(proj_map[None], new_hw, mode="bilinear")[0]
            # Importance is float -> bilinear is fine and keeps spatial order.
            # Structural channel is all-zero here (newlines not added yet), so
            # bilinear leaves it zero. Features (preproj) are float -> fine.
            aux_map = nn.functional.interpolate(aux_map[None], new_hw, mode="bilinear")[0]

        # Append newline separator column (one per row), structural=1.
        if image_newline is not None:
            nl = image_newline[:, None, None].expand(*proj_map.shape[:-1], 1).to(proj_map)
            proj_map = torch.cat((proj_map, nl), dim=-1)  # (C_llm, H', W'+1)
            aux_nl = torch.zeros(Caux, aux_map.shape[1], 1, dtype=aux_map.dtype, device=aux_map.device)
            aux_nl[-1, :, :] = 1.0                        # structural flag = 1
            aux_map = torch.cat((aux_map, aux_nl), dim=-1)

        proj_map = proj_map.flatten(1, 2).transpose(0, 1)  # (H'*(W'+1), C_llm)
        aux_map = aux_map.flatten(1, 2).transpose(0, 1)    # (H'*(W'+1), Caux)

        packed_proj = torch.cat((base_proj, proj_map), dim=0)
        packed_aux = torch.cat((base_aux, aux_map), dim=0)
    else:
        packed_proj = projected_feature[0]
        packed_aux = aux_feature[0]
        if image_newline is not None:
            nl = image_newline[None].to(packed_proj)
            packed_proj = torch.cat((packed_proj, nl), dim=0)
            aux_nl = torch.zeros(1, Caux, dtype=packed_aux.dtype, device=packed_aux.device)
            aux_nl[0, -1] = 1.0                            # structural flag = 1
            packed_aux = torch.cat((packed_aux, aux_nl), dim=0)

    return packed_proj, packed_aux


def install_vispruner_llava_onevision(model, *, visual_token_num, important_ratio=0.5, ref_image_len=729):
    """Monkey-patch a HF LlavaOnevision model so it stashes a VisPruner keep-mask.

    ``visual_token_num`` : per-image retained-token budget authored for
                           ``ref_image_len`` reference tokens; scaled by
                           n_packed/ref_image_len at runtime (AnyRes ratio).
    """
    decoder = _find_vispruner_decoder(model)
    if decoder is None:
        raise TypeError("Could not locate the VisPruner-patched Llama decoder inside the OneVision model.")

    model._vispruner_visual_token_num = None if visual_token_num is None else int(visual_token_num)
    model._vispruner_important_ratio = float(important_ratio)
    model._vispruner_ref_image_len = None if ref_image_len is None else int(ref_image_len)
    model._vispruner_decoder_ref = decoder

    orig_get_image_features = model.get_image_features.__func__ if hasattr(model.get_image_features, "__func__") else model.get_image_features

    def patched_get_image_features(self, pixel_values, image_sizes, vision_feature_layer, vision_feature_select_strategy):
        # Faithful copy of HF get_image_features, additionally capturing the
        # SigLIP last-layer attention and the pre-projection features.
        from transformers.models.llava_onevision.modeling_llava_onevision import image_size_to_num_patches

        image_num_patches = [
            image_size_to_num_patches(
                image_size=imsize,
                grid_pinpoints=self.config.image_grid_pinpoints,
                patch_size=self.config.vision_config.image_size,
            )
            for imsize in image_sizes
        ]
        if pixel_values.dim() == 5:
            _pixel_values_list = [pix_val[:num_patch] for pix_val, num_patch in zip(pixel_values, image_num_patches)]
            pixel_values = torch.cat(_pixel_values_list, dim=0)
        elif pixel_values.dim() != 4:
            raise ValueError(f"pixel_values of shape {pixel_values.shape}, expect to be of 4 or 5 dimensions")

        vt_out = self.vision_tower(pixel_values, output_hidden_states=True, output_attentions=True)
        if isinstance(vision_feature_layer, int):
            selected_image_feature = vt_out.hidden_states[vision_feature_layer]
        else:
            hs_pool = [vt_out.hidden_states[layer_idx] for layer_idx in vision_feature_layer]
            selected_image_feature = torch.cat(hs_pool, dim=-1)

        attentions_last = vt_out.attentions[-1]  # (num_crops, H, N, N)
        received = received_attention_from_last_layer(attentions_last)  # (num_crops, N)

        if vision_feature_select_strategy == "default":
            selected_image_feature = selected_image_feature[:, 1:]
            received = received[:, 1:]

        preproj = selected_image_feature  # (num_crops, N, Cv) -- diversity space
        image_features = self.multi_modal_projector(selected_image_feature)

        image_features = torch.split(image_features, image_num_patches, dim=0)
        preproj = torch.split(preproj, image_num_patches, dim=0)
        received = torch.split(received, image_num_patches, dim=0)
        # Stash aux for the packing hook (per this forward).
        self._vispruner_aux_preproj = preproj
        self._vispruner_aux_received = received
        return image_features

    orig_pack = model.pack_image_features.__func__ if hasattr(model.pack_image_features, "__func__") else model.pack_image_features

    def patched_pack_image_features(self, image_features, image_sizes, image_newline=None, vision_aspect_ratio="anyres_max_9"):
        # Stock packing for the real features (what the LLM sees).
        packed_features, feature_lens = orig_pack(
            self, image_features, image_sizes, image_newline=image_newline, vision_aspect_ratio=vision_aspect_ratio
        )

        preproj_list = getattr(self, "_vispruner_aux_preproj", None)
        received_list = getattr(self, "_vispruner_aux_received", None)
        if preproj_list is None or received_list is None:
            # No aux captured -> leave keep-mask unset (decoder falls back to full).
            self._vispruner_decoder_ref._vispruner_keep_visual_mask = None
            return packed_features, feature_lens

        height = width = self.config.vision_config.image_size // self.config.vision_config.patch_size

        per_image_masks = []
        for idx, image_feature in enumerate(image_features):
            preproj = preproj_list[idx]            # (num_crops, N, Cv)
            received = received_list[idx]          # (num_crops, N)
            num_crops, N, Cv = preproj.shape
            # combined aux: [preproj (Cv) | importance (1) | structural (1)]
            importance = received.unsqueeze(-1)                       # (num_crops, N, 1)
            structural = torch.zeros(num_crops, N, 1, dtype=preproj.dtype, device=preproj.device)
            aux = torch.cat([preproj, importance.to(preproj.dtype), structural], dim=-1)  # (num_crops, N, Cv+2)

            _, packed_aux = _pack_one_image_with_aux(
                image_feature, aux, image_sizes[idx], height, width,
                self.config, image_newline, vision_aspect_ratio,
            )
            L = packed_aux.shape[0]
            feats = packed_aux[:, :Cv]                     # (L, Cv)
            imp = packed_aux[:, Cv]                        # (L,)
            struct = packed_aux[:, Cv + 1] > 0.5           # (L,) bool

            # Resolve the total budget for THIS image (AnyRes ratio scaling).
            budget = self._vispruner_visual_token_num
            if budget is None:
                per_image_masks.append(torch.ones(L, dtype=torch.bool, device=feats.device))
                continue
            ref = self._vispruner_ref_image_len
            if ref is not None and ref > 0:
                budget = int(round(budget * float(L) / float(ref)))
            budget = max(1, min(int(budget), L))

            num_struct = int(struct.sum().item())
            keep = struct.clone()
            remaining = budget - num_struct
            if remaining <= 0:
                # Budget smaller than structural count: keep structural only
                # (degenerate; warn-free -- structural tokens are mandatory).
                per_image_masks.append(keep)
                continue

            pool = ~struct
            pool_idx = torch.nonzero(pool, as_tuple=False).flatten()
            if pool_idx.numel() <= remaining:
                keep[pool_idx] = True
                per_image_masks.append(keep)
                continue

            sub_feats = feats[pool_idx].unsqueeze(0)       # (1, P, Cv)
            sub_imp = imp[pool_idx].unsqueeze(0)           # (1, P)
            sub_mask = vispruner_select_keep_mask(
                sub_feats, sub_imp, remaining, self._vispruner_important_ratio
            )[0]                                           # (P,) bool
            keep[pool_idx[sub_mask]] = True
            per_image_masks.append(keep)

        keep_mask = torch.cat(per_image_masks, dim=0) if per_image_masks else None
        if keep_mask is not None and int(keep_mask.numel()) != int(feature_lens.sum().item()):
            raise ValueError(
                f"VisPruner keep-mask length {int(keep_mask.numel())} != packed visual length "
                f"{int(feature_lens.sum().item())} (OneVision packing/aux mismatch)."
            )
        self._vispruner_decoder_ref._vispruner_keep_visual_mask = keep_mask
        # clear aux for the next forward
        self._vispruner_aux_preproj = None
        self._vispruner_aux_received = None
        return packed_features, feature_lens

    model.get_image_features = types.MethodType(patched_get_image_features, model)
    model.pack_image_features = types.MethodType(patched_pack_image_features, model)
    print(
        f"[VisPruner][OneVision] installed vision hook: budget={visual_token_num} "
        f"important_ratio={important_ratio} ref_image_len={ref_image_len}"
    )
