# SparseVLM+ (v2.0, journal version of Gumpest/SparseVLMs, USE_VERSION=2_0)
# port for the backbone comparison. Standalone file; algorithm follows the
# reference implementation exactly:
#   - text raters selected once from layer-0 hidden states (SparseVLM 3.2)
#   - at each schedule layer, that layer's post-softmax attention is first
#     corrected for Attention Gravity (divide by the all-ones-QK RoPE kernel,
#     SparseVLM+ 4.2, modelling_sparse_llama.py:241-251), then reduced to the
#     top Kp = H/2 priority heads by text->visual attention mass (SparseVLM+
#     4.3, score.py select_attn_head_by_sum; paper: "Kp = H/2 ... in our
#     experiments"), then averaged over heads and rater rows
#   - top-k visual tokens kept (k = min(target, v_num - 1)); NO token merge
#     (v2.0 cancels recycling), surviving tokens keep their ORIGINAL position
#     ids (modelling_sparse_llama.py:273-274, 311-314)
# Scaffolding (mask/RoPE/monkey-patch) copied from llama_model_diff.py; the
# M-RoPE-aware gravity kernel mirrors _fastv_rope_gravity_kernel there.
#
# Budget convention: schedule targets follow the layer-averaged budget derived
# by scripts/eval_baselines/gen_baseline_schedules.py.

"""LlamaModel + SparseVLM+ v2.0 inplace 稀疏化（重力校正 + priority heads）。

Requires attention weights at schedule layers during prefill.
Use ``model.generate(..., use_cache=False)``.
"""

from typing import List, Optional, Tuple, Union
import inspect
import types

import torch

from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, logger

_SPARSEVLM_PLUS_WARNED = set()


def _svp_warn_once(key, msg):
    if key not in _SPARSEVLM_PLUS_WARNED:
        _SPARSEVLM_PLUS_WARNED.add(key)
        print(f"[SparseVLM+][WARN] {msg}")


def _svp_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def sparsevlm_plus_rope_gravity_kernel(position_embeddings, model=None):
    """SparseVLM+ 4.2: positional attention kernel of all-ones q/k under RoPE.

    Mirrors the official code (ones q/k -> apply RoPE -> q @ k^T / sqrt(d)).
    The kernel is identical across heads (all-ones inputs share cos/sin), so a
    single [L, L] matrix is returned; dividing the head-mean by it equals the
    official per-head division.

    Supported rotary shapes:
    - standard 1D RoPE: cos/sin [L, D] or [B, L, D]
    - Qwen2.5-VL M-RoPE: cos/sin [3, B, L, D]; composed per
      config rope_scaling["mrope_section"] like apply_multimodal_rotary_pos_emb.

    Any other shape warns once and returns None so callers skip the correction.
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
        rope_scaling = getattr(getattr(model, "config", None), "rope_scaling", None)
        mrope_section = rope_scaling.get("mrope_section") if isinstance(rope_scaling, dict) else None
        if not mrope_section:
            _svp_warn_once(
                "mrope_section",
                "gravity correction: M-RoPE cos/sin detected but config.rope_scaling['mrope_section'] "
                "is unavailable; skipping correction.",
            )
            return None
        sections = list(mrope_section) * 2
        if sum(sections) != int(cos.shape[-1]):
            _svp_warn_once(
                "mrope_sum",
                f"gravity correction: mrope_section {mrope_section} does not cover head_dim "
                f"{int(cos.shape[-1])}; skipping correction.",
            )
            return None
        cos = torch.cat([chunk[i % 3] for i, chunk in enumerate(cos.split(sections, dim=-1))], dim=-1)
        sin = torch.cat([chunk[i % 3] for i, chunk in enumerate(sin.split(sections, dim=-1))], dim=-1)
    if cos.dim() != 3:
        _svp_warn_once(
            f"shape:{tuple(cos.shape)}",
            f"gravity correction: unsupported rotary embedding shape {tuple(cos.shape)}; skipping correction.",
        )
        return None
    head_dim = int(cos.shape[-1])
    ones = torch.ones((1, cos.shape[-2], head_dim), device=cos.device, dtype=torch.float32)
    q_rot = ones * cos[:1] + _svp_rotate_half(ones) * sin[:1]
    kernel = (q_rot[0] @ q_rot[0].transpose(0, 1)) / (head_dim ** 0.5)  # [L, L]
    return kernel


def sparsevlm_plus_select_text_raters(hidden_states, v_token_start, v_token_num):
    """Reference rater selection (modelling_sparse_llama.py:198-204).

    Returns rater indices RELATIVE to the text segment.
    """
    text_token_start = v_token_start + v_token_num
    if text_token_start >= hidden_states.shape[1]:
        return None
    v_t = hidden_states[:, v_token_start:text_token_start, :]
    t_t = hidden_states[:, text_token_start:, :]
    m_v_t = v_t.float() @ t_t.float().transpose(1, 2)  # [1, v_num, t_num]
    m_v_t = m_v_t.softmax(2).mean(1)  # [1, t_num]
    idx = torch.where(m_v_t > m_v_t.mean())[1]
    if idx.numel() == 0:
        idx = torch.arange(m_v_t.shape[1], device=hidden_states.device)
    return idx


def sparsevlm_plus_relation_scores(
    attn_weights,
    rater_rel_idx,
    v_token_start,
    v_token_num,
    text_token_start,
    gravity_kernel=None,
):
    """v2.0 scoring: gravity-correct -> select Kp=H/2 priority heads -> mean.

    Order follows the reference forward: correction (4.2) is applied before
    head selection (4.3), which runs on the corrected attention.
    """
    attn = attn_weights[0]  # [H, L, L]; batch size 1 (reference assumption)
    if gravity_kernel is not None and gravity_kernel.shape[-1] == attn.shape[-1]:
        attn = attn.to(dtype=torch.float32) / gravity_kernel
        # The ones-RoPE kernel can cross zero at some relative distances;
        # neutralize inf/NaN entries instead of propagating them.
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)

    rater_rows = rater_rel_idx + text_token_start
    rater_rows = rater_rows[rater_rows < attn.shape[-1]]
    if rater_rows.numel() == 0:
        rater_rows = torch.tensor([attn.shape[-1] - 1], device=attn.device)

    # Priority heads (score.py select_attn_head_by_sum): top Kp by total
    # rater->visual attention mass. Paper sets Kp = H/2.
    num_heads = int(attn.shape[0])
    kp = max(1, num_heads // 2)
    if kp < num_heads:
        head_mass = attn[:, rater_rows][:, :, v_token_start:text_token_start].sum(dim=(1, 2))
        attn = attn.index_select(0, head_mass.topk(kp).indices)

    scores = attn.mean(0)  # [L, L]
    relation = scores[rater_rows, v_token_start:v_token_start + v_token_num]  # [R, v]
    return relation.mean(0)  # [v]


def patch_llama_rotary_emb_for_sparsevlm_plus(llama_inner, rope_table_len: int = 1000) -> None:
    """剪枝后 position_ids 保留原值；动态抬高 RoPE 表长（同 diff 版）。"""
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


class LlamaModelSparseVLMPlus(LlamaModel):
    """``LlamaModel`` + SparseVLM+ v2.0（重力校正 + priority heads，无合并）。"""

    def __init__(self, config):
        for name, value in (
            ("attention_dropout", 0.0),
            ("attention_bias", False),
            ("mlp_bias", False),
        ):
            if not hasattr(config, name):
                setattr(config, name, value)
        super().__init__(config)
        self.use_fast_v = False
        self.fast_v_inplace = True
        self.fast_v_sys_length = 35
        self.fast_v_image_token_length = 576
        self.sparsevlm_prune_schedule = None
        # When set (e.g. OneVision=729), scale schedule targets by n_img/ref_len.
        self.sparsevlm_ref_image_len = None
        self.sparsevlm_target_avg_tokens = None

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

        use_sparse = getattr(self, "use_fast_v", False) and getattr(self, "fast_v_inplace", True)
        prune_schedule = getattr(self, "sparsevlm_prune_schedule", None)

        if (
            not use_sparse
            or not prune_schedule
            or past_key_values is not None
            or (self.gradient_checkpointing and self.training)
        ):
            return super().forward(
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

        if use_cache:
            msg = (
                "SparseVLM+ inplace pruning is not compatible with use_cache=True. "
                "For correct results use model.generate(..., use_cache=False)."
            )
            if hasattr(logger, "warning_once"):
                logger.warning_once(msg)
            else:
                logger.warning(msg)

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

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(seq_length, dtype=torch.long, device=device)
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.long()
            if position_ids.dim() == 2:
                position_ids = position_ids.view(-1, seq_length)

        if cache_position is None or int(cache_position.numel()) != int(seq_length):
            cache_position = torch.arange(seq_length, dtype=torch.long, device=position_ids.device)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        def _prepare_sparse_decoder_attention_mask(mask, cur_batch_size, cur_seq_length, cur_inputs_embeds):
            if hasattr(self, "_prepare_decoder_attention_mask"):
                return self._prepare_decoder_attention_mask(
                    mask, (cur_batch_size, cur_seq_length), cur_inputs_embeds, 0
                )

            dtype = cur_inputs_embeds.dtype
            device = cur_inputs_embeds.device
            min_dtype = torch.finfo(dtype).min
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
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.bool, device=inputs_embeds.device)
        attention_mask = _prepare_sparse_decoder_attention_mask(attention_mask, batch_size, seq_length, inputs_embeds)

        hidden_states = inputs_embeds

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        V_TOKEN_START = int(getattr(self, "_fastv_runtime_image_start", self.fast_v_sys_length))
        n_image = int(getattr(self, "_fastv_runtime_n_image", self.fast_v_image_token_length))
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        seq_len_now = int(hidden_states.shape[1])
        v_token_start = max(0, min(V_TOKEN_START, seq_len_now))
        v_token_num = max(0, min(n_image, seq_len_now - v_token_start))
        text_token_start = v_token_start + v_token_num

        prune_map = {int(layer): int(target) for layer, target in prune_schedule}

        # Select Text Raters (from SparseVLM 3.2), once from layer-0 states.
        rater_rel_idx = None
        if v_token_num > 0:
            rater_rel_idx = sparsevlm_plus_select_text_raters(hidden_states, v_token_start, v_token_num)
        do_sparse = rater_rel_idx is not None and v_token_num > 0

        self._fastv_rope_index_ub = None
        vis_token_counts = []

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

        def _compute_position_embeddings(cur_hidden_states):
            rotary_emb = getattr(self, "rotary_emb", None)
            if rotary_emb is None:
                return None
            try:
                return rotary_emb(cur_hidden_states, position_ids)
            except TypeError:
                return rotary_emb(cur_hidden_states, position_ids=position_ids)

        def _layer_position_embeddings(decoder_layer, cur_hidden_states):
            """Gravity kernel needs cos/sin; prefer the model-level rotary, fall
            back to the layer's own rotary_emb (older transformers)."""
            pe = _compute_position_embeddings(cur_hidden_states)
            if pe is not None:
                return pe
            rope = getattr(getattr(decoder_layer, "self_attn", None), "rotary_emb", None)
            if rope is None:
                return None
            try:
                seq_len = int(position_ids.max().item()) + 1
                cos, sin = rope(cur_hidden_states, seq_len=seq_len)
                # index by position ids to get [B, L, D]
                return cos[position_ids[0]], sin[position_ids[0]]
            except Exception:
                return None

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
                    layer_kwargs["position_embeddings"] = _compute_position_embeddings(cur_hidden_states)
                if not accepts_kwargs:
                    layer_kwargs = {k: v for k, v in layer_kwargs.items() if k in params}
            except (TypeError, ValueError):
                pass
            return decoder_layer(cur_hidden_states, **layer_kwargs)

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            past_key_value = past_key_values[idx] if past_key_values is not None else None

            is_prune_layer = do_sparse and idx in prune_map and v_token_num > 1
            layer_out_att = True if is_prune_layer else output_attentions

            gravity_pe = _layer_position_embeddings(decoder_layer, hidden_states) if is_prune_layer else None

            layer_outputs = _call_decoder_layer(
                decoder_layer,
                hidden_states,
                attention_mask,
                layer_out_att,
                past_key_value,
            )
            hidden_states = layer_outputs[0]

            if is_prune_layer:
                target_keep = prune_map[idx]
                ref_image_len = getattr(self, "sparsevlm_ref_image_len", None)
                if ref_image_len is not None and int(ref_image_len) > 0:
                    target_keep = max(1, int(round(target_keep * float(n_image) / float(ref_image_len))))

                if target_keep < v_token_num:
                    gravity_kernel = sparsevlm_plus_rope_gravity_kernel(gravity_pe, self)
                    relation = sparsevlm_plus_relation_scores(
                        layer_outputs[1],
                        rater_rel_idx,
                        v_token_start,
                        v_token_num,
                        text_token_start,
                        gravity_kernel=gravity_kernel,
                    )

                    # 参考实现：k = min(target, v_num - 1)
                    k_keep = max(1, min(int(target_keep), v_token_num - 1))
                    keep_vis_rel = relation.topk(k_keep, dim=-1).indices.sort().values

                    seq_len_cur = int(hidden_states.shape[1])
                    keep_seq_idx = torch.cat(
                        (
                            torch.arange(v_token_start, device=device),
                            keep_vis_rel + v_token_start,
                            torch.arange(text_token_start, seq_len_cur, device=device),
                        )
                    )

                    hidden_states = hidden_states[:, keep_seq_idx, :]
                    v_token_num = int(keep_vis_rel.numel())
                    text_token_start = v_token_start + v_token_num

                    # v2.0: surviving tokens keep their original position ids.
                    position_ids = _select_positions(position_ids, keep_seq_idx)
                    cache_position = _select_positions(cache_position, keep_seq_idx)
                    self._fastv_rope_index_ub = int(position_ids.max().item()) + 1

                    attention_mask = _prepare_sparse_decoder_attention_mask(
                        None, batch_size, int(hidden_states.shape[1]), hidden_states
                    )

            vis_token_counts.append(int(v_token_num))

            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)

            if layer_out_att and all_self_attns is not None:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # Equal-Tokens audit（仿 SparseVLMs modelling_sparse_llama.py:359-371）
        if vis_token_counts:
            equal_tokens = sum(vis_token_counts) / float(len(vis_token_counts))
            self._equal_tokens_pool = float(getattr(self, "_equal_tokens_pool", 0.0)) + equal_tokens
            self._equal_tokens_count = int(getattr(self, "_equal_tokens_count", 0)) + 1
            if self._equal_tokens_count % 50 == 1:
                target = getattr(self, "sparsevlm_target_avg_tokens", None)
                print(
                    f"[SparseVLM+] Equal Tokens: {self._equal_tokens_pool / self._equal_tokens_count:.1f}"
                    + (f" (target avg {target})" if target is not None else "")
                )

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


def configure_llama_sparsevlm_plus(
    llama_inner,
    *,
    prune_schedule,
    sys_len: int = 35,
    image_len: int = 576,
    inplace: bool = True,
    rope_table_len: int = 1000,
    ref_image_len=None,
    target_avg_tokens=None,
) -> None:
    """Attach SparseVLM+ hyper-parameters to the inner decoder."""
    if not prune_schedule:
        raise ValueError("SparseVLM+ requires an explicit prune schedule (layer:target pairs)")
    schedule = [(int(layer), int(target)) for layer, target in prune_schedule]
    llama_inner.use_fast_v = True
    llama_inner.fast_v_inplace = inplace
    llama_inner.fast_v_sys_length = int(sys_len)
    llama_inner.fast_v_image_token_length = int(image_len)
    llama_inner.sparsevlm_prune_schedule = schedule
    llama_inner.sparsevlm_target_avg_tokens = target_avg_tokens
    if ref_image_len is None:
        llama_inner.sparsevlm_ref_image_len = None
    else:
        ref = int(ref_image_len)
        if ref <= 0:
            raise ValueError("ref_image_len must be positive when set")
        llama_inner.sparsevlm_ref_image_len = ref
    patch_llama_rotary_emb_for_sparsevlm_plus(llama_inner, rope_table_len=rope_table_len)
    print(
        f"[SparseVLM+] schedule={schedule}, sys_len={sys_len}, image_len={image_len}"
        + (f", ref_image_len={ref_image_len} (runtime ratio scale)" if ref_image_len else "")
        + (f", target_avg={target_avg_tokens}" if target_avg_tokens is not None else "")
    )


def patch_llama_like_model_sparsevlm_plus(llama_inner, **configure_kwargs) -> None:
    """Patch an already-created Llama-compatible decoder instance (HF backbones)."""
    required = ("layers", "embed_tokens", "norm")
    missing = [name for name in required if not hasattr(llama_inner, name)]
    if missing:
        raise TypeError(
            "SparseVLM+ can only patch Llama-like decoder modules; "
            f"missing attributes: {', '.join(missing)}"
        )
    llama_inner.forward = types.MethodType(LlamaModelSparseVLMPlus.forward, llama_inner)
    configure_llama_sparsevlm_plus(llama_inner, **configure_kwargs)
