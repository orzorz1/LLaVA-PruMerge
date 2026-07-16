# Copyright 2023 Haotian Liu and FastV authors (PKU NLP).
# FastV logic adapted from https://github.com/pkunlp-icler/FastV (ECCV 2024).
# This file is a standalone extension for LLaVA-PruMerge; does not modify upstream transformers.

"""LlamaModel + FastV inplace 剪枝，视觉 token 排名使用双差分（``fastv_diff``）。

Requires ``output_attentions=True`` internally during prefill to read layer (K-1) attentions.
Use ``model.generate(..., use_cache=False)`` — KV cache is incompatible with inplace pruning.
"""

from typing import List, Optional, Tuple, Union
import inspect
import os
import types

import torch

from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, logger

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

# 显式多阶段剪枝：在 layer 执行完成后剪枝（layer 从 0 计数）
# key = 最终保留视觉 token 数；value = [(layer, target_keep), ...]
# 32 层（Vicuna-7B / LLaVA-1.5-7B / Video-LLaVA-7B）参考表；40 层（13B）见下方注释。
_FASTV_PRUNE_SCHEDULES = {
    20: [(2, 66), (6, 34), (15, 20)],
    28: [(2, 246), (6, 54), (15, 28)],
    60: [(2, 238), (6, 108), (15, 60)],
    118: [(2, 300), (6, 200), (15, 118)],
    181: [(2, 392), (6, 266), (15, 181)],
}
# _FASTV_PRUNE_SCHEDULES = {
#     20:  [(2, 102), (8, 34),  (19, 20)],    # 等效 64
#     28:  [(2, 251), (8, 54),  (19, 28)],    # 等效 96
#     60:  [(2, 253), (8, 108), (19, 60)],    # 等效 128
#     118: [(2, 308), (8, 200), (19, 118)],   # 等效 192
#     181: [(2, 394), (8, 266), (19, 181)],   # 等效 256
# }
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

        if not use_fastv or past_key_values is not None:
            return super().forward(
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

        if use_cache:
            msg = (
                "FastV inplace pruning is not compatible with use_cache=True. "
                "For correct results use model.generate(..., use_cache=False)."
            )
            if hasattr(logger, "warning_once"):
                logger.warning_once(msg)
            else:
                logger.warning(msg)

        if self.gradient_checkpointing and self.training:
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

        prune_schedule = getattr(self, "fastv_prune_schedule", None)
        prune_map = {int(layer): int(target) for layer, target in prune_schedule} if prune_schedule else None

        layer_outputs = None
        # 每条序列开始前清掉；若剪枝后需要扩大 RoPE 表长度，会在下面写入最大位置
        self._fastv_rope_index_ub = None
        current_n_img = None
        stage2_enabled = False
        cur_attn_mask = attention_mask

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
            rotary_emb = getattr(self, "rotary_emb", None)
            if rotary_emb is None:
                return None
            try:
                return rotary_emb(cur_hidden_states, position_ids)
            except TypeError:
                return rotary_emb(cur_hidden_states, position_ids=position_ids)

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

        def _prune_image_tokens(last_layer_attention_avg, cur_hidden_states, n_img, target_keep):
            nonlocal position_ids, cache_position
            seq_len_now = int(cur_hidden_states.shape[1])
            sys_len_now = max(0, min(int(SYS_LENGTH), seq_len_now))
            n_img = max(0, min(int(n_img), seq_len_now - sys_len_now))
            if n_img <= 0:
                return cur_hidden_states, cur_attn_mask, 0
            img_end = sys_len_now + n_img
            target_keep = max(1, min(int(target_keep), n_img))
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
            )

            keep_indexs = torch.cat(
                (
                    torch.arange(sys_len_now, device=device),
                    top_attention_rank_index,
                    torch.arange(img_end, cur_hidden_states.shape[1], device=device),
                )
            )
            keep_indexs = keep_indexs.sort().values
            keep_indexs = keep_indexs[(keep_indexs >= 0) & (keep_indexs < seq_len_now)]
            new_seq_length = keep_indexs.shape[0]
            cur_hidden_states = cur_hidden_states[:, keep_indexs, :]

            pos_mode = getattr(self, "fast_v_rope_positions_after_prune", "relative")
            if pos_mode == "absolute":
                position_ids = _select_positions(position_ids, keep_indexs)
                cache_position = _select_positions(cache_position, keep_indexs)
                self._fastv_rope_index_ub = int(position_ids.max().item()) + 1
            else:
                position_ids = _make_relative_position_ids(new_seq_length)
                cache_position = torch.arange(new_seq_length, device=device, dtype=torch.long)
                self._fastv_rope_index_ub = None

            new_attention_mask = _prepare_fastv_decoder_attention_mask(None, batch_size, new_seq_length, cur_hidden_states)
            return cur_hidden_states, new_attention_mask, int(top_attention_rank_index.numel())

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
                        hidden_states, new_attention_mask, current_n_img = _prune_image_tokens(
                            last_layer_attention_avg,
                            hidden_states,
                            n_img,
                            target_keep,
                        )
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
                        layer_outputs[1], SYS_LENGTH, stage2_n_img, gravity_kernel=gravity_kernel
                    )
                    hidden_states, new_attention_mask, current_n_img = _prune_image_tokens(
                        last_layer_attention_avg,
                        hidden_states,
                        current_n_img,
                        FINAL_ATTENTION_RANK,
                    )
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

            if prune_map is not None and idx in prune_map:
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
                    hidden_states, cur_attn_mask, current_n_img = _prune_image_tokens(
                        last_layer_attention_avg,
                        hidden_states,
                        n_img,
                        target_keep,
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
    llama_inner.forward = types.MethodType(LlamaModelFastVDiff.forward, llama_inner)
    configure_llama_fastv_diff(llama_inner, **configure_kwargs)
