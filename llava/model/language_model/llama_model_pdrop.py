# PyramidDrop (PDrop, Cooperx521/PyramidDrop) port for the backbone
# comparison (ConvLLaVA-7B / Cambrian-1-13B, both native LLaMA decoders).
#
# Official algorithm (modeling_llama_pdrop.py pdrop_rank_drop): at each stage
# boundary layer, image tokens are ranked by the softmax attention that the
# LAST instruction token pays to them (mean over heads), the lowest-ranked
# tokens are dropped by the stage ratio, and position ids are recalculated for
# the shortened sequence. Ranking here reads the boundary layer's own attention
# row (identical values to the official one-row q@k softmax); pruning applies
# after that layer computes, matching the prune-schedule semantics used by all
# decoder-side methods in this repo.
#
# Budget convention: stage targets come from
# scripts/eval_baselines/gen_baseline_schedules.py. They preserve PDrop's
# geometric ratio structure (r, r^2, r^3 per stage) with r solved so the
# layer-averaged retained count hits the KEEP_TOKENS budget. Stage layers use
# the repo's scaled prune layers (2/6/15-style) because the official (L/4,
# L/2, 3L/4) boundaries cannot reach averages below 8N/32.

"""LlamaModel + PyramidDrop inplace 分层剪枝（最后指令 token 注意力排序）。

Requires attention weights at schedule layers during prefill.
Use ``model.generate(..., use_cache=False)``.
"""

from typing import List, Optional, Tuple, Union
import inspect
import types

import torch

from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, logger


def patch_llama_rotary_emb_for_pdrop(llama_inner, rope_table_len: int = 1000) -> None:
    """位置重排后仍防御性抬高 RoPE 表长（同 diff 版脚手架）。"""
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


class LlamaModelPDrop(LlamaModel):
    """``LlamaModel`` + PyramidDrop：多阶段按最后指令 token 注意力排序丢弃。"""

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
        self.pdrop_prune_schedule = None
        # When set, scale schedule targets by n_img/ref_len (AnyRes backbones).
        self.pdrop_ref_image_len = None
        self.pdrop_target_avg_tokens = None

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

        use_pdrop = getattr(self, "use_fast_v", False) and getattr(self, "fast_v_inplace", True)
        prune_schedule = getattr(self, "pdrop_prune_schedule", None)

        if (
            not use_pdrop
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
                "PDrop inplace pruning is not compatible with use_cache=True. "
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

        def _prepare_pdrop_decoder_attention_mask(mask, cur_batch_size, cur_seq_length, cur_inputs_embeds):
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
        attention_mask = _prepare_pdrop_decoder_attention_mask(attention_mask, batch_size, seq_length, inputs_embeds)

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

        prune_map = {int(layer): int(target) for layer, target in prune_schedule}

        self._fastv_rope_index_ub = None
        vis_token_counts = []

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

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            past_key_value = past_key_values[idx] if past_key_values is not None else None

            is_prune_layer = idx in prune_map and v_token_num > 1
            layer_out_att = True if is_prune_layer else output_attentions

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
                ref_image_len = getattr(self, "pdrop_ref_image_len", None)
                if ref_image_len is not None and int(ref_image_len) > 0:
                    target_keep = max(1, int(round(target_keep * float(n_image) / float(ref_image_len))))

                if target_keep < v_token_num:
                    img_end = v_token_start + v_token_num
                    # PDrop 排序：最后一个 instruction token 的注意力行（多头平均）
                    attention_avg_head = torch.mean(layer_outputs[1], dim=1)[0]  # [L, L]
                    scores = attention_avg_head[-1][v_token_start:img_end]
                    keep_vis_rel = scores.topk(int(target_keep), dim=-1).indices.sort().values

                    seq_len_cur = int(hidden_states.shape[1])
                    keep_seq_idx = torch.cat(
                        (
                            torch.arange(v_token_start, device=device),
                            keep_vis_rel + v_token_start,
                            torch.arange(img_end, seq_len_cur, device=device),
                        )
                    )
                    hidden_states = hidden_states[:, keep_seq_idx, :]
                    v_token_num = int(keep_vis_rel.numel())

                    # 官方实现：丢弃后重新计算 position ids（紧凑重排）
                    new_seq_length = int(hidden_states.shape[1])
                    base = torch.arange(new_seq_length, device=device, dtype=torch.long)
                    position_ids = base.unsqueeze(0).expand(batch_size, -1)
                    cache_position = torch.arange(new_seq_length, device=device, dtype=torch.long)
                    self._fastv_rope_index_ub = None

                    attention_mask = _prepare_pdrop_decoder_attention_mask(
                        None, batch_size, new_seq_length, hidden_states
                    )

            vis_token_counts.append(int(v_token_num))

            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)

            if layer_out_att and all_self_attns is not None:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # Equal-Tokens audit（仿 SparseVLMs）：逐层平均保留视觉 token 数
        if vis_token_counts:
            equal_tokens = sum(vis_token_counts) / float(len(vis_token_counts))
            self._equal_tokens_pool = float(getattr(self, "_equal_tokens_pool", 0.0)) + equal_tokens
            self._equal_tokens_count = int(getattr(self, "_equal_tokens_count", 0)) + 1
            if self._equal_tokens_count % 50 == 1:
                target = getattr(self, "pdrop_target_avg_tokens", None)
                print(
                    f"[PDrop] Equal Tokens: {self._equal_tokens_pool / self._equal_tokens_count:.1f}"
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


def configure_llama_pdrop(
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
    """Attach PDrop hyper-parameters to the inner decoder."""
    if not prune_schedule:
        raise ValueError("PDrop requires an explicit prune schedule (layer:target pairs)")
    schedule = [(int(layer), int(target)) for layer, target in prune_schedule]
    llama_inner.use_fast_v = True
    llama_inner.fast_v_inplace = inplace
    llama_inner.fast_v_sys_length = int(sys_len)
    llama_inner.fast_v_image_token_length = int(image_len)
    llama_inner.pdrop_prune_schedule = schedule
    llama_inner.pdrop_target_avg_tokens = target_avg_tokens
    if ref_image_len is None:
        llama_inner.pdrop_ref_image_len = None
    else:
        ref = int(ref_image_len)
        if ref <= 0:
            raise ValueError("ref_image_len must be positive when set")
        llama_inner.pdrop_ref_image_len = ref
    patch_llama_rotary_emb_for_pdrop(llama_inner, rope_table_len=rope_table_len)
    print(
        f"[PDrop] schedule={schedule}, sys_len={sys_len}, image_len={image_len}"
        + (f", ref_image_len={ref_image_len} (runtime ratio scale)" if ref_image_len else "")
        + (f", target_avg={target_avg_tokens}" if target_avg_tokens is not None else "")
    )


def patch_llama_like_model_pdrop(llama_inner, **configure_kwargs) -> None:
    """Patch an already-created Llama-compatible decoder instance."""
    required = ("layers", "embed_tokens", "norm")
    missing = [name for name in required if not hasattr(llama_inner, name)]
    if missing:
        raise TypeError(
            "PDrop can only patch Llama-like decoder modules; "
            f"missing attributes: {', '.join(missing)}"
        )
    llama_inner.forward = types.MethodType(LlamaModelPDrop.forward, llama_inner)
    configure_llama_pdrop(llama_inner, **configure_kwargs)
