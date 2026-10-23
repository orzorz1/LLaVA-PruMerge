# FastV baseline (ECCV 2024) for the SparseVLM+ backbone comparison.
# Scoring follows the official FastV code (last token's attention row from
# layer K-1, top-R image tokens kept). Scaffolding (mask/RoPE/monkey-patch)
# copied from llama_model_diff.py, which is validated on all four backbones.
#
# Budget convention: ``keep_tokens_avg`` is the LAYER-AVERAGED retained visual
# token count (SparseVLM+ paper convention). With a single prune before layer
# K, layers 0..K-1 see N tokens and layers K..L-1 see R, so
#     avg = (K*N + (L-K)*R) / L      =>      R = (avg*L - K*N) / (L - K)

"""LlamaModel + FastV inplace 剪枝（baseline 版，逐层平均预算）。

Requires ``output_attentions=True`` internally during prefill to read layer
(K-1) attentions. Use ``model.generate(..., use_cache=False)``.
"""

from typing import List, Optional, Tuple, Union
import inspect
import types

import torch

from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, logger


def fastv_average_keep_to_rank(keep_tokens_avg, image_len, num_layers, fastv_k):
    """Map a layer-averaged budget to the post-layer-K retained count R."""
    keep_tokens_avg = float(keep_tokens_avg)
    image_len = int(image_len)
    num_layers = int(num_layers)
    fastv_k = int(fastv_k)
    if num_layers <= fastv_k:
        raise ValueError(f"num_layers={num_layers} must exceed fastv_k={fastv_k}")
    if keep_tokens_avg >= image_len:
        return image_len
    rank = (keep_tokens_avg * num_layers - fastv_k * image_len) / (num_layers - fastv_k)
    return max(1, min(image_len, int(round(rank))))


def patch_llama_rotary_emb_for_fastv_baseline(llama_inner, rope_table_len: int = 1000) -> None:
    """剪枝后 position_ids 可达剪枝前全长；动态抬高 RoPE 表长（同 diff 版）。"""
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


class LlamaModelFastVBaseline(LlamaModel):
    """``LlamaModel`` + 官方 FastV：第 K-1 层注意力最后一行打分，第 K 层前一次性剪枝。"""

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
        self.fast_v_attention_rank = 288
        self.fast_v_agg_layer = 2
        self.fast_v_target_avg_tokens = None
        self.fast_v_rope_positions_after_prune = "absolute"
        # When set (e.g. OneVision=729), scale R by n_img/ref_len (AnyRes).
        self.fastv_keep_ref_image_len = None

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

        if not use_fastv or past_key_values is not None or (self.gradient_checkpointing and self.training):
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
                "FastV inplace pruning is not compatible with use_cache=True. "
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

        def _prepare_fastv_decoder_attention_mask(mask, cur_batch_size, cur_seq_length, cur_inputs_embeds):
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
        attention_mask = _prepare_fastv_decoder_attention_mask(attention_mask, batch_size, seq_length, inputs_embeds)

        hidden_states = inputs_embeds

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        SYS_LENGTH = int(getattr(self, "_fastv_runtime_image_start", self.fast_v_sys_length))
        IMAGE_TOKEN_LENGTH = int(getattr(self, "_fastv_runtime_n_image", self.fast_v_image_token_length))
        AGG_LAYER = int(self.fast_v_agg_layer)
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        layer_outputs = None
        self._fastv_rope_index_ub = None
        current_n_img = int(IMAGE_TOKEN_LENGTH)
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

            need_attn_for_prune = idx == AGG_LAYER - 1
            layer_out_att = True if need_attn_for_prune else output_attentions

            if idx == AGG_LAYER:
                if layer_outputs is None:
                    raise RuntimeError("FastV baseline: expected previous layer outputs before agg layer")

                seq_len_now = int(hidden_states.shape[1])
                sys_len_now = max(0, min(SYS_LENGTH, seq_len_now))
                n_img = max(0, min(int(IMAGE_TOKEN_LENGTH), seq_len_now - sys_len_now))

                target_keep = int(self.fast_v_attention_rank)
                ref_image_len = getattr(self, "fastv_keep_ref_image_len", None)
                if ref_image_len is not None and int(ref_image_len) > 0:
                    target_keep = max(1, int(round(target_keep * float(n_img) / float(ref_image_len))))

                if 0 < target_keep < n_img:
                    img_end = sys_len_now + n_img
                    # 官方 FastV：多头平均后取最后一个 token 的注意力行
                    last_layer_attention_avg = torch.mean(layer_outputs[1], dim=1)[0]
                    scores = last_layer_attention_avg[-1][sys_len_now:img_end]
                    top_attention_rank_index = scores.topk(target_keep, dim=-1).indices + sys_len_now

                    keep_indexs = torch.cat(
                        (
                            torch.arange(sys_len_now, device=device),
                            top_attention_rank_index,
                            torch.arange(img_end, seq_len_now, device=device),
                        )
                    )
                    keep_indexs = keep_indexs.sort().values
                    new_seq_length = int(keep_indexs.shape[0])
                    hidden_states = hidden_states[:, keep_indexs, :]
                    current_n_img = target_keep

                    if getattr(self, "fast_v_rope_positions_after_prune", "absolute") == "absolute":
                        position_ids = _select_positions(position_ids, keep_indexs)
                        cache_position = _select_positions(cache_position, keep_indexs)
                        self._fastv_rope_index_ub = int(position_ids.max().item()) + 1
                    else:
                        base = torch.arange(new_seq_length, device=device, dtype=torch.long)
                        position_ids = base.unsqueeze(0).expand(batch_size, -1)
                        cache_position = torch.arange(new_seq_length, device=device, dtype=torch.long)
                        self._fastv_rope_index_ub = None

                    attention_mask = _prepare_fastv_decoder_attention_mask(
                        None, batch_size, new_seq_length, hidden_states
                    )
                else:
                    current_n_img = n_img

            layer_outputs = _call_decoder_layer(
                decoder_layer,
                hidden_states,
                attention_mask,
                layer_out_att,
                past_key_value,
            )
            hidden_states = layer_outputs[0]
            vis_token_counts.append(int(current_n_img if idx >= AGG_LAYER else IMAGE_TOKEN_LENGTH))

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
                target = getattr(self, "fast_v_target_avg_tokens", None)
                print(
                    f"[FastV-baseline] Equal Tokens: {self._equal_tokens_pool / self._equal_tokens_count:.1f}"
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


def configure_llama_fastv_baseline(
    llama_inner,
    *,
    keep_tokens_avg,
    fastv_k: int = 2,
    sys_len: int = 35,
    image_len: int = 576,
    inplace: bool = True,
    rope_table_len: int = 1000,
    rope_positions_after_prune: str = "absolute",
    ref_image_len=None,
) -> None:
    """Attach FastV baseline hyper-parameters; converts the average budget to R."""
    if fastv_k <= 0:
        raise ValueError("fastv_k (agg layer) must be > 0")
    if rope_positions_after_prune not in ("relative", "absolute"):
        raise ValueError("rope_positions_after_prune must be 'relative' or 'absolute'")
    num_layers = len(llama_inner.layers)
    rank = fastv_average_keep_to_rank(keep_tokens_avg, image_len, num_layers, fastv_k)
    llama_inner.use_fast_v = True
    llama_inner.fast_v_inplace = inplace
    llama_inner.fast_v_agg_layer = int(fastv_k)
    llama_inner.fast_v_sys_length = int(sys_len)
    llama_inner.fast_v_image_token_length = int(image_len)
    llama_inner.fast_v_attention_rank = int(rank)
    llama_inner.fast_v_target_avg_tokens = float(keep_tokens_avg)
    llama_inner.fast_v_rope_positions_after_prune = rope_positions_after_prune
    if ref_image_len is None:
        llama_inner.fastv_keep_ref_image_len = None
    else:
        ref = int(ref_image_len)
        if ref <= 0:
            raise ValueError("ref_image_len must be positive when set")
        llama_inner.fastv_keep_ref_image_len = ref
    patch_llama_rotary_emb_for_fastv_baseline(llama_inner, rope_table_len=rope_table_len)
    print(
        f"[FastV-baseline] avg_budget={keep_tokens_avg} -> rank R={rank} "
        f"(K={fastv_k}, L={num_layers}, N={image_len}"
        + (f", ref_image_len={ref_image_len} ratio-scaled at runtime" if ref_image_len else "")
        + ")"
    )


def patch_llama_like_model_fastv_baseline(llama_inner, **configure_kwargs) -> None:
    """Patch an already-created Llama-compatible decoder instance (HF backbones)."""
    required = ("layers", "embed_tokens", "norm")
    missing = [name for name in required if not hasattr(llama_inner, name)]
    if missing:
        raise TypeError(
            "FastV baseline can only patch Llama-like decoder modules; "
            f"missing attributes: {', '.join(missing)}"
        )
    llama_inner.forward = types.MethodType(LlamaModelFastVBaseline.forward, llama_inner)
    configure_llama_fastv_baseline(llama_inner, **configure_kwargs)
