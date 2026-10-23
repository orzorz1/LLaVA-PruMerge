# VisPruner (CVPR 2025) decoder-side pruning stage for the SparseVLM+ backbone
# comparison.
#
# VisPruner is a PRE-LLM method: it selects the retained visual tokens from
# visual cues (received-attention importance + cosine diversity) at the vision
# stage. On Hugging Face backbones (Qwen2.5-VL / LLaVA-OneVision) the visual
# tokens are injected via ``masked_scatter``, which requires the feature count
# to equal the number of <image> placeholder tokens -- so we CANNOT physically
# drop tokens before the LLM without rewriting input_ids / grid_thw / M-RoPE.
#
# Instead, the vision-side files stash a boolean keep-mask over the visual span
# on the decoder (``_vispruner_keep_visual_mask``) and this module prunes those
# positions ONCE, before decoder layer 0. Every decoder layer then sees exactly
# the retained set, so the layer-AVERAGED retained token count == the retained
# count (SparseVLM+ budget convention holds trivially).
#
# The mask/RoPE/position scaffolding is copied from llama_model_fastv_baseline.py
# (validated on all four backbones). The only algorithmic difference vs FastV:
#   * prune happens before layer 0 (not layer K),
#   * the keep-set comes from the stashed visual mask (not decoder attention),
#   * no output_attentions is needed during prefill.

"""LlamaModel + VisPruner pre-LLM 剪枝（decoder 侧执行，读取视觉阶段产生的 keep mask）。

Use ``model.generate(..., use_cache=False)`` (inplace pruning is incompatible
with a pre-filled KV cache).
"""

from typing import List, Optional, Tuple, Union
import inspect
import types

import torch

from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, logger


def patch_llama_rotary_emb_for_vispruner(llama_inner, rope_table_len: int = 1000) -> None:
    """剪枝后 position_ids 可达剪枝前全长；动态抬高 RoPE 表长（同 fastv_baseline 版）。"""
    if getattr(llama_inner, "_vispruner_rope_forward_patched", False):
        return
    rope_table_len = int(rope_table_len)
    for layer in llama_inner.layers:
        self_attn = getattr(layer, "self_attn", None)
        rope = getattr(self_attn, "rotary_emb", None)
        if rope is None:
            continue
        if getattr(rope, "_vispruner_rope_forward_patched", False):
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
            dyn = getattr(__lm, "_vispruner_rope_index_ub", None)
            if dyn is not None:
                need = max(need, int(dyn))
            if kwargs.get("seq_len", None) is not None:
                kwargs = dict(kwargs)
                kwargs["seq_len"] = max(int(kwargs["seq_len"]), need)
            return __orig(*args, **kwargs)

        rope.forward = _wrapped_fwd
        rope._vispruner_rope_forward_patched = True
    llama_inner._vispruner_rope_forward_patched = True
    llama_inner.vispruner_rope_table_len = rope_table_len


class LlamaModelVisPruner(LlamaModel):
    """``LlamaModel`` + VisPruner：读取视觉阶段的 keep mask，在第 0 层前一次性剪枝。"""

    def __init__(self, config):
        for name, value in (
            ("attention_dropout", 0.0),
            ("attention_bias", False),
            ("mlp_bias", False),
        ):
            if not hasattr(config, name):
                setattr(config, name, value)
        super().__init__(config)
        self.use_vispruner = False
        self.vispruner_inplace = True
        self.vispruner_sys_length = 35
        self.vispruner_image_token_length = 576
        self.vispruner_visual_token_num = None
        self.vispruner_rope_positions_after_prune = "absolute"
        # Boolean keep-mask over the visual span, length == runtime n_image.
        # Set per-forward by the backbone vision hook / loader.
        self._vispruner_keep_visual_mask = None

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

        use_vispruner = getattr(self, "use_vispruner", False) and getattr(self, "vispruner_inplace", True)
        keep_mask = getattr(self, "_vispruner_keep_visual_mask", None)

        # Fall back to the stock path for decode steps (past_key_values set),
        # training, or when no keep-mask was produced for this forward.
        if (
            not use_vispruner
            or keep_mask is None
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
                "VisPruner inplace pruning is not compatible with use_cache=True. "
                "For correct results use model.generate(..., use_cache=False)."
            )
            if hasattr(logger, "warning_once"):
                logger.warning_once(msg)
            else:
                logger.warning(msg)

        output_attentions = user_output_attentions if user_output_attentions is not None else output_attentions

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

        def _prepare_vispruner_decoder_attention_mask(mask, cur_batch_size, cur_seq_length, cur_inputs_embeds):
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

        hidden_states = inputs_embeds

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        SYS_LENGTH = int(getattr(self, "_fastv_runtime_image_start", self.vispruner_sys_length))
        IMAGE_TOKEN_LENGTH = int(getattr(self, "_fastv_runtime_n_image", self.vispruner_image_token_length))
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        self._vispruner_rope_index_ub = None
        current_n_img = int(IMAGE_TOKEN_LENGTH)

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

        # ---- Single prune BEFORE layer 0, driven by the visual keep-mask ----
        sys_len_now = max(0, min(SYS_LENGTH, seq_length))
        n_img = max(0, min(int(IMAGE_TOKEN_LENGTH), seq_length - sys_len_now))
        img_end = sys_len_now + n_img

        keep_mask = keep_mask.to(device=device).bool().reshape(-1)
        if int(keep_mask.numel()) != int(n_img):
            raise ValueError(
                f"VisPruner keep-mask length {int(keep_mask.numel())} does not match runtime "
                f"visual span n_img={n_img} (sys_len={sys_len_now}, seq_len={seq_length}). "
                "The vision hook and the decoder image span are out of sync."
            )

        kept_visual = torch.nonzero(keep_mask, as_tuple=False).flatten() + sys_len_now
        if 0 < int(kept_visual.numel()) < n_img:
            keep_indexs = torch.cat(
                (
                    torch.arange(sys_len_now, device=device),
                    kept_visual.to(device),
                    torch.arange(img_end, seq_length, device=device),
                )
            )
            keep_indexs = keep_indexs.sort().values
            new_seq_length = int(keep_indexs.shape[0])
            hidden_states = hidden_states[:, keep_indexs, :]
            current_n_img = int(kept_visual.numel())

            if getattr(self, "vispruner_rope_positions_after_prune", "absolute") == "absolute":
                position_ids = _select_positions(position_ids, keep_indexs)
                cache_position = _select_positions(cache_position, keep_indexs)
                self._vispruner_rope_index_ub = int(position_ids.max().item()) + 1
            else:
                base = torch.arange(new_seq_length, device=device, dtype=torch.long)
                position_ids = base.unsqueeze(0).expand(batch_size, -1)
                cache_position = torch.arange(new_seq_length, device=device, dtype=torch.long)
                self._vispruner_rope_index_ub = None

            attention_mask = _prepare_vispruner_decoder_attention_mask(
                None, batch_size, new_seq_length, hidden_states
            )
            seq_length = new_seq_length
        else:
            # keep-mask keeps everything (or nothing valid): run full attention mask.
            current_n_img = n_img
            attention_mask = _prepare_vispruner_decoder_attention_mask(
                attention_mask, batch_size, seq_length, hidden_states
            )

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
            layer_out_att = output_attentions

            layer_outputs = _call_decoder_layer(
                decoder_layer,
                hidden_states,
                attention_mask,
                layer_out_att,
                past_key_value,
            )
            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)
            if layer_out_att and all_self_attns is not None:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # Equal-Tokens audit（仿 SparseVLMs）：所有层保留数相同（层前一次性剪枝）。
        num_layers = len(self.layers)
        if num_layers > 0:
            equal_tokens = float(current_n_img)
            self._equal_tokens_pool = float(getattr(self, "_equal_tokens_pool", 0.0)) + equal_tokens
            self._equal_tokens_count = int(getattr(self, "_equal_tokens_count", 0)) + 1
            if self._equal_tokens_count % 50 == 1:
                target = getattr(self, "vispruner_visual_token_num", None)
                print(
                    f"[VisPruner] Equal Tokens: {self._equal_tokens_pool / self._equal_tokens_count:.1f}"
                    + (f" (target {target})" if target is not None else "")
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


def configure_llama_vispruner(
    llama_inner,
    *,
    visual_token_num,
    sys_len: int = 35,
    image_len: int = 576,
    inplace: bool = True,
    rope_table_len: int = 1000,
    rope_positions_after_prune: str = "absolute",
) -> None:
    """Attach VisPruner runtime hyper-parameters to a Llama-like decoder."""
    if rope_positions_after_prune not in ("relative", "absolute"):
        raise ValueError("rope_positions_after_prune must be 'relative' or 'absolute'")
    llama_inner.use_vispruner = True
    llama_inner.vispruner_inplace = inplace
    llama_inner.vispruner_sys_length = int(sys_len)
    llama_inner.vispruner_image_token_length = int(image_len)
    llama_inner.vispruner_visual_token_num = None if visual_token_num is None else int(visual_token_num)
    llama_inner.vispruner_rope_positions_after_prune = rope_positions_after_prune
    patch_llama_rotary_emb_for_vispruner(llama_inner, rope_table_len=rope_table_len)
    print(
        f"[VisPruner] visual_token_num={visual_token_num} sys_len={sys_len} image_len={image_len} "
        f"rope_positions={rope_positions_after_prune}"
    )


def patch_llama_like_model_vispruner(llama_inner, **configure_kwargs) -> None:
    """Patch an already-created Llama-compatible decoder instance (HF backbones)."""
    required = ("layers", "embed_tokens", "norm")
    missing = [name for name in required if not hasattr(llama_inner, name)]
    if missing:
        raise TypeError(
            "VisPruner can only patch Llama-like decoder modules; "
            f"missing attributes: {', '.join(missing)}"
        )
    llama_inner.forward = types.MethodType(LlamaModelVisPruner.forward, llama_inner)
    configure_llama_vispruner(llama_inner, **configure_kwargs)
