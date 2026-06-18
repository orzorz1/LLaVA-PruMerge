# Copyright 2023 Haotian Liu and FastV authors (PKU NLP).
# Isolated layer-wise diff scoring variant: score every layer, never prune.

from typing import List, Optional, Tuple, Union

import torch

from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel

from .fastv_diff import fastv_diff_image_scores


def _compute_layer_scores(
    attn_avg: torch.Tensor,
    sys_len: int,
    n_img: int,
    *,
    use_diff: bool,
    lambda_tt: float,
) -> torch.Tensor:
    if use_diff:
        return fastv_diff_image_scores(
            attn_avg,
            sys_len,
            n_img,
            lambda_tt=lambda_tt,
            question_row_index=-1,
        )
    img_start = int(sys_len)
    img_end = min(img_start + int(n_img), attn_avg.shape[0])
    return attn_avg[-1, img_start:img_end]


class LlamaModelFastVDiffLayerwise(LlamaModel):
    """Run full forward without pruning; record diff scores at every decoder layer."""

    def __init__(self, config):
        super().__init__(config)
        self.fast_v_sys_length = 35
        self.fast_v_image_token_length = 576
        self.use_fastv_diff = True
        self.fastv_diff_lambda_tt = 1.0
        self._layerwise_last_record = None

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
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        user_output_attentions = output_attentions

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        self._layerwise_last_record = None

        if past_key_values is not None:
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
            position_ids = position_ids.view(-1, seq_length).long()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, seq_length_with_past), dtype=torch.bool, device=inputs_embeds.device
            )
        attention_mask = self._prepare_decoder_attention_mask(
            attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
        )

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        SYS_LENGTH = int(getattr(self, "fast_v_sys_length", 35))
        IMAGE_TOKEN_LENGTH = int(getattr(self, "fast_v_image_token_length", 576))
        n_img = int(IMAGE_TOKEN_LENGTH)
        layer_records = []

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            past_key_value = past_key_values[idx] if past_key_values is not None else None

            if self.gradient_checkpointing and self.training:

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs, True, None)

                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(decoder_layer),
                    hidden_states,
                    attention_mask,
                    position_ids,
                    None,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=True,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            attn = layer_outputs[1]
            if attn is not None:
                attn_avg = torch.mean(attn, dim=1)[0]
                n_img_rt = getattr(self, "_fastv_runtime_n_image", None)
                n_img = int(n_img_rt) if n_img_rt is not None else int(IMAGE_TOKEN_LENGTH)
                max_img_span = max(0, seq_length_with_past - SYS_LENGTH)
                n_img = max(1, min(n_img, max_img_span))
                scores = _compute_layer_scores(
                    attn_avg,
                    SYS_LENGTH,
                    n_img,
                    use_diff=bool(getattr(self, "use_fastv_diff", True)),
                    lambda_tt=float(getattr(self, "fastv_diff_lambda_tt", 1.0)),
                )
                layer_records.append(
                    {
                        "layer": int(idx),
                        "scores": scores.detach().cpu().tolist(),
                    }
                )

            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        self._layerwise_last_record = {
            "sys_len": SYS_LENGTH,
            "n_image_tokens": int(n_img) if layer_records else 0,
            "num_layers": len(self.layers),
            "use_diff": bool(getattr(self, "use_fastv_diff", True)),
            "lambda_tt": float(getattr(self, "fastv_diff_lambda_tt", 1.0)),
            "layers": layer_records,
        }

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


def configure_llama_fastv_diff_layerwise(
    llama_inner,
    *,
    sys_len: int = 35,
    image_len: int = 576,
    use_fastv_diff: bool = True,
    fastv_diff_lambda_tt: float = 1.0,
) -> None:
    llama_inner.fast_v_sys_length = int(sys_len)
    llama_inner.fast_v_image_token_length = int(image_len)
    llama_inner.use_fastv_diff = bool(use_fastv_diff)
    llama_inner.fastv_diff_lambda_tt = float(fastv_diff_lambda_tt)
