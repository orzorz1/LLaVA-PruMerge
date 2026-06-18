# Copyright 2023 Haotian Liu and FastV authors (PKU NLP).
# This file is an isolated reranking-analysis variant. It does not touch the
# original diff pruning implementation used by other experiments.

from typing import List, Optional, Tuple, Union

import torch

from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, logger

from .fastv_diff import _diverse_greedy_topk_indices, fastv_diff_image_scores


def patch_llama_rotary_emb_for_fastv(llama_inner: LlamaModel, rope_table_len: int = 1000) -> None:
    if getattr(llama_inner, "_fastv_rope_forward_patched", False):
        return
    rope_table_len = int(rope_table_len)
    for layer in llama_inner.layers:
        rope = layer.self_attn.rotary_emb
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


def _compute_stage_scores(
    attn_avg: torch.Tensor,
    sys_len: int,
    n_img: int,
    *,
    use_diff: bool,
    lambda_tt: float,
    question_row_index: int = -1,
) -> torch.Tensor:
    if use_diff:
        return fastv_diff_image_scores(
            attn_avg,
            sys_len,
            n_img,
            lambda_tt=lambda_tt,
            question_row_index=question_row_index,
        )
    qi = question_row_index % attn_avg.shape[0]
    img_start = int(sys_len)
    img_end = min(img_start + int(n_img), attn_avg.shape[0])
    return attn_avg[qi, img_start:img_end]


class LlamaModelFastVDiffRerankExp(LlamaModel):
    """Standalone analysis variant for stage-1 / stage-2 importance re-ranking."""

    def __init__(self, config):
        super().__init__(config)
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
        self._rerankexp_last_record = None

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

        use_fastv = getattr(self, "use_fast_v", False) and getattr(self, "fast_v_inplace", True)
        self._rerankexp_last_record = None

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
            )

        output_attentions = True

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

        if self.gradient_checkpointing and self.training and use_cache:
            _w = "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
            if hasattr(logger, "warning_once"):
                logger.warning_once(_w)
            else:
                logger.warning(_w)
            use_cache = False

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        SYS_LENGTH = self.fast_v_sys_length
        IMAGE_TOKEN_LENGTH = self.fast_v_image_token_length
        FINAL_ATTENTION_RANK = self.fast_v_attention_rank
        AGG_LAYER = self.fast_v_agg_layer
        stage2_offset = int(getattr(self, "fastv_diff_stage2_layer_offset", 2))
        use_two_stage = stage2_offset > 0
        STAGE2_LAYER = min(len(self.layers) - 1, AGG_LAYER + stage2_offset) if use_two_stage else AGG_LAYER
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        layer_outputs = None
        self._fastv_rope_index_ub = None
        current_n_img = None
        stage2_enabled = False
        stage1_record = None
        stage2_record = None

        def _prune_image_tokens(
            last_layer_attention_avg,
            cur_hidden_states,
            n_img,
            target_keep,
            *,
            original_local_indices: Optional[torch.Tensor] = None,
            stage_name: str,
        ):
            nonlocal position_ids
            img_end = SYS_LENGTH + n_img
            image_hidden = cur_hidden_states[0, SYS_LENGTH:img_end, :]
            scores = _compute_stage_scores(
                last_layer_attention_avg,
                SYS_LENGTH,
                n_img,
                use_diff=bool(getattr(self, "use_fastv_diff", True)),
                lambda_tt=float(getattr(self, "fastv_diff_lambda_tt", 1.0)),
                question_row_index=-1,
            )
            k = max(1, min(int(target_keep), int(n_img)))
            top_local = _diverse_greedy_topk_indices(
                scores,
                image_hidden[:n_img],
                k,
                gamma=float(getattr(self, "fastv_diff_stage2_diversity_gamma", 0.20)),
            )
            top_global = top_local + SYS_LENGTH
            top_local_sorted = top_local.sort().values

            if original_local_indices is None:
                original_local_indices = torch.arange(n_img, device=device, dtype=torch.long)
            kept_original_local = original_local_indices[top_local_sorted]

            keep_indexs = torch.cat(
                (
                    torch.arange(SYS_LENGTH, device=device),
                    top_global,
                    torch.arange(img_end, cur_hidden_states.shape[1], device=device),
                )
            ).sort().values
            new_seq_length = keep_indexs.shape[0]
            cur_hidden_states = cur_hidden_states[:, keep_indexs, :]

            pos_mode = getattr(self, "fast_v_rope_positions_after_prune", "relative")
            if pos_mode == "absolute":
                position_ids = position_ids[:, keep_indexs]
                self._fastv_rope_index_ub = int(position_ids.max().item()) + 1
            else:
                position_ids = (
                    torch.arange(new_seq_length, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
                )
                self._fastv_rope_index_ub = None

            new_attention_mask = self._prepare_decoder_attention_mask(
                None, (batch_size, new_seq_length), inputs_embeds, 0
            )
            stage_record = {
                "stage": stage_name,
                "scores": scores.detach().cpu().tolist(),
                "candidate_original_local_indices": original_local_indices.detach().cpu().tolist(),
                "selected_current_local_indices_sorted": top_local_sorted.detach().cpu().tolist(),
                "selected_original_local_indices": kept_original_local.detach().cpu().tolist(),
                "target_keep": int(k),
            }
            return cur_hidden_states, new_attention_mask, int(top_global.numel()), kept_original_local, stage_record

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
            else:
                need_attn_for_prune = idx == AGG_LAYER - 1 or (use_two_stage and stage2_enabled and idx == STAGE2_LAYER - 1)
                layer_out_att = True if need_attn_for_prune else output_attentions

                if idx < AGG_LAYER:
                    new_attention_mask = attention_mask
                elif idx == AGG_LAYER:
                    if layer_outputs is None:
                        raise RuntimeError("FastV: expected previous layer outputs before agg layer")
                    last_layer_attention_avg = torch.mean(layer_outputs[1], dim=1)[0]

                    n_img_rt = getattr(self, "_fastv_runtime_n_image", None)
                    n_img = int(n_img_rt) if n_img_rt is not None else int(IMAGE_TOKEN_LENGTH)
                    max_img_span = max(0, seq_length_with_past - SYS_LENGTH)
                    n_img = max(1, min(n_img, max_img_span))

                    if use_two_stage:
                        target_keep = max(FINAL_ATTENTION_RANK, int(round((n_img * FINAL_ATTENTION_RANK) ** 0.5)))
                        target_keep = min(target_keep, n_img)
                    else:
                        target_keep = FINAL_ATTENTION_RANK

                    if target_keep < n_img:
                        hidden_states, new_attention_mask, current_n_img, stage1_original_locals, stage1_record = (
                            _prune_image_tokens(
                                last_layer_attention_avg,
                                hidden_states,
                                n_img,
                                target_keep,
                                stage_name="stage1",
                            )
                        )
                    else:
                        current_n_img = n_img
                        stage1_original_locals = torch.arange(n_img, device=device, dtype=torch.long)
                        stage1_record = {
                            "stage": "stage1",
                            "scores": _compute_stage_scores(
                                last_layer_attention_avg,
                                SYS_LENGTH,
                                n_img,
                                use_diff=bool(getattr(self, "use_fastv_diff", True)),
                                lambda_tt=float(getattr(self, "fastv_diff_lambda_tt", 1.0)),
                                question_row_index=-1,
                            ).detach().cpu().tolist(),
                            "candidate_original_local_indices": torch.arange(n_img, device=device).cpu().tolist(),
                            "selected_current_local_indices_sorted": torch.arange(n_img, device=device).cpu().tolist(),
                            "selected_original_local_indices": torch.arange(n_img, device=device).cpu().tolist(),
                            "target_keep": int(n_img),
                        }
                        new_attention_mask = attention_mask

                    stage2_enabled = use_two_stage and current_n_img > FINAL_ATTENTION_RANK and STAGE2_LAYER > AGG_LAYER
                elif use_two_stage and stage2_enabled and idx == STAGE2_LAYER:
                    if layer_outputs is None:
                        raise RuntimeError("FastV: expected previous layer outputs before second prune layer")
                    last_layer_attention_avg = torch.mean(layer_outputs[1], dim=1)[0]
                    (
                        hidden_states,
                        new_attention_mask,
                        current_n_img,
                        stage2_final_original_locals,
                        stage2_record,
                    ) = _prune_image_tokens(
                        last_layer_attention_avg,
                        hidden_states,
                        current_n_img,
                        FINAL_ATTENTION_RANK,
                        original_local_indices=stage1_original_locals,
                        stage_name="stage2",
                    )
                    stage2_enabled = False
                    self._rerankexp_last_record = {
                        "stage1_layer": int(AGG_LAYER),
                        "stage2_layer": int(STAGE2_LAYER),
                        "final_keep": int(FINAL_ATTENTION_RANK),
                        "stage1": stage1_record,
                        "stage2": stage2_record,
                    }
                else:
                    new_attention_mask = self._prepare_decoder_attention_mask(
                        None, (batch_size, hidden_states.shape[1]), inputs_embeds, 0
                    )

                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=new_attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=layer_out_att,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)

            if layer_out_att:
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


def configure_llama_fastv_diff_rerankexp(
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
) -> None:
    if fastv_k <= 0:
        raise ValueError("fastv_k (agg layer) must be > 0")
    if rope_positions_after_prune not in ("relative", "absolute"):
        raise ValueError("rope_positions_after_prune must be 'relative' or 'absolute'")
    llama_inner.use_fast_v = True
    llama_inner.fast_v_inplace = inplace
    llama_inner.fast_v_agg_layer = fastv_k
    llama_inner.fast_v_sys_length = sys_len
    llama_inner.fast_v_image_token_length = image_len
    llama_inner.fast_v_attention_rank = max(1, int(round(image_len * (1.0 - fastv_r))))
    llama_inner.fast_v_rope_positions_after_prune = rope_positions_after_prune
    llama_inner.use_fastv_diff = bool(use_fastv_diff)
    llama_inner.fastv_diff_lambda_tt = float(fastv_diff_lambda_tt)
    llama_inner.fastv_diff_stage2_layer_offset = int(fastv_diff_stage2_layer_offset)
    llama_inner.fastv_diff_stage2_diversity_gamma = float(fastv_diff_stage2_diversity_gamma)
    patch_llama_rotary_emb_for_fastv(llama_inner, rope_table_len=rope_table_len)
