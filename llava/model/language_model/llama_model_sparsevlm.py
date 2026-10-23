# SparseVLM (v1.0, NeurIPS'24 / Gumpest/SparseVLMs) port for the backbone
# comparison. Algorithm faithfully follows the reference implementation:
#   - text raters selected once from layer-0 hidden states
#     (softmax(v @ t^T).mean(visual) > mean), modelling_sparse_llama.py:198-204
#   - at each schedule layer, visual tokens scored by that layer's post-softmax
#     attention, mean over heads and rater rows (score.py attn_postprocess_topk)
#   - top-k kept (k = min(target, v_num - 1)); pruned tokens recycled: top 30%
#     by score, density-peak clustered ~10:1, merged tokens inserted after the
#     kept visual tokens (modelling_sparse_llama.py:271-307, utils.py 179-238)
#   - position ids compacted after pruning (v1.0 behavior)
# Scaffolding (mask/RoPE/monkey-patch/decoder-layer calling) copied from
# llama_model_diff.py, which is validated on all four backbones.
#
# Budget convention: schedule targets follow the layer-averaged budget derived
# by scripts/eval_baselines/gen_baseline_schedules.py (SparseVLM+ paper
# convention; average counted from each prune layer onward).

"""LlamaModel + SparseVLM v1.0 inplace 稀疏化（文本 rater 引导 + 回收合并）。

Requires attention weights at schedule layers during prefill.
Use ``model.generate(..., use_cache=False)``.
"""

from typing import List, Optional, Tuple, Union
import inspect
import types

import torch

from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, logger


# --------------------------------------------------------------------------
# Reference helpers, copied from SparseVLMs llava/model/language_model/utils.py
# (einops rearranges replaced with unsqueeze; no behavior change).
# --------------------------------------------------------------------------

def _index_points(points, idx):
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


def sparsevlm_cluster_and_merge(x, cluster_num):
    """Density-peak clustering merge (reference cluster_and_merge, verbatim)."""
    B, N, C = x.shape

    x1 = x.unsqueeze(2)  # b l 1 r
    x2 = x.unsqueeze(1)  # b 1 l r
    distance = (x1 - x2).norm(dim=-1, p=2)
    dist_matrix = distance / (C ** 0.5)
    # get local density
    dist_nearest, _ = torch.topk(dist_matrix, k=cluster_num, dim=-1, largest=False)
    density = (-(dist_nearest ** 2).mean(dim=-1)).exp()
    # add a little noise to ensure no tokens have the same density.
    density = density + torch.rand(density.shape, device=density.device, dtype=density.dtype) * 1e-6

    # get distance indicator
    mask = density[:, None, :] > density[:, :, None]
    mask = mask.type(x.dtype)
    dist_max = dist_matrix.flatten(1).max(dim=-1)[0][:, None, None]
    dist, _ = (dist_matrix * mask + dist_max * (1 - mask)).min(dim=-1)

    # select clustering center according to score
    score = dist * density
    _, index_down = torch.topk(score, k=cluster_num, dim=-1)

    # assign tokens to the nearest center
    dist_matrix = _index_points(dist_matrix, index_down)
    idx_cluster = dist_matrix.argmin(dim=1)

    # make sure cluster center merge to itself
    idx_batch = torch.arange(B, device=x.device)[:, None].expand(B, cluster_num)
    idx_tmp = torch.arange(cluster_num, device=x.device)[None, :].expand(B, cluster_num)
    idx_cluster[idx_batch.reshape(-1), index_down.reshape(-1)] = idx_tmp.reshape(-1)

    # merge tokens (weighted average within each cluster)
    idx_batch = torch.arange(B, device=x.device)[:, None]
    idx = idx_cluster + idx_batch * cluster_num
    token_weight = x.new_ones(B, N, 1)
    all_weight = token_weight.new_zeros(B * cluster_num, 1)
    all_weight.index_add_(dim=0, index=idx.reshape(B * N), source=token_weight.reshape(B * N, 1))
    all_weight = all_weight + 1e-6
    norm_weight = token_weight / all_weight[idx]

    x_merged = x.new_zeros(B * cluster_num, C)
    source = x * norm_weight
    x_merged.index_add_(dim=0, index=idx.reshape(B * N), source=source.reshape(B * N, C).type(x.dtype))
    return x_merged.reshape(B, cluster_num, C)


def sparsevlm_select_text_raters(hidden_states, v_token_start, v_token_num):
    """Reference rater selection (modelling_sparse_llama.py:198-204).

    Returns rater indices RELATIVE to the text segment (position after the
    visual span); indices stay valid as visual tokens are pruned.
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


def sparsevlm_relation_scores(attn_weights, rater_rel_idx, v_token_start, v_token_num, text_token_start):
    """score.py attn_postprocess_topk scoring: mean over heads and rater rows."""
    attn_mean = attn_weights.mean(1)  # [B, L, L]
    rater_rows = rater_rel_idx + text_token_start
    rater_rows = rater_rows[rater_rows < attn_mean.shape[1]]
    if rater_rows.numel() == 0:
        rater_rows = torch.tensor([attn_mean.shape[1] - 1], device=attn_mean.device)
    relation = attn_mean[:, rater_rows, v_token_start:v_token_start + v_token_num]  # [B, R, v]
    return relation.mean(1)  # [B, v]


def patch_llama_rotary_emb_for_sparsevlm(llama_inner, rope_table_len: int = 1000) -> None:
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


class LlamaModelSparseVLM(LlamaModel):
    """``LlamaModel`` + SparseVLM v1.0（文本引导打分 + top-k + 回收合并）。

    v1.0 compacts position ids after pruning; merged tokens are new tokens with
    no original position, so there is no absolute-position mode here.
    """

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
                "SparseVLM inplace pruning is not compatible with use_cache=True. "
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
            rater_rel_idx = sparsevlm_select_text_raters(hidden_states, v_token_start, v_token_num)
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
                    attn_weights = layer_outputs[1]  # [B, H, L, L] post-softmax
                    relation = sparsevlm_relation_scores(
                        attn_weights, rater_rel_idx, v_token_start, v_token_num, text_token_start
                    )[0]  # [v_num]

                    # 参考实现：k = min(target, v_num - 1)
                    k_keep = max(1, min(int(target_keep), v_token_num - 1))
                    keep_vis_rel = relation.topk(k_keep, dim=-1).indices.sort().values
                    keep_mask = torch.zeros(v_token_num, dtype=torch.bool, device=device)
                    keep_mask[keep_vis_rel] = True
                    pruned_vis_rel = torch.where(~keep_mask)[0]

                    seq_len_cur = int(hidden_states.shape[1])
                    keep_seq_idx = torch.cat(
                        (
                            torch.arange(v_token_start, device=device),
                            keep_vis_rel + v_token_start,
                            torch.arange(text_token_start, seq_len_cur, device=device),
                        )
                    )

                    merged_tokens = None
                    if pruned_vis_rel.numel() > 0:
                        # Token recycling (SparseVLM 3.3): top 30% of pruned by
                        # score, density-peak clustered ~10:1, weighted-merged.
                        pruned_scores = relation[pruned_vis_rel]
                        merge_num_stage1 = int(pruned_vis_rel.shape[0] * 0.3) + 1
                        merge_stage2_idx = pruned_scores.topk(min(merge_num_stage1, pruned_scores.numel())).indices
                        merge_tokens_in = hidden_states[:, (pruned_vis_rel + v_token_start)[merge_stage2_idx], :]
                        cluster_num = int(merge_tokens_in.shape[1] / 10) + 1
                        merged_tokens = sparsevlm_cluster_and_merge(merge_tokens_in, cluster_num)

                    kept_prefix_len = v_token_start + int(keep_vis_rel.numel())
                    selected = hidden_states[:, keep_seq_idx, :]
                    if merged_tokens is not None:
                        hidden_states = torch.cat(
                            (
                                selected[:, :kept_prefix_len, :],
                                merged_tokens,
                                selected[:, kept_prefix_len:, :],
                            ),
                            dim=1,
                        )
                        v_token_num = int(keep_vis_rel.numel()) + int(merged_tokens.shape[1])
                    else:
                        hidden_states = selected
                        v_token_num = int(keep_vis_rel.numel())
                    text_token_start = v_token_start + v_token_num

                    new_seq_length = int(hidden_states.shape[1])
                    # v1.0: compact positions (merged tokens get fresh ids).
                    base = torch.arange(new_seq_length, device=device, dtype=torch.long)
                    position_ids = base.unsqueeze(0).expand(batch_size, -1)
                    cache_position = torch.arange(new_seq_length, device=device, dtype=torch.long)
                    self._fastv_rope_index_ub = None

                    attention_mask = _prepare_sparse_decoder_attention_mask(
                        None, batch_size, new_seq_length, hidden_states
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
                    f"[SparseVLM] Equal Tokens: {self._equal_tokens_pool / self._equal_tokens_count:.1f}"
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


def configure_llama_sparsevlm(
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
    """Attach SparseVLM hyper-parameters to the inner decoder."""
    if not prune_schedule:
        raise ValueError("SparseVLM requires an explicit prune schedule (layer:target pairs)")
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
    patch_llama_rotary_emb_for_sparsevlm(llama_inner, rope_table_len=rope_table_len)
    print(
        f"[SparseVLM] schedule={schedule}, sys_len={sys_len}, image_len={image_len}"
        + (f", ref_image_len={ref_image_len} (runtime ratio scale)" if ref_image_len else "")
        + (f", target_avg={target_avg_tokens}" if target_avg_tokens is not None else "")
    )


def patch_llama_like_model_sparsevlm(llama_inner, **configure_kwargs) -> None:
    """Patch an already-created Llama-compatible decoder instance (HF backbones)."""
    required = ("layers", "embed_tokens", "norm")
    missing = [name for name in required if not hasattr(llama_inner, name)]
    if missing:
        raise TypeError(
            "SparseVLM can only patch Llama-like decoder modules; "
            f"missing attributes: {', '.join(missing)}"
        )
    llama_inner.forward = types.MethodType(LlamaModelSparseVLM.forward, llama_inner)
    configure_llama_sparsevlm(llama_inner, **configure_kwargs)
