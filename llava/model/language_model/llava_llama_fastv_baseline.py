#    Copyright 2023 Haotian Liu
#
#    FastV baseline 版 LLaVA（独立副本）。配合 llava.model.builder_fastv_baseline.load_pretrained_model_fastv_baseline

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from transformers.modeling_outputs import CausalLMOutputWithPast

from llava.constants import IMAGE_TOKEN_INDEX
from ..llava_arch import LlavaMetaModel, LlavaMetaForCausalLM
from .llama_model_fastv_baseline import LlamaModelFastVBaseline
from .llava_llama import LlavaConfig


class LlavaLlamaModelFastVBaseline(LlavaMetaModel, LlamaModelFastVBaseline):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaLlamaModelFastVBaseline, self).__init__(config)


class LlavaLlamaForCausalLMFastVBaseline(LlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = LlavaLlamaModelFastVBaseline(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.post_init()

    def get_model(self):
        return self.model

    def _record_fastv_image_start(self, input_ids):
        if input_ids is None:
            return
        image_positions = torch.where(input_ids[0] == IMAGE_TOKEN_INDEX)[0]
        if image_positions.numel() > 0:
            self.model._fastv_runtime_image_start = int(image_positions[0].item())

    def encode_images(self, images):
        """Track how many visual tokens were inserted (PruMerge may output << 576)."""
        image_features = LlavaMetaForCausalLM.encode_images(self, images)
        if isinstance(image_features, torch.Tensor):
            if image_features.dim() == 3:
                self.model._fastv_runtime_n_image = int(image_features.shape[1])
            elif image_features.dim() == 2:
                self.model._fastv_runtime_n_image = int(image_features.shape[0])
        return image_features

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            self._record_fastv_image_start(input_ids)
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
            )

        forward_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )
        if cache_position is not None:
            forward_kwargs["cache_position"] = cache_position
        return super().forward(**forward_kwargs)

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        _inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            _inputs["images"] = images
        return _inputs
