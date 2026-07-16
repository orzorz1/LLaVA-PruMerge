#    Copyright 2023 Haotian Liu
#
#    Standalone builder for Video-LLaVA + FastV/diff pruning experiments
#    (SparseVLM+ video setting).  The official ``builder.py`` is unchanged.
#
#    Why not simply wrap ``videollava.model.builder.load_pretrained_model``?
#    That module unconditionally imports ``sparse_llava_llama`` ->
#    ``modeling_sparse_llama``, which is written against transformers>=4.36
#    (``transformers.cache_utils`` etc.).  The FastV/diff video experiments run
#    in the official Video-LLaVA environment (transformers==4.31.0), so this
#    file replicates the official plain-checkpoint loading path line by line
#    (tokens, both LanguageBind towers, context_len) without touching the
#    SparseVLM baseline files, then patches the inner LLaMA decoder instance
#    with ``LlamaModelFastVDiff.forward`` from the shared llava FastV+diff stack.

import torch
from transformers import AutoTokenizer, BitsAndBytesConfig

from videollava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, \
    DEFAULT_VIDEO_PATCH_TOKEN, DEFAULT_VID_START_TOKEN, DEFAULT_VID_END_TOKEN


def _patchers():
    """Import the shared FastV+diff stack lazily.

    ``llava`` and ``videollava`` both register the ``llava_llama`` model type in
    the transformers Auto* registries.  On the pinned transformers==4.31.0 this
    is harmless (``register`` only rejects built-in names), but keep the import
    inside the function so plain Video-LLaVA usage never touches it.
    """
    from llava.model.language_model.backbone_diff_common import (
        build_prune_schedule_from_layers,
        parse_prune_schedule,
    )
    from llava.model.language_model.llama_model_diff import patch_llama_like_model_fastv_diff
    from llava.model.language_model.videollava_diff import VIDEOLLAVA_DIFF_SPEC, videollava_prune_schedule

    return (
        parse_prune_schedule,
        build_prune_schedule_from_layers,
        patch_llama_like_model_fastv_diff,
        VIDEOLLAVA_DIFF_SPEC,
        videollava_prune_schedule,
    )


def load_pretrained_model_diff(
    model_path,
    model_base,
    model_name,
    load_8bit=False,
    load_4bit=False,
    device_map="auto",
    device="cuda",
    fastv_k=2,
    fastv_r=0.5,
    fastv_sys_len=35,
    fastv_image_len=2048,
    fastv_rope_table_len=4096,
    fastv_rope_positions_after_prune="absolute",
    use_fastv_diff=True,
    fastv_diff_lambda_tt=1.0,
    fastv_diff_stage2_layer_offset=2,
    fastv_diff_stage2_diversity_gamma=0.20,
    fastv_prune_layers=None,
    fastv_prune_schedule=None,
    **kwargs,
):
    """Official Video-LLaVA plain-checkpoint loading + FastV/diff decoder patch.

    Returns ``(tokenizer, model, processor, context_len)`` exactly like the
    official ``load_pretrained_model`` (``processor`` is the
    ``{'image': ..., 'video': ...}`` dict).
    """
    if "llava" not in model_name.lower() or model_base is not None or "lora" in model_name.lower():
        raise ValueError(
            "load_pretrained_model_diff only supports full (merged) Video-LLaVA "
            "checkpoints, e.g. LanguageBind/Video-LLaVA-7B. For LoRA/base-delta "
            "loading use the official videollava.model.builder."
        )

    # ---- identical to the official builder ---------------------------------
    kwargs = {"device_map": device_map, **kwargs}

    if device != "cuda":
        kwargs['device_map'] = {"": device}

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch.float16

    # Import here (not via videollava.model.builder) to avoid the SparseVLM
    # baseline files, which require transformers>=4.36.
    from videollava.model import LlavaLlamaForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model = LlavaLlamaForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)

    # ==========================================================================================================
    processor = {'image': None, 'video': None}

    mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
    mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
    if mm_use_im_patch_token:
        tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        tokenizer.add_tokens([DEFAULT_VIDEO_PATCH_TOKEN], special_tokens=True)
    if mm_use_im_start_end:
        tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        tokenizer.add_tokens([DEFAULT_VID_START_TOKEN, DEFAULT_VID_END_TOKEN], special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))

    if model.config.mm_image_tower is not None:
        image_tower = model.get_image_tower()
        if not image_tower.is_loaded:
            image_tower.load_model()
        image_tower.to(device=device, dtype=torch.float16)
        image_processor = image_tower.image_processor
        processor['image'] = image_processor

    if model.config.mm_video_tower is not None:
        video_tower = model.get_video_tower()
        if not video_tower.is_loaded:
            video_tower.load_model()
        video_tower.to(device=device, dtype=torch.float16)
        video_processor = video_tower.video_processor
        processor['video'] = video_processor
    # ==========================================================================================================

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    # ---- FastV + diff decoder patch -----------------------------------------
    (
        parse_prune_schedule,
        build_prune_schedule_from_layers,
        patch_llama_like_model_fastv_diff,
        spec,
        videollava_prune_schedule,
    ) = _patchers()

    fastv_image_len = int(fastv_image_len)
    keep_tokens = max(1, int(round(fastv_image_len * (1.0 - float(fastv_r)))))
    if fastv_prune_schedule is not None and str(fastv_prune_schedule) != "":
        schedule = parse_prune_schedule(fastv_prune_schedule)
    elif fastv_prune_layers is not None and str(fastv_prune_layers) != "":
        schedule = build_prune_schedule_from_layers(fastv_image_len, keep_tokens, fastv_prune_layers)
    else:
        schedule = videollava_prune_schedule(keep_tokens)

    decoder = model.get_model()
    patch_llama_like_model_fastv_diff(
        decoder,
        fastv_k=fastv_k,
        fastv_r=fastv_r,
        sys_len=fastv_sys_len,
        image_len=fastv_image_len,
        inplace=True,
        rope_table_len=fastv_rope_table_len,
        rope_positions_after_prune=fastv_rope_positions_after_prune,
        use_fastv_diff=use_fastv_diff,
        fastv_diff_lambda_tt=fastv_diff_lambda_tt,
        fastv_diff_stage2_layer_offset=fastv_diff_stage2_layer_offset,
        fastv_diff_stage2_diversity_gamma=fastv_diff_stage2_diversity_gamma,
        fastv_prune_schedule=schedule,
        fastv_prune_schedule_ref_image_len=None,
    )
    print(
        f"[FastV+diff] Video-LLaVA backbone={spec.model_source}, "
        f"image_len={fastv_image_len}, keep_tokens={keep_tokens}, schedule={schedule}, "
        f"k={fastv_k}, r={fastv_r}, sys_len={fastv_sys_len} (runtime span overrides per sample), "
        f"rope_table_len={fastv_rope_table_len}, rope_pos_after_prune={fastv_rope_positions_after_prune}, "
        f"use_diff={use_fastv_diff}, lambda_tt={fastv_diff_lambda_tt}, "
        f"stage2_offset={fastv_diff_stage2_layer_offset}, stage2_gamma={fastv_diff_stage2_diversity_gamma}"
    )

    return tokenizer, model, processor, context_len
