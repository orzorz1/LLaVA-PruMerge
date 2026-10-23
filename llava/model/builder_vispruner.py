#    Copyright 2023 Haotian Liu
#
#    Standalone builder for VisPruner (CVPR 2025) on the SparseVLM+ HF backbones
#    (Qwen2.5-VL-7B, LLaVA-OneVision-7B). VisPruner prunes visual tokens BEFORE
#    the LLM using visual cues; this builder loads the external HF backbone,
#    patches the decoder with the VisPruner pre-LLM prune stage
#    (llama_model_vispruner) and installs the backbone-specific vision hook that
#    computes the retained-token keep-mask.
#
#    VisPruner in this comparison is HF-only. ConvLLaVA / Cambrian are native
#    LLaVA backbones and are NOT in the VisPruner matrix; this builder rejects
#    them with an actionable message.

import os
import json

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch

if not hasattr(torch, "compiler"):
    class _TorchCompilerCompat:
        @staticmethod
        def disable(fn=None, *args, **kwargs):
            if fn is None:
                return lambda inner_fn: inner_fn
            return fn

    torch.compiler = _TorchCompilerCompat()

from llava.model.language_model.backbone_diff_common import (
    get_all_diff_backbone_specs,
    resolve_backbone_spec,
)


def _patch_interpolate_bf16_fallback():
    """torch<2.1 CUDA has no bfloat16 kernel for bilinear/bicubic interpolate
    (used by LLaVA-OneVision's pack_image_features). Retry through float32 only
    when the native call raises, so supported dtypes/modes are untouched."""
    import torch.nn.functional as F

    if getattr(F.interpolate, "_bf16_fallback", False):
        return

    _orig_interpolate = F.interpolate

    def _interpolate(input, *args, **kwargs):
        try:
            return _orig_interpolate(input, *args, **kwargs)
        except (RuntimeError, NotImplementedError):
            if isinstance(input, torch.Tensor) and input.is_cuda and input.dtype == torch.bfloat16:
                return _orig_interpolate(input.float(), *args, **kwargs).to(input.dtype)
            raise

    _interpolate._bf16_fallback = True
    F.interpolate = _interpolate


def _read_local_config_dict(model_path):
    config_path = os.path.join(os.path.expanduser(str(model_path)), "config.json")
    if not os.path.isfile(config_path):
        return None
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _validate_external_backbone_checkpoint(backbone_spec, model_path):
    if backbone_spec is None:
        return
    if backbone_spec.name == "llava-onevision-7b":
        cfg = _read_local_config_dict(model_path)
        model_path_lc = str(model_path).lower()
        model_type = (cfg or {}).get("model_type")
        architectures = (cfg or {}).get("architectures") or []
        original_repo_id = "lmms-lab/llava-onevision-qwen2-7b-ov"
        original_basename = "llava-onevision-qwen2-7b-ov"
        parts = model_path_lc.rstrip("/").split("/")
        path_looks_original = model_path_lc == original_repo_id or (bool(parts) and parts[-1] == original_basename)
        is_original_next = model_type in {"llava", "llava_qwen"} or (cfg is None and path_looks_original)
        if is_original_next:
            raise RuntimeError(
                "The selected LLaVA-OneVision checkpoint is the original LLaVA-NeXT llava_qwen format "
                f"(model_type={model_type!r}, architectures={architectures!r}). "
                "VisPruner's HF vision hook targets the transformers-native "
                "LlavaOnevisionForConditionalGeneration; use llava-hf/llava-onevision-qwen2-7b-ov-hf."
            )


def _version_lt(version, minimum):
    def _parts(value):
        nums = []
        for part in str(value).split("."):
            digits = ""
            for ch in part:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            nums.append(int(digits or 0))
        return tuple(nums)

    left = _parts(version)
    right = _parts(minimum)
    size = max(len(left), len(right))
    left = left + (0,) * (size - len(left))
    right = right + (0,) * (size - len(right))
    return left < right


def _find_llama_like_decoder(root_model):
    candidates = (
        "model",
        "language_model.model",
        "language_model",
        "model.language_model.model",
        "model.language_model",
        "llm.model",
        "llm",
    )
    for path in candidates:
        obj = root_model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "layers") and hasattr(obj, "embed_tokens") and hasattr(obj, "norm"):
            return obj, path
    return None, None


def load_pretrained_model_vispruner(
    model_path,
    model_base,
    model_name,
    load_8bit=False,
    load_4bit=False,
    device_map="auto",
    device="cuda",
    visual_token_num=None,
    important_ratio=0.5,
    fastv_sys_len=35,
    fastv_image_len=576,
    fastv_rope_table_len=1000,
    fastv_rope_positions_after_prune="absolute",
    **kwargs,
):
    """Load a HF backbone and install the VisPruner pre-LLM pruning stage."""
    if visual_token_num is None:
        raise ValueError("VisPruner requires visual_token_num (retained visual token budget); got None.")

    backbone_spec = resolve_backbone_spec(model_name, get_all_diff_backbone_specs())
    if backbone_spec is None:
        raise RuntimeError(
            "VisPruner in this comparison only supports the HF backbones "
            "qwen2.5-vl-7b and llava-onevision-7b. No backbone preset matched "
            f"model_name={model_name!r}."
        )
    if backbone_spec.name not in {"qwen2.5-vl-7b", "llava-onevision-7b"}:
        raise RuntimeError(
            f"VisPruner is not part of the {backbone_spec.name} matrix. "
            "It applies to Qwen2.5-VL and LLaVA-OneVision only (see the method x backbone plan)."
        )

    user_fastv_image_len = fastv_image_len
    if int(fastv_image_len) == 576:
        fastv_image_len = int(backbone_spec.image_token_length)

    kwargs = {"device_map": device_map, **kwargs}
    if kwargs.get("device_map") == "auto" and torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
        print("[VisPruner] remapping device_map=auto -> {'' : 0} for HF vision Conv3d safety")
    if device != "cuda":
        kwargs["device_map"] = {"": device}

    min_transformers = "4.49.0"
    if _version_lt(transformers.__version__, min_transformers):
        raise RuntimeError(
            f"{backbone_spec.name} requires transformers>={min_transformers}, "
            f"but this environment has transformers=={transformers.__version__}. "
            'Install the pinned backbone env: pip install "transformers==4.49.0" '
            '"accelerate==0.26.1" qwen-vl-utils'
        )

    if load_8bit:
        kwargs["load_in_8bit"] = True
    elif load_4bit:
        kwargs["load_in_4bit"] = True
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = torch.float16
        # Qwen2-family checkpoints ship bf16; fp16 overflows their activations.
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            kwargs["torch_dtype"] = torch.bfloat16
            _patch_interpolate_bf16_fallback()
        else:
            print(
                f"[VisPruner][WARN] {backbone_spec.name} is a bfloat16 checkpoint but this GPU "
                "lacks bf16 support; loading in float16 may degenerate outputs."
            )

    # VisPruner's OneVision hook reads SigLIP attentions (output_attentions=True);
    # eager guarantees they are returned. The Qwen hook recomputes attention
    # manually, so it is independent of the block attn implementation, but eager
    # keeps the whole stack consistent.
    kwargs.setdefault("attn_implementation", "eager")

    _validate_external_backbone_checkpoint(backbone_spec, model_path)

    def _external_model_class():
        def _require(class_name):
            model_cls = getattr(transformers, class_name, None)
            if model_cls is None:
                raise RuntimeError(
                    f"Backbone preset '{backbone_spec.name}' requires transformers.{class_name}, "
                    f"but transformers=={transformers.__version__} does not expose it."
                )
            return model_cls

        if backbone_spec.name == "qwen2.5-vl-7b":
            return _require("Qwen2_5_VLForConditionalGeneration")
        return _require("LlavaOnevisionForConditionalGeneration")

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
    model_cls = _external_model_class()
    model = model_cls.from_pretrained(
        model_path, low_cpu_mem_usage=True, trust_remote_code=True, **kwargs
    )

    decoder, decoder_path = _find_llama_like_decoder(model)
    if decoder is None:
        raise RuntimeError(
            f"Backbone preset '{backbone_spec.name}' was selected, but no Llama-like decoder "
            "was found on the loaded model."
        )

    # 1) Patch the decoder with the VisPruner pre-LLM prune stage.
    import builtins
    import torch.nn as nn

    if not hasattr(builtins, "nn"):
        builtins.nn = nn
    from llava.model.language_model.llama_model_vispruner import patch_llama_like_model_vispruner

    patch_llama_like_model_vispruner(
        decoder,
        visual_token_num=visual_token_num,
        sys_len=fastv_sys_len,
        image_len=fastv_image_len,
        inplace=True,
        rope_table_len=fastv_rope_table_len,
        rope_positions_after_prune=fastv_rope_positions_after_prune,
    )

    # 2) Install the backbone-specific vision hook that computes the keep-mask.
    ref_image_len = getattr(backbone_spec, "prune_schedule_ref_image_len", None)
    if backbone_spec.name == "llava-onevision-7b":
        from llava.model.language_model.vispruner_llava_onevision import install_vispruner_llava_onevision

        install_vispruner_llava_onevision(
            model,
            visual_token_num=visual_token_num,
            important_ratio=important_ratio,
            ref_image_len=ref_image_len if ref_image_len is not None else 729,
        )
    else:
        from llava.model.language_model.vispruner_qwen25_vl import install_vispruner_qwen25_vl

        install_vispruner_qwen25_vl(
            model,
            visual_token_num=visual_token_num,
            important_ratio=important_ratio,
            ref_image_len=ref_image_len,  # None -> fixed budget (Qwen convention)
        )

    print(
        f"[VisPruner] backbone={backbone_spec.name}, decoder={decoder_path}, "
        f"image_len={user_fastv_image_len}->{fastv_image_len}, visual_token_num={visual_token_num}, "
        f"important_ratio={important_ratio}"
    )

    # Vision tower must stay on CUDA for Conv3d half/bf16.
    visual = getattr(model, "visual", None)
    if visual is not None:
        try:
            vdev = next(visual.parameters()).device
        except StopIteration:
            vdev = None
        if vdev is not None and vdev.type == "cpu" and torch.cuda.is_available():
            print("[VisPruner][WARN] external backbone visual on CPU; moving model to cuda:0")
            model.to(torch.device("cuda:0"))
        elif vdev is not None and vdev.type == "cpu":
            raise RuntimeError(
                f"Backbone '{backbone_spec.name}' visual is on CPU with no CUDA available. "
                "CPU float16 Conv3d is unsupported (compute_columns3d / Half)."
            )

    image_processor = transformers.AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    return tokenizer, model, image_processor, context_len
