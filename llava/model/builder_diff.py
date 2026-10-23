#    Copyright 2023 Haotian Liu
#
#    Standalone builder for FastV + diff-scoring LLaVA (see llava_llama_diff.py).
#    Original builder.py is unchanged.

import os
import json
import warnings
import shutil
import sys

# sentencepiece==0.1.99 ships protobuf stubs generated for the old runtime.
# Newer protobuf can still load them through the pure-Python implementation.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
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
    build_backbone_prune_schedule,
    build_prune_schedule_from_layers,
    parse_prune_schedule,
    get_all_diff_backbone_specs,
    resolve_backbone_spec,
)
from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN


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

    cfg = _read_local_config_dict(model_path)
    model_path_lc = str(model_path).lower()

    if backbone_spec.name == "llava-onevision-7b":
        model_type = (cfg or {}).get("model_type")
        architectures = (cfg or {}).get("architectures") or []
        original_repo_id = "lmms-lab/llava-onevision-qwen2-7b-ov"
        original_basename = "llava-onevision-qwen2-7b-ov"
        model_path_parts = model_path_lc.rstrip("/").split("/")
        path_looks_original = model_path_lc == original_repo_id or (
            bool(model_path_parts) and model_path_parts[-1] == original_basename
        )
        is_original_next = model_type in {"llava", "llava_qwen"} or (cfg is None and path_looks_original)
        if is_original_next:
            raise RuntimeError(
                "The selected LLaVA-OneVision checkpoint is the original LLaVA-NeXT llava_qwen format "
                f"(model_type={model_type!r}, architectures={architectures!r}). "
                "Loading it through the Hugging Face AutoProcessor/Transformers-native diff runner is invalid: "
                "Transformers initializes the language model, vision tower, and projector weights from scratch. "
                "Use llava-hf/llava-onevision-qwen2-7b-ov-hf for this runner, or add a dedicated LLaVA-NeXT "
                "llava_qwen diff adapter before enabling the original checkpoint."
            )

    if backbone_spec.name == "llava-1.6-34b":
        model_type = (cfg or {}).get("model_type")
        architectures = (cfg or {}).get("architectures") or []
        original_repo_id = "liuhaotian/llava-v1.6-34b"
        original_basename = "llava-v1.6-34b"
        model_path_parts = model_path_lc.rstrip("/").split("/")
        path_looks_original = model_path_lc == original_repo_id or (
            bool(model_path_parts) and model_path_parts[-1] == original_basename
        )
        is_original_next = model_type in {"llava", "llava_llama"} or (cfg is None and path_looks_original)
        if is_original_next:
            raise RuntimeError(
                "The selected LLaVA-1.6 34B checkpoint is the original liuhaotian LLaVA-NeXT format "
                f"(model_type={model_type!r}, architectures={architectures!r}). "
                "Loading it through the Hugging Face AutoProcessor/Transformers-native diff runner is invalid: "
                "Transformers would initialize the language model, vision tower, and projector from scratch. "
                "Use the Transformers-native llava-hf/llava-v1.6-34b-hf checkpoint (model_type=llava_next) "
                "for this runner."
            )


def _llava16_image_grid_pinpoints():
    """SparseVLM+ Table 3 fixes LLaVA-1.6 34B to 1176 vanilla vision tokens,
    which corresponds to restricting the AnyRes grid to a single 336x336 tile
    (576 base + 24x25 tile-with-newline).  Override with
    LLAVA16_IMAGE_GRID_PINPOINTS='[[336,672],[672,336]]', or set it to
    'default' to keep the checkpoint's dynamic grids (schedule targets are
    scaled by n_img/1176 at runtime either way)."""
    raw = os.environ.get("LLAVA16_IMAGE_GRID_PINPOINTS", "").strip()
    if raw.lower() in {"default", "keep", "off"}:
        return None
    if raw:
        import ast

        value = ast.literal_eval(raw)
        ok = (
            isinstance(value, (list, tuple))
            and len(value) > 0
            and all(
                isinstance(p, (list, tuple))
                and len(p) == 2
                and all(isinstance(x, int) and x > 0 for x in p)
                for p in value
            )
        )
        if not ok:
            raise ValueError(
                f"Invalid LLAVA16_IMAGE_GRID_PINPOINTS: {raw!r}; expected e.g. '[[336,336]]' or 'default'"
            )
        return [list(p) for p in value]
    return [[336, 336]]


def _apply_llava16_fixed_grid(model, processor):
    # transformers>=4.47 processors need patch_size / vision_feature_select_strategy
    # to expand <image> into the real token count; older llava-hf snapshots may
    # miss them in processor_config.json.
    if getattr(processor, "patch_size", None) is None:
        vision_config = getattr(model.config, "vision_config", None)
        processor.patch_size = int(getattr(vision_config, "patch_size", 14) or 14)
    if getattr(processor, "vision_feature_select_strategy", None) is None:
        processor.vision_feature_select_strategy = getattr(
            model.config, "vision_feature_select_strategy", "default"
        )

    pinpoints = _llava16_image_grid_pinpoints()
    if pinpoints is None:
        print("[LLaVA-1.6] keeping checkpoint image_grid_pinpoints (dynamic AnyRes)")
        return
    model.config.image_grid_pinpoints = pinpoints
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "image_grid_pinpoints"):
        image_processor.image_grid_pinpoints = pinpoints
    print(f"[LLaVA-1.6] image_grid_pinpoints pinned to {pinpoints} (SparseVLM+ 1176-token setting)")


def _patch_convllava_vision_tower_path(backbone_spec, config, model_path):
    if backbone_spec is None or backbone_spec.name != "convllava-7b":
        return config

    vision_tower = getattr(config, "mm_vision_tower", None)
    if not vision_tower or os.path.isdir(os.path.expanduser(str(vision_tower))):
        return config
    if "convnext" not in str(vision_tower).lower():
        return config

    model_dir = os.path.abspath(os.path.expanduser(str(model_path))) if os.path.isdir(os.path.expanduser(str(model_path))) else os.getcwd()
    candidates = []
    env_vision_tower = os.environ.get("CONVLLAVA_VISION_TOWER", "").strip()
    if env_vision_tower:
        candidates.append(env_vision_tower)
    candidates.extend((
        os.path.join(os.getcwd(), "checkpoints", "convllava-convnext-1536"),
        os.path.join(os.getcwd(), "checkpoints", "ConvLLaVA-ConvNeXt-1536"),
        os.path.join(os.getcwd(), "checkpoints", "ConvLLaVA", "ConvLLaVA-ConvNeXt-1536"),
        os.path.join(os.path.dirname(model_dir), "convllava-convnext-1536"),
        os.path.join(os.path.dirname(model_dir), "ConvLLaVA-ConvNeXt-1536"),
        os.path.join(os.path.dirname(model_dir), "ConvLLaVA", "ConvLLaVA-ConvNeXt-1536"),
    ))
    for candidate in candidates:
        candidate = os.path.abspath(os.path.expanduser(candidate))
        if os.path.isfile(os.path.join(candidate, "config.json")):
            config.mm_vision_tower = candidate
            print(f"[ConvLLaVA] using local vision tower: {candidate}")
            return config
    if os.environ.get("CONVLLAVA_ALLOW_REMOTE_VISION_TOWER", "").strip() == "1":
        return config
    searched = ", ".join(os.path.abspath(os.path.expanduser(x)) for x in candidates)
    raise RuntimeError(
        "ConvLLaVA requires the ConvNeXt vision tower locally for offline/reproducible runs. "
        f"The checkpoint config points to {vision_tower!r}, but no local config.json was found. "
        "Download ConvLLaVA/ConvLLaVA-ConvNeXt-1536 to checkpoints/convllava-convnext-1536, "
        "or set CONVLLAVA_VISION_TOWER to that local directory. "
        f"Searched: {searched}"
    )
    return config


def _hf_hub_cache_dir() -> str:
    env_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if env_cache:
        return os.path.abspath(os.path.expanduser(env_cache))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return os.path.join(os.path.abspath(os.path.expanduser(hf_home)), "hub")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def register_local_dir_in_hf_hub_cache(repo_id: str, local_dir: str, revision_hash=None) -> str:
    """Register a ``hf download --local-dir`` folder into the HF hub cache.

    Newer ``huggingface_hub`` (e.g. 1.8) only resolves offline ``revision=main``
    via ``refs/main`` -> ``snapshots/<40-hex-hash>/...``.  The hash must be a
    pure 40-char hex string, and ``refs/main`` must not contain a trailing
    newline that would break the snapshot path lookup.
    """
    local_dir = os.path.abspath(os.path.expanduser(local_dir))
    if not os.path.isdir(local_dir):
        raise FileNotFoundError(f"local HF repo dir not found: {local_dir}")

    # Stable fake commit derived from path so reruns are idempotent.
    import hashlib

    digest = hashlib.sha1(f"{repo_id}:{local_dir}".encode("utf-8")).hexdigest()
    rev = revision_hash or digest
    if len(rev) != 40 or any(ch not in "0123456789abcdef" for ch in rev):
        raise ValueError(f"revision_hash must be 40 lowercase hex chars, got {rev!r}")

    cache = _hf_hub_cache_dir()
    repo_folder = os.path.join(cache, "models--" + repo_id.replace("/", "--"))
    snap = os.path.join(repo_folder, "snapshots", rev)
    refs = os.path.join(repo_folder, "refs")
    os.makedirs(refs, exist_ok=True)
    os.makedirs(snap, exist_ok=True)

    linked = 0
    for name in os.listdir(local_dir):
        src = os.path.join(local_dir, name)
        if not os.path.isfile(src):
            continue
        dest = os.path.join(snap, name)
        if os.path.lexists(dest):
            os.remove(dest)
        os.symlink(src, dest)
        linked += 1
    if linked == 0:
        raise FileNotFoundError(f"no files to register under {local_dir}")

    # Critical: no trailing newline. huggingface_hub reads refs with f.read()
    # and does not strip, so a newline makes the snapshot path miss.
    with open(os.path.join(refs, "main"), "w", encoding="utf-8") as f:
        f.write(rev)
    print(f"[HF-cache] registered {repo_id} -> {local_dir} (rev={rev}, files={linked})")
    return snap


def _ensure_cambrian_vision_towers_cached(model_path: str) -> None:
    """Map common Cambrian vision-tower local dirs into HF hub cache for offline open_clip/transformers loads."""
    root = os.getcwd()
    model_dir = os.path.abspath(os.path.expanduser(model_path)) if os.path.isdir(os.path.expanduser(model_path)) else root
    parent = os.path.dirname(model_dir)

    # repo_id -> candidate local directories (first existing wins)
    mapping = {
        "openai/clip-vit-large-patch14-336": (
            os.environ.get("CAMBRIAN_CLIP_PATH", "").strip(),
            os.path.join(root, "checkpoints", "clip-vit-large-patch14-336"),
            os.path.join(root, "openai", "clip-vit-large-patch14-336"),
            os.path.join(parent, "clip-vit-large-patch14-336"),
        ),
        "facebook/dinov2-giant": (
            os.environ.get("CAMBRIAN_DINO_PATH", "").strip(),
            os.path.join(root, "checkpoints", "dinov2-giant"),
            os.path.join(root, "facebook", "dinov2-giant"),
            os.path.join(parent, "dinov2-giant"),
        ),
        "timm/ViT-SO400M-14-SigLIP-384": (
            os.environ.get("CAMBRIAN_SIGLIP_PATH", "").strip(),
            os.path.join(root, "checkpoints", "ViT-SO400M-14-SigLIP-384"),
            os.path.join(parent, "ViT-SO400M-14-SigLIP-384"),
        ),
        "laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup": (
            os.environ.get("CAMBRIAN_CONVNEXT_PATH", "").strip(),
            os.path.join(root, "checkpoints", "CLIP-convnext-xxlarge"),
            os.path.join(root, "checkpoints", "CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup"),
            os.path.join(parent, "CLIP-convnext-xxlarge"),
        ),
    }

    for repo_id, candidates in mapping.items():
        local = None
        for cand in candidates:
            if not cand:
                continue
            cand = os.path.abspath(os.path.expanduser(cand))
            # transformers CLIP/DINO need config.json; open_clip needs open_clip_config.json
            if os.path.isfile(os.path.join(cand, "config.json")) or os.path.isfile(
                os.path.join(cand, "open_clip_config.json")
            ):
                local = cand
                break
        if local is None:
            continue
        try:
            register_local_dir_in_hf_hub_cache(repo_id, local)
        except Exception as exc:
            print(f"[HF-cache][WARN] failed to register {repo_id} from {local}: {exc}")


def _import_cambrian_registration():
    root = os.path.abspath(os.getcwd())
    candidates = []
    extra_path = os.environ.get("CAMBRIAN_CODE_PATH", "").strip()
    if extra_path:
        candidates.append(extra_path)
    candidates.extend(
        (
            os.path.join(root, "third_party", "cambrian"),
            os.path.join(root, "external", "cambrian"),
            os.path.join(root, "..", "cambrian"),
            os.path.join(root, "..", "Cambrian"),
        )
    )
    for candidate in candidates:
        candidate = os.path.abspath(os.path.expanduser(candidate))
        if os.path.isfile(os.path.join(candidate, "cambrian", "model", "language_model", "cambrian_llama.py")):
            if candidate not in sys.path:
                sys.path.insert(0, candidate)
            break
    try:
        import cambrian.model.language_model.cambrian_llama  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Cambrian checkpoint uses model_type='cambrian_llama', which is not registered in this environment. "
            "Install the official Cambrian code in the active environment, or set CAMBRIAN_CODE_PATH to the "
            "official Cambrian repository root before running this script."
        ) from exc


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
    fastv_image_len=576,
    fastv_rope_table_len=1000,
    fastv_rope_positions_after_prune="absolute",
    use_fastv_diff=True,
    fastv_diff_lambda_tt=1.0,
    fastv_diff_stage2_layer_offset=2,
    fastv_diff_stage2_diversity_gamma=0.20,
    fastv_prune_layers=None,
    fastv_prune_schedule=None,
    **kwargs,
):
    """Same as ``load_pretrained_model_fastv`` but uses ``LlavaLlamaForCausalLMFastVDiff`` (diff token scoring)."""
    kwargs = {"device_map": device_map, **kwargs}
    backbone_spec = resolve_backbone_spec(model_name, get_all_diff_backbone_specs())
    user_fastv_image_len = fastv_image_len
    if backbone_spec is not None and int(fastv_image_len) == 576:
        fastv_image_len = int(backbone_spec.image_token_length)

    # Single-process HF eval should keep the whole Qwen2.5-VL / OneVision model on
    # one GPU. device_map="auto" can offload visual to CPU; Qwen patch_embed uses
    # Conv3d which raises "compute_columns3d not implemented for 'Half'" on CPU fp16.
    if (
        backbone_spec is not None
        and backbone_spec.name in {"qwen2.5-vl-7b", "llava-onevision-7b"}
        and kwargs.get("device_map") == "auto"
        and torch.cuda.is_available()
    ):
        kwargs["device_map"] = {"": 0}
        print("[FastV+diff] remapping device_map=auto -> {'' : 0} for HF vision Conv3d safety")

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

    if backbone_spec is not None and backbone_spec.name in {"qwen2.5-vl-7b", "llava-onevision-7b", "llava-1.6-34b"}:
        min_transformers = "4.49.0"
        if _version_lt(transformers.__version__, min_transformers):
            raise RuntimeError(
                f"{backbone_spec.name} requires transformers>={min_transformers}, "
                f"but this environment has transformers=={transformers.__version__}. "
                "Create/activate the new backbone environment, then install a pinned "
                "transformers version that still supports torch==2.0.1: "
                'pip install "transformers==4.49.0" "accelerate==0.26.1" qwen-vl-utils'
            )

    if device != "cuda":
        kwargs["device_map"] = {"": device}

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
        # Qwen2/Qwen2.5-family checkpoints (Qwen2.5-VL, LLaVA-OneVision) ship in
        # bfloat16; fp16 overflows their activations and generation degenerates
        # (NaN logits -> argmax picks token 0 == "!" for Qwen2 vocab).
        # Yi-34B (LLaVA-1.6 34B) is also a bfloat16-trained model.
        if backbone_spec is not None and backbone_spec.name in {"qwen2.5-vl-7b", "llava-onevision-7b", "llava-1.6-34b"}:
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                kwargs["torch_dtype"] = torch.bfloat16
                # torch<2.1 CUDA lacks bf16 bilinear interpolate, which OneVision's
                # pack_image_features needs; fall back through fp32 there.
                _patch_interpolate_bf16_fallback()
            else:
                print(
                    f"[FastV+diff][WARN] {backbone_spec.name} is a bfloat16 checkpoint but this GPU "
                    "lacks bf16 support; loading in float16 may degenerate outputs."
                )

    if backbone_spec is not None and use_fastv_diff:
        # FastV/diff requires attention weights. Newer HF backbones often default
        # to SDPA/flash implementations that may not return attentions.
        kwargs.setdefault("attn_implementation", "eager")

    def _build_backbone_schedule():
        keep_tokens = max(1, int(round(fastv_image_len * (1.0 - fastv_r))))
        if fastv_prune_schedule is not None:
            return parse_prune_schedule(fastv_prune_schedule), keep_tokens
        if fastv_prune_layers is not None:
            return build_prune_schedule_from_layers(fastv_image_len, keep_tokens, fastv_prune_layers), keep_tokens
        if backbone_spec is None:
            return None, keep_tokens
        return build_backbone_prune_schedule(backbone_spec, keep_tokens), keep_tokens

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

    def _external_model_class_for_backbone():
        if backbone_spec is None:
            return AutoModelForCausalLM
        def _require_transformers_class(class_name):
            model_cls = getattr(transformers, class_name, None)
            if model_cls is None:
                raise RuntimeError(
                    f"Backbone preset '{backbone_spec.name}' requires transformers.{class_name}, "
                    f"but transformers=={transformers.__version__} does not expose it. "
                    "Install the pinned SparseVLM+ backbone environment, e.g. "
                    'pip install "transformers==4.49.0" "accelerate==0.26.1" qwen-vl-utils'
                )
            return model_cls

        if backbone_spec.name == "qwen2.5-vl-7b":
            return _require_transformers_class("Qwen2_5_VLForConditionalGeneration")
        if backbone_spec.name == "llava-onevision-7b":
            return _require_transformers_class("LlavaOnevisionForConditionalGeneration")
        if backbone_spec.name == "llava-1.6-34b":
            return _require_transformers_class("LlavaNextForConditionalGeneration")
        if backbone_spec.name == "convllava-7b":
            raise RuntimeError(
                "ConvLLaVA is a native LLaVA-compatible backbone in this codebase. "
                "Do not load it through the Hugging Face AutoProcessor/AutoModel runner; "
                "use llava.eval.model_vqa_loader_diff or scripts/eval_diff/native_jsonl_parallel.sh."
            )
        if backbone_spec.name == "cambrian-1-13b":
            _import_cambrian_registration()
            return AutoModelForCausalLM
        return AutoModelForCausalLM

    def _llava_mpt_model_cls():
        from llava.model import LlavaMPTForCausalLM

        return LlavaMPTForCausalLM

    def _llava_llama_diff_model_cls():
        from llava.model.language_model.llava_llama_diff import LlavaLlamaForCausalLMFastVDiff

        return LlavaLlamaForCausalLMFastVDiff

    def _llama_diff_patchers():
        # Some recent transformers builds evaluate annotations in
        # integrations/accelerate.py before binding ``nn``.  Provide it here so
        # importing LlamaModel does not fail in those environments.
        import builtins
        import torch.nn as nn

        if not hasattr(builtins, "nn"):
            builtins.nn = nn
        from llava.model.language_model.llama_model_diff import (
            configure_llama_fastv_diff,
            patch_llama_like_model_fastv_diff,
        )

        return configure_llama_fastv_diff, patch_llama_like_model_fastv_diff

    use_native_llava_loader = ("llava" in model_name.lower() and backbone_spec is None) or (
        backbone_spec is not None and backbone_spec.name == "convllava-7b"
    )

    if use_native_llava_loader:
        if "lora" in model_name.lower() and model_base is None:
            warnings.warn(
                "There is `lora` in model name but no `model_base` is provided. If you are loading a LoRA model, please provide the `model_base` argument."
            )
        if "lora" in model_name.lower() and model_base is not None:
            model_path = os.path.abspath(os.path.expanduser(model_path))
            _local = os.path.isdir(model_path)
            if _local and os.path.isfile(os.path.join(model_path, "config.json")):
                lora_cfg_pretrained = AutoConfig.from_pretrained(model_path, local_files_only=True)
            else:
                lora_cfg_pretrained = AutoConfig.from_pretrained("liuhaotian/llava-v1.5-7b-lora")
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            print("Loading LLaVA (FastV stack) from base model...")
            model = _llava_llama_diff_model_cls().from_pretrained(
                model_base, low_cpu_mem_usage=True, config=lora_cfg_pretrained, **kwargs
            )
            token_num, tokem_dim = model.lm_head.out_features, model.lm_head.in_features
            if model.lm_head.weight.shape[0] != token_num:
                model.lm_head.weight = torch.nn.Parameter(
                    torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype)
                )
                model.model.embed_tokens.weight = torch.nn.Parameter(
                    torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype)
                )

            print("Loading additional LLaVA weights...")
            non_lora_path = os.path.join(model_path, "non_lora_trainables.bin")
            if os.path.exists(non_lora_path):
                non_lora_trainables = torch.load(non_lora_path, map_location="cpu")
            else:
                from huggingface_hub import hf_hub_download

                cache_file = hf_hub_download(
                    repo_id="liuhaotian/llava-v1.5-7b-lora", filename="non_lora_trainables.bin"
                )
                non_lora_trainables = torch.load(cache_file, map_location="cpu")
            non_lora_trainables = {
                (k[11:] if k.startswith("base_model.") else k): v for k, v in non_lora_trainables.items()
            }
            if any(k.startswith("model.model.") for k in non_lora_trainables):
                non_lora_trainables = {
                    (k[6:] if k.startswith("model.") else k): v for k, v in non_lora_trainables.items()
                }
            model.load_state_dict(non_lora_trainables, strict=False)

            from peft import PeftModel

            print("Loading LoRA weights...")
            if _local:
                import huggingface_hub.utils._validators as _hub_validators

                _orig_validate = _hub_validators.validate_repo_id

                def _allow_local_path(x):
                    if os.path.isdir(os.path.expanduser(str(x))) or (
                        isinstance(x, str) and (x.startswith("/") or os.path.exists(x))
                    ):
                        return
                    _orig_validate(x)

                _hub_validators.validate_repo_id = _allow_local_path
                try:
                    model = PeftModel.from_pretrained(model, model_path, local_files_only=True)
                finally:
                    _hub_validators.validate_repo_id = _orig_validate
            else:
                model = PeftModel.from_pretrained(model, model_path, local_files_only=False)
            print("Merging LoRA weights...")
            model = model.merge_and_unload()
            print("Model is loaded...")
        elif model_base is not None:
            print("Loading LLaVA (FastV stack) from base model...")
            if "mpt" in model_name.lower():
                if not os.path.isfile(os.path.join(model_path, "configuration_mpt.py")):
                    shutil.copyfile(
                        os.path.join(model_base, "configuration_mpt.py"),
                        os.path.join(model_path, "configuration_mpt.py"),
                    )
                tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=True)
                _local = os.path.isdir(os.path.expanduser(model_path))
                cfg_pretrained = AutoConfig.from_pretrained(
                    model_path, trust_remote_code=True, local_files_only=_local
                )
                model = _llava_mpt_model_cls().from_pretrained(
                    model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs
                )
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                _local = os.path.isdir(os.path.expanduser(model_path))
                cfg_pretrained = AutoConfig.from_pretrained(model_path, local_files_only=_local)
                cfg_pretrained = _patch_convllava_vision_tower_path(backbone_spec, cfg_pretrained, model_path)
                model = _llava_llama_diff_model_cls().from_pretrained(
                    model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs
                )

            mm_projector_weights = torch.load(os.path.join(model_path, "mm_projector.bin"), map_location="cpu")
            mm_projector_weights = {k: v.to(torch.float16) for k, v in mm_projector_weights.items()}
            model.load_state_dict(mm_projector_weights, strict=False)
        else:
            if "mpt" in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = _llava_mpt_model_cls().from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
                _local = os.path.isdir(os.path.expanduser(model_path))
                cfg_pretrained = AutoConfig.from_pretrained(model_path, local_files_only=_local)
                cfg_pretrained = _patch_convllava_vision_tower_path(backbone_spec, cfg_pretrained, model_path)
                model = _llava_llama_diff_model_cls().from_pretrained(
                    model_path, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs
                )
    else:
        _validate_external_backbone_checkpoint(backbone_spec, model_path)
        if model_base is not None:
            from peft import PeftModel

            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            model = AutoModelForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, **kwargs)
            print(f"Loading LoRA weights from {model_path}")
            model = PeftModel.from_pretrained(model, model_path)
            print("Merging weights")
            model = model.merge_and_unload()
            print("Convert to FP16...")
            model.to(torch.float16)
        else:
            if "mpt" in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = AutoModelForCausalLM.from_pretrained(
                    model_path, low_cpu_mem_usage=True, trust_remote_code=True, **kwargs
                )
            else:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_path,
                    use_fast=False,
                    trust_remote_code=backbone_spec is not None,
                )
                model_cls = _external_model_class_for_backbone()
                model = model_cls.from_pretrained(
                    model_path,
                    low_cpu_mem_usage=True,
                    trust_remote_code=backbone_spec is not None,
                    **kwargs,
                )

        if backbone_spec is not None:
            backbone_prune_schedule, keep_tokens = _build_backbone_schedule()
            decoder, decoder_path = _find_llama_like_decoder(model)
            if decoder is None:
                raise RuntimeError(
                    f"Backbone preset '{backbone_spec.name}' was selected, but no Llama-like decoder "
                    "was found on the loaded model. Use the official backbone package and expose "
                    "a decoder with layers/embed_tokens/norm, or add a new adapter file."
                )
            _, patch_llama_like_model_fastv_diff = _llama_diff_patchers()
            schedule_ref_image_len = getattr(backbone_spec, "prune_schedule_ref_image_len", None)
            patch_kwargs = dict(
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
                fastv_prune_schedule=backbone_prune_schedule,
                fastv_prune_schedule_ref_image_len=schedule_ref_image_len,
            )
            # Only OneVision uses ratio scaling today; older llama_model_diff copies
            # may not accept this kwarg yet.
            if schedule_ref_image_len is not None:
                patch_kwargs["fastv_prune_schedule_ref_image_len"] = schedule_ref_image_len
            patch_llama_like_model_fastv_diff(decoder, **patch_kwargs)
            print(
                f"[FastV+diff] external backbone preset={backbone_spec.name}, decoder={decoder_path}, "
                f"image_len={fastv_image_len}, keep_tokens={keep_tokens}, schedule={backbone_prune_schedule}"
                + (
                    f", schedule_ref_image_len={schedule_ref_image_len} (runtime ratio scale)"
                    if schedule_ref_image_len is not None
                    else ""
                )
            )
            # Final guard: vision tower must stay on CUDA for conv half/bf16.
            visual = getattr(model, "visual", None)
            if visual is None:
                visual = getattr(model, "vision_tower", None)
            if visual is None and hasattr(model, "model"):
                visual = getattr(model.model, "vision_tower", None)
            if visual is not None:
                try:
                    vdev = next(visual.parameters()).device
                except StopIteration:
                    vdev = None
                if vdev is not None and vdev.type == "cpu" and torch.cuda.is_available():
                    print("[FastV+diff][WARN] external backbone visual on CPU; moving model to cuda:0")
                    model.to(torch.device("cuda:0"))
                elif vdev is not None and vdev.type == "cpu":
                    raise RuntimeError(
                        f"Backbone '{backbone_spec.name}' visual is on CPU with no CUDA available. "
                        "CPU float16 Conv3d is unsupported (compute_columns3d / Half)."
                    )

            if backbone_spec.name == "cambrian-1-13b":
                from llava.model.language_model.llama_model_diff import patch_cambrian_generate_for_fastv

                patch_cambrian_generate_for_fastv(model)

    image_processor = None
    if backbone_spec is not None and backbone_spec.name == "cambrian-1-13b":
        # Official Cambrian is LLaVA-style with multiple vision towers, not AutoProcessor/chat_template.
        _ensure_cambrian_vision_towers_cached(model_path)
        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))

        if not hasattr(model, "get_vision_tower_aux_list"):
            raise RuntimeError(
                "Cambrian model is missing get_vision_tower_aux_list(). "
                "Ensure the official cambrian package is importable (CAMBRIAN_CODE_PATH / third_party/cambrian)."
            )
        vision_tower_aux_list = model.get_vision_tower_aux_list()
        for vision_tower_aux in vision_tower_aux_list:
            if not vision_tower_aux.is_loaded:
                vision_tower_aux.load_model()
            vision_tower_aux.to(device=device, dtype=torch.float16)
        image_processor = [vision_tower_aux.image_processor for vision_tower_aux in vision_tower_aux_list]
        print(f"[Cambrian] loaded {len(image_processor)} vision-tower image processors")
    elif backbone_spec is not None and not use_native_llava_loader:
        image_processor = transformers.AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        if backbone_spec.name == "llava-1.6-34b":
            _apply_llava16_fixed_grid(model, image_processor)

    if use_native_llava_loader:
        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))

        vision_tower = model.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        vision_tower.to(device=device, dtype=torch.float16)
        image_processor = vision_tower.image_processor

        if "mpt" not in model_name.lower():
            backbone_prune_schedule, keep_tokens = _build_backbone_schedule()
            configure_llama_fastv_diff, _ = _llama_diff_patchers()
            schedule_ref_image_len = (
                getattr(backbone_spec, "prune_schedule_ref_image_len", None) if backbone_spec is not None else None
            )
            configure_kwargs = dict(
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
                fastv_prune_schedule=backbone_prune_schedule,
                fastv_prune_schedule_ref_image_len=schedule_ref_image_len,
            )
            if schedule_ref_image_len is not None:
                configure_kwargs["fastv_prune_schedule_ref_image_len"] = schedule_ref_image_len
            configure_llama_fastv_diff(model.model, **configure_kwargs)
            print(
                f"[FastV+diff] enabled: k={fastv_k}, r={fastv_r}, sys_len={fastv_sys_len}, "
                f"image_len={fastv_image_len}, keep_tokens={max(1, int(round(fastv_image_len * (1.0 - fastv_r))))}, "
                f"rope_table_len={fastv_rope_table_len}, rope_pos_after_prune={fastv_rope_positions_after_prune}, "
                f"use_diff={use_fastv_diff}, lambda_tt={fastv_diff_lambda_tt}, "
                f"stage2_offset={fastv_diff_stage2_layer_offset}, stage2_gamma={fastv_diff_stage2_diversity_gamma}"
            )
            if backbone_spec is not None:
                print(
                    f"[FastV+diff] backbone preset={backbone_spec.name}, "
                    f"source={backbone_spec.model_source}, schedule={backbone_prune_schedule}, "
                    f"image_len_override={user_fastv_image_len}->{fastv_image_len}"
                )

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    return tokenizer, model, image_processor, context_len
