"""Generic Hugging Face multimodal eval entry with FastV + diff patching.

This path is for SparseVLM+ backbones that use an ``AutoProcessor`` chat
template, such as Qwen2.5-VL or a Transformers-native converted checkpoint. It reuses
``builder_diff.load_pretrained_model_diff`` so the decoder is patched with the
same diff pruning logic as the LLaVA-1.5 path.
"""

import argparse
import json
import math
import os
import re

import shortuuid
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if not hasattr(torch, "compiler"):
    class _TorchCompilerCompat:
        @staticmethod
        def disable(fn=None, *args, **kwargs):
            if fn is None:
                return lambda inner_fn: inner_fn
            return fn

    torch.compiler = _TorchCompilerCompat()

from llava.mm_utils import get_model_name_from_path
from llava.model.builder_diff import load_pretrained_model_diff
from llava.model.language_model.backbone_diff_common import get_all_diff_backbone_specs, resolve_backbone_spec
from llava.utils import disable_torch_init


def _model_device(model) -> torch.device:
    # Prefer the vision tower device: Qwen2.5-VL's Conv3d patch embed must not
    # run in float16 on CPU ("compute_columns3d" not implemented for Half).
    for path in ("visual", "model.visual", "vision_tower"):
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok:
            try:
                return next(obj.parameters()).device
            except StopIteration:
                pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _model_dtype(model) -> torch.dtype:
    dtype = getattr(model, "dtype", None)
    if isinstance(dtype, torch.dtype):
        return dtype
    try:
        return next(model.parameters()).dtype
    except StopIteration:
        return torch.float16


def _move_inputs(inputs, device, dtype=None):
    """Move processor tensors to device; cast floating tensors to model dtype."""

    def _cast(tensor):
        if not isinstance(tensor, torch.Tensor):
            return tensor
        if dtype is not None and torch.is_floating_point(tensor):
            return tensor.to(device=device, dtype=dtype, non_blocking=device.type == "cuda")
        return tensor.to(device=device, non_blocking=device.type == "cuda")

    if hasattr(inputs, "items"):
        return {k: _cast(v) for k, v in inputs.items()}
    if hasattr(inputs, "to"):
        moved = inputs.to(device)
        if dtype is None or not hasattr(moved, "items"):
            return moved
        return {k: _cast(v) for k, v in moved.items()}
    return inputs


def _ensure_vision_on_cuda(model) -> None:
    """Keep Qwen2.5-VL visual on CUDA; CPU float16 Conv3d raises compute_columns3d."""
    visual = getattr(model, "visual", None)
    if visual is None:
        return
    try:
        visual_param = next(visual.parameters())
    except StopIteration:
        return
    if visual_param.device.type != "cpu":
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Qwen2.5-VL vision tower is on CPU, but CUDA is unavailable. "
            "CPU Conv3d does not support float16 (RuntimeError: compute_columns3d "
            "not implemented for 'Half'). Use a GPU worker, or fix CUDA_VISIBLE_DEVICES."
        )
    target = torch.device("cuda:0")
    print(f"[HF-diff][WARN] vision tower was on CPU; moving model to {target} to avoid Half Conv3d crash")
    model.to(target)


def _decode(processor, tokenizer, output_ids, prompt_len: int) -> str:
    generated = output_ids[:, prompt_len:]
    decoder = processor if hasattr(processor, "batch_decode") else tokenizer
    text = decoder.batch_decode(generated, skip_special_tokens=True)[0]
    return text.strip()


def _strip_existing_short_answer_suffix(text: str) -> str:
    suffixes = (
        "Answer the question using a single word or phrase.",
        "Answer with a single word or short phrase.",
        "Answer with the option's letter from the given choices directly.",
        "Answer with exactly one uppercase option letter from the choices. "
        "Do not output words, punctuation, explanations, or extra lines.",
    )
    out = text.strip()
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            if out.endswith(suffix):
                out = out[: -len(suffix)].rstrip()
                changed = True
    return out


def apply_prompt_style(question_text: str, style: str) -> str:
    style = (style or "default").lower()
    if style == "default":
        return question_text

    question = _strip_existing_short_answer_suffix(question_text)
    if style == "gqa_strict":
        return f"{question}\nAnswer with a short answer only."
    if style == "gqa_concise":
        return (
            f"{question}\n"
            "Answer with a single word or short phrase. For yes/no questions, answer only yes or no."
        )
    if style == "choice_strict":
        return (
            f"{question}\n"
            "Answer with exactly one uppercase option letter from the choices. "
            "Do not output words, punctuation, explanations, or extra lines."
        )
    # lmms-eval / VLMEvalKit-style MCQ suffix (preferred for MMStar).
    if style in ("choice_letter", "mmstar"):
        return f"{question}\nAnswer with the option's letter from the given choices directly."
    raise ValueError(f"Unknown prompt style: {style}")


def extract_choice_letter(text: str) -> str:
    text = str(text or "").strip()
    if not text:
        return text

    first = text.splitlines()[0].strip()
    match = re.match(r"^\s*[\(\[]?([A-Ha-h])[\)\].:\s]*", first)
    if match:
        return match.group(1).upper()

    match = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*[\(\[]?([A-Ha-h])\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()

    match = re.search(r"\b([A-Ha-h])\b", text)
    if match:
        return match.group(1).upper()
    return text


def _find_fastv_decoder(model):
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
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "layers") and hasattr(obj, "embed_tokens"):
            return obj
    return None


def _tokenizer_from_processor(processor, tokenizer):
    return getattr(processor, "tokenizer", None) or tokenizer


def _candidate_image_token_ids(model, processor, tokenizer):
    ids = []
    for obj in (getattr(model, "config", None), getattr(getattr(model, "config", None), "text_config", None)):
        if obj is None:
            continue
        for name in ("image_token_id", "image_token_index", "image_token"):
            value = getattr(obj, name, None)
            if isinstance(value, int):
                ids.append(value)

    tok = _tokenizer_from_processor(processor, tokenizer)
    if tok is not None:
        for token in (
            "<image>",
            "<|image_pad|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<im_patch>",
            "<image_patch>",
        ):
            try:
                value = tok.convert_tokens_to_ids(token)
            except Exception:
                value = None
            if isinstance(value, int) and value >= 0 and value != getattr(tok, "unk_token_id", None):
                ids.append(value)
    return sorted(set(ids))


def _infer_image_span_from_inputs(inputs, model, processor, tokenizer):
    input_ids = inputs.get("input_ids") if hasattr(inputs, "get") else getattr(inputs, "input_ids", None)
    if input_ids is None:
        return None
    ids = input_ids[0].detach().cpu()
    best = None
    for token_id in _candidate_image_token_ids(model, processor, tokenizer):
        positions = (ids == int(token_id)).nonzero(as_tuple=False).flatten()
        if positions.numel() == 0:
            continue
        start = int(positions.min().item())
        end = int(positions.max().item()) + 1
        count = int(positions.numel())
        candidate = (count, start, end)
        if best is None or candidate[0] > best[0]:
            best = candidate

    if best is None:
        return None
    count, start, end = best
    # For the single-image benchmarks used here, image tokens are expected to be
    # one contiguous span. If special separators create small gaps, the span is
    # still safer than using a hard-coded SYS_LEN.
    return start, max(count, end - start)


def _set_runtime_fastv_span(model, processor, tokenizer, inputs):
    decoder = _find_fastv_decoder(model)
    if decoder is None:
        return
    span = _infer_image_span_from_inputs(inputs, model, processor, tokenizer)
    if span is None:
        return
    image_start, image_len = span
    decoder._fastv_runtime_image_start = int(image_start)
    decoder._fastv_runtime_n_image = int(image_len)


def split_list(lst, n):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k] if k < len(chunks) else []


class JsonlImageDataset(Dataset):
    def __init__(self, questions, image_folder):
        self.questions = questions
        self.image_folder = image_folder

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        row = self.questions[idx]
        image_name = row["image"]
        if image_name.startswith("http://") or image_name.startswith("https://"):
            raise ValueError("URL images are not supported here; materialize images locally first.")
        image_path = image_name if os.path.isabs(image_name) else os.path.join(self.image_folder, image_name)
        image = Image.open(image_path).convert("RGB")
        return row, image


def _collate(batch):
    assert len(batch) == 1
    return batch[0]


def _configure_processor_pixels(processor, min_pixels=None, max_pixels=None):
    image_processor = getattr(processor, "image_processor", None)
    target = image_processor if image_processor is not None else processor
    if min_pixels is not None and hasattr(target, "min_pixels"):
        target.min_pixels = int(min_pixels)
    if max_pixels is not None and hasattr(target, "max_pixels"):
        target.max_pixels = int(max_pixels)


def _processor_pixel_kwargs(processor):
    image_processor = getattr(processor, "image_processor", None)
    target = image_processor if image_processor is not None else processor
    kwargs = {}
    for name in ("min_pixels", "max_pixels"):
        value = getattr(target, name, None)
        if value is not None:
            kwargs[name] = int(value)
    return kwargs


def _processor_has_chat_template(processor) -> bool:
    if getattr(processor, "chat_template", None):
        return True
    tokenizer = getattr(processor, "tokenizer", None)
    return bool(getattr(tokenizer, "chat_template", None))


def _processor_min_image_edge(processor) -> int:
    image_processor = getattr(processor, "image_processor", None)
    target = image_processor if image_processor is not None else processor
    patch_size = getattr(target, "patch_size", None)
    merge_size = getattr(target, "merge_size", None)
    if isinstance(patch_size, int) and isinstance(merge_size, int):
        return max(1, patch_size * merge_size + 1)
    if "qwen" in target.__class__.__name__.lower():
        return 29
    return 1


def _pad_tiny_image_for_processor(processor, image: Image.Image) -> Image.Image:
    min_edge = _processor_min_image_edge(processor)
    width, height = image.size
    if width >= min_edge and height >= min_edge:
        return image

    new_width = max(width, min_edge)
    new_height = max(height, min_edge)
    padded = Image.new("RGB", (new_width, new_height), (255, 255, 255))
    padded.paste(image, ((new_width - width) // 2, (new_height - height) // 2))
    return padded


def build_processor_inputs(
    processor,
    question_text: str,
    image: Image.Image,
    device: torch.device,
    dtype: torch.dtype = None,
):
    if not hasattr(processor, "apply_chat_template") or not _processor_has_chat_template(processor):
        raise RuntimeError(
            "The HF diff eval entry requires a real processor/tokenizer chat_template. "
            "Do not build a manual '<image> + text' prompt here; that would hide a wrong model/processor pair. "
            "For LLaVA-OneVision, use llava-hf/llava-onevision-qwen2-7b-ov-hf with this runner, "
            "or add a dedicated LLaVA-NeXT llava_qwen adapter for the original lmms-lab checkpoint."
        )

    image = _pad_tiny_image_for_processor(processor, image)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question_text},
            ],
        }
    ]

    try:
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to build multimodal inputs from the processor chat_template. "
            "This runner stops here; fix the processor/model pair."
        ) from exc
    return _move_inputs(inputs, device, dtype=dtype)


def eval_model(args):
    disable_torch_init()

    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    backbone_spec = resolve_backbone_spec(model_name, get_all_diff_backbone_specs())
    if backbone_spec is not None and backbone_spec.name == "convllava-7b":
        raise RuntimeError(
            "ConvLLaVA must use the native LLaVA diff eval entry, not the Hugging Face AutoProcessor runner. "
            "Use llava.eval.model_vqa_loader_diff or scripts/eval_diff/native_jsonl_parallel.sh."
        )
    if backbone_spec is not None and backbone_spec.name == "cambrian-1-13b":
        raise RuntimeError(
            "Cambrian-1 must use the native LLaVA-style diff eval entry, not the Hugging Face chat_template runner. "
            "Use llava.eval.model_vqa_loader_diff via scripts/eval_diff/native_jsonl_parallel.sh "
            "(cambrian.sh defaults to that runner)."
        )

    tokenizer, model, processor, _context_len = load_pretrained_model_diff(
        model_path,
        args.model_base,
        model_name,
        load_8bit=args.load_8bit,
        load_4bit=args.load_4bit,
        device_map=args.device_map,
        fastv_k=args.fastv_k,
        fastv_r=args.fastv_r,
        fastv_sys_len=args.fastv_sys_len,
        fastv_image_len=args.fastv_image_len,
        fastv_rope_table_len=args.fastv_rope_table_len,
        fastv_rope_positions_after_prune=args.fastv_rope_positions_after_prune,
        use_fastv_diff=not args.no_fastv_diff,
        fastv_diff_lambda_tt=args.fastv_diff_lambda_tt,
        fastv_diff_stage2_layer_offset=args.fastv_diff_stage2_layer_offset,
        fastv_diff_stage2_diversity_gamma=args.fastv_diff_stage2_diversity_gamma,
        fastv_prune_layers=args.fastv_prune_layers,
        fastv_prune_schedule=args.fastv_prune_schedule,
    )
    if processor is None:
        raise RuntimeError("This eval entry requires an AutoProcessor-compatible backbone.")
    _configure_processor_pixels(processor, min_pixels=args.processor_min_pixels, max_pixels=args.processor_max_pixels)

    _ensure_vision_on_cuda(model)
    device = _model_device(model)
    infer_dtype = _model_dtype(model)
    if device.type == "cpu" and infer_dtype in (torch.float16, torch.bfloat16):
        raise RuntimeError(
            f"Model is on CPU with dtype={infer_dtype}. Qwen2.5-VL visual Conv3d cannot run "
            "in Half/BF16 on CPU (compute_columns3d). Check CUDA_VISIBLE_DEVICES / NUM_GPUS "
            "so each worker sees a real GPU, or pass --device-map cuda:0."
        )
    print(f"[HF-diff] infer device={device} dtype={infer_dtype}")
    questions = [json.loads(line) for line in open(os.path.expanduser(args.question_file), "r", encoding="utf-8")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    dataset = JsonlImageDataset(questions, args.image_folder)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=_collate)

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)
    with open(answers_file, "w", encoding="utf-8") as out:
        for row, image in tqdm(loader, total=len(dataset)):
            prompt_text = apply_prompt_style(row["text"], args.prompt_style)
            inputs = build_processor_inputs(processor, prompt_text, image, device, dtype=infer_dtype)
            _set_runtime_fastv_span(model, processor, tokenizer, inputs)
            input_len = int(inputs["input_ids"].shape[-1])
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    do_sample=args.temperature > 0,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=False,
                )
            text = _decode(processor, tokenizer, output_ids, input_len)
            if args.prompt_style in ("choice_strict", "choice_letter", "mmstar"):
                text = extract_choice_letter(text)
            out.write(
                json.dumps(
                    {
                        "question_id": row["question_id"],
                        "prompt": prompt_text,
                        "text": text,
                        "answer_id": shortuuid.uuid(),
                        "model_id": model_name + "-hf-fastv-diff",
                        "metadata": {
                            "fastv_k": args.fastv_k,
                            "fastv_r": args.fastv_r,
                            "fastv_sys_len": args.fastv_sys_len,
                            "fastv_image_len": args.fastv_image_len,
                            "fastv_rope_table_len": args.fastv_rope_table_len,
                            "fastv_rope_positions_after_prune": args.fastv_rope_positions_after_prune,
                            "use_fastv_diff": not args.no_fastv_diff,
                            "fastv_diff_lambda_tt": args.fastv_diff_lambda_tt,
                            "fastv_diff_stage2_layer_offset": args.fastv_diff_stage2_layer_offset,
                            "fastv_diff_stage2_diversity_gamma": args.fastv_diff_stage2_diversity_gamma,
                            "fastv_prune_layers": args.fastv_prune_layers,
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    # Prefer a single CUDA device over "auto": accelerate auto-offload can leave
    # Qwen2.5-VL's visual on CPU, and CPU float16 Conv3d raises compute_columns3d.
    parser.add_argument("--device-map", type=str, default="cuda:0")
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--fastv-k", type=int, default=2)
    parser.add_argument("--fastv-r", type=float, default=0.5)
    parser.add_argument("--fastv-sys-len", type=int, default=35)
    parser.add_argument("--fastv-image-len", type=int, default=576)
    parser.add_argument("--fastv-rope-table-len", type=int, default=1000)
    parser.add_argument("--fastv-rope-positions-after-prune", type=str, default="absolute", choices=("relative", "absolute"))
    parser.add_argument("--no-fastv-diff", action="store_true")
    parser.add_argument("--fastv-diff-lambda-tt", type=float, default=1.0)
    parser.add_argument("--fastv-diff-stage2-layer-offset", type=int, default=2)
    parser.add_argument("--fastv-diff-stage2-diversity-gamma", type=float, default=0.20)
    parser.add_argument("--fastv-prune-layers", type=str, default=None, help="Optional N-stage prune layers, e.g. '2,5' or '2,5,9,13'.")
    parser.add_argument("--fastv-prune-schedule", type=str, default=None, help="Explicit N-stage schedule, e.g. '2:420,5:300' or '2:700,5:500,9:350,13:200'.")
    parser.add_argument("--processor-min-pixels", type=int, default=None)
    parser.add_argument("--processor-max-pixels", type=int, default=None)
    parser.add_argument(
        "--prompt-style",
        type=str,
        default="default",
        choices=("default", "gqa_concise", "gqa_strict", "choice_strict", "choice_letter", "mmstar"),
        help="Optional runtime prompt rewrite. choice_letter/mmstar use the lmms-eval MCQ suffix; "
        "choice_strict forces a single uppercase letter only.",
    )
    eval_model(parser.parse_args())
