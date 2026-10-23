"""VQA eval loader：FastV inplace + 双差分打分（见 llava.model.builder_diff）。

FastV inplace 要求 ``generate(..., use_cache=False)``。
"""

import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import SeparatorStyle, conv_templates
from llava.model.builder_diff import load_pretrained_model_diff
from llava.utils import disable_torch_init
from llava.mm_utils import KeywordsStoppingCriteria, tokenizer_image_token, process_images, get_model_name_from_path
from torch.utils.data import Dataset, DataLoader

from PIL import Image
import math


def _decode_vqa_output(tokenizer, input_ids, output_ids, *, embeds_generate: bool = False) -> str:
    """Decode generate() outputs.

    Cambrian (and similar) ``generate`` may return only newly generated token ids,
    or ``input_ids + generated`` (LLaVA-style). Never decode raw ``input_ids`` that
    still contain ``IMAGE_TOKEN_INDEX`` (-200); sentencepiece will raise IndexError.
    """
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
    if vocab_size <= 0:
        vocab_size = len(tokenizer)

    def _safe_decode(token_ids: torch.Tensor) -> str:
        ids = token_ids.detach().to(dtype=torch.long, device="cpu").clone()
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        # Drop negative placeholders (e.g. IMAGE_TOKEN_INDEX=-200) and OOV ids.
        invalid = (ids < 0) | (ids >= vocab_size)
        if invalid.any():
            pad_id = tokenizer.pad_token_id
            if pad_id is None:
                pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
            ids = ids.masked_fill(invalid, int(pad_id))
        return tokenizer.batch_decode(ids, skip_special_tokens=True)[0]

    if embeds_generate or output_ids.shape[1] <= input_ids.shape[1]:
        # Only-new-tokens path, or empty generation: decode whatever was returned,
        # but sanitize invalid ids first.
        text = _safe_decode(output_ids)
    else:
        input_token_len = input_ids.shape[1]
        text = _safe_decode(output_ids[:, input_token_len:])
        # Do NOT fall back to decoding the full sequence: prompt may contain
        # IMAGE_TOKEN_INDEX and crash sentencepiece.
    return text.strip()


def _llava_lm_device(model) -> torch.device:
    """与语言模型 embed 同卡，避免 device_map 多卡时 input 仍在 cuda:0 导致后续 CUBLAS/隐性 OOM。"""
    try:
        return model.get_model().embed_tokens.weight.device
    except Exception:
        return next(model.parameters()).device


def _is_cambrian_multi_tower_processor(image_processor) -> bool:
    return isinstance(image_processor, (list, tuple))


def _process_cambrian_images(images, image_processor, model_config, device: torch.device):
    """Cambrian official multi-tower preprocessing (list of processors)."""
    from cambrian.mm_utils import process_images as cambrian_process_images

    image_tensors = cambrian_process_images(images, image_processor, model_config)
    moved = []
    for tensor in image_tensors:
        if tensor.device != device:
            tensor = tensor.to(device=device, non_blocking=True)
        moved.append(tensor)
    return moved


def build_textvqa_prompt(line, model_config, conv_mode: str) -> str:
    """与 CustomDataset 一致：从 jsonl 的一行构造多模态对话 prompt。"""
    qs = line["text"]
    if model_config.mm_use_im_start_end:
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def build_stop_criteria(conv_mode: str, tokenizer, input_ids):
    conv = conv_templates[conv_mode].copy()
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    return stop_str, KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)


def strip_stop_str(text: str, stop_str: str) -> str:
    text = text.strip()
    if stop_str and text.endswith(stop_str):
        text = text[: -len(stop_str)].strip()
    return text


def fastv_debug_metadata(model, input_ids, output_ids):
    decoder = model.get_model() if hasattr(model, "get_model") else model
    return {
        "fastv_runtime_image_start": getattr(decoder, "_fastv_runtime_image_start", None),
        "fastv_cambrian_visual_token_len": getattr(decoder, "_fastv_cambrian_visual_token_len", None),
        "fastv_cambrian_patch_candidate_count": getattr(decoder, "_fastv_cambrian_patch_candidate_count", None),
        "fastv_cambrian_aux_visual_token_count": getattr(decoder, "_fastv_cambrian_aux_visual_token_count", None),
        "fastv_last_prunable_visual_tokens": getattr(decoder, "_fastv_last_prunable_visual_tokens", None),
        "fastv_last_kept_patch_tokens": getattr(decoder, "_fastv_last_kept_patch_tokens", None),
        "fastv_last_kept_aux_visual_tokens": getattr(decoder, "_fastv_last_kept_aux_visual_tokens", None),
        "cambrian_config_image_position": getattr(getattr(model, "config", None), "image_position", None),
        "cambrian_config_image_token_len": getattr(getattr(model, "config", None), "image_token_len", None),
        "input_token_len": int(input_ids.shape[1]),
        "output_token_len": int(output_ids.shape[1]),
        "generated_token_len": int(max(0, output_ids.shape[1] - input_ids.shape[1])),
    }


def split_list(lst, n):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


class CustomDataset(Dataset):
    def __init__(self, questions, image_folder, tokenizer, image_processor, model_config, conv_mode):
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config
        self.conv_mode = conv_mode

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        prompt = build_textvqa_prompt(line, self.model_config, self.conv_mode)

        image = Image.open(os.path.join(self.image_folder, image_file)).convert("RGB")

        image_tensor = process_images([image], self.image_processor, self.model_config)[0]

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")

        return input_ids, image_tensor

    def __len__(self):
        return len(self.questions)


def create_data_loader(
    questions,
    image_folder,
    tokenizer,
    image_processor,
    model_config,
    conv_mode,
    batch_size=1,
    num_workers=0,
):
    assert batch_size == 1, "batch_size must be 1"
    dataset = CustomDataset(questions, image_folder, tokenizer, image_processor, model_config, conv_mode)
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    return data_loader


def eval_model(args):
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model_diff(
        model_path,
        args.model_base,
        model_name,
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
    infer_device = _llava_lm_device(model)
    infer_dtype = getattr(model, "dtype", torch.float16)

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)
    ans_file = open(answers_file, "w")

    conv_mode = args.conv_mode
    if "plain" in model_name and "finetune" not in model_name.lower() and "mmtag" not in conv_mode:
        conv_mode = conv_mode + "_mmtag"
        print(f"It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {conv_mode}.")

    use_cambrian = _is_cambrian_multi_tower_processor(image_processor)
    if use_cambrian:
        print(f"[Cambrian] multi-tower eval path with {len(image_processor)} processors, conv_mode={conv_mode}")
        for line in tqdm(questions, total=len(questions)):
            idx = line["question_id"]
            cur_prompt = line["text"]
            prompt = build_textvqa_prompt(line, model.config, conv_mode)
            image = Image.open(os.path.join(args.image_folder, line["image"])).convert("RGB")
            image_tensor = _process_cambrian_images([image], image_processor, model.config, infer_device)
            input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
            input_ids = input_ids.unsqueeze(0).to(device=infer_device, non_blocking=True)
            stop_str, stopping_criteria = build_stop_criteria(conv_mode, tokenizer, input_ids)

            with torch.inference_mode():
                if hasattr(model, "generation_config") and model.generation_config is not None:
                    model.generation_config.use_cache = False
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor,
                    image_sizes=[image.size],
                    do_sample=True if args.temperature > 0 else False,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    max_new_tokens=args.max_new_tokens,
                    stopping_criteria=[stopping_criteria],
                    use_cache=False,
                )

            # After FastV Cambrian generate patch, output_ids includes the prompt
            # (LLaVA-style). Auto-detect still handles the old embeds-only path.
            outputs = _decode_vqa_output(tokenizer, input_ids, output_ids, embeds_generate=False)
            outputs = strip_stop_str(outputs, stop_str)

            ans_id = shortuuid.uuid()
            ans_file.write(
                json.dumps(
                    {
                        "question_id": idx,
                        "prompt": cur_prompt,
                        "text": outputs,
                        "answer_id": ans_id,
                        "model_id": model_name + "-fastv-diff",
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
                            **fastv_debug_metadata(model, input_ids, output_ids),
                        },
                    }
                )
                + "\n"
            )
        ans_file.close()
        return

    data_loader = create_data_loader(
        questions,
        args.image_folder,
        tokenizer,
        image_processor,
        model.config,
        conv_mode,
        num_workers=args.num_workers,
    )

    for (input_ids, image_tensor), line in tqdm(zip(data_loader, questions), total=len(questions)):
        idx = line["question_id"]
        cur_prompt = line["text"]

        input_ids = input_ids.to(device=infer_device, non_blocking=True)
        stop_str, stopping_criteria = build_stop_criteria(conv_mode, tokenizer, input_ids)

        with torch.inference_mode():
            if hasattr(model, "generation_config") and model.generation_config is not None:
                model.generation_config.use_cache = False
            output_ids = model.generate(
                input_ids,
                images=image_tensor.to(dtype=infer_dtype, device=infer_device, non_blocking=True),
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                stopping_criteria=[stopping_criteria],
                use_cache=False,
            )

        input_token_len = input_ids.shape[1]
        n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f"[Warning] {n_diff_input_output} output_ids are not the same as the input_ids")
        outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = strip_stop_str(outputs, stop_str)

        ans_id = shortuuid.uuid()
        ans_file.write(
            json.dumps(
                {
                    "question_id": idx,
                    "prompt": cur_prompt,
                    "text": outputs,
                    "answer_id": ans_id,
                    "model_id": model_name + "-fastv-diff",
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
                        **fastv_debug_metadata(model, input_ids, output_ids),
                    },
                }
            )
            + "\n"
        )
    ans_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker 数。多进程 + CUDA 易触发不稳定/显存异常，默认 0。",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--fastv-k", type=int, default=2, help="Prune after this layer index (FastV K).")
    parser.add_argument("--fastv-r", type=float, default=0.5, help="Fraction of image tokens to drop (FastV R).")
    parser.add_argument(
        "--fastv-sys-len",
        type=int,
        default=35,
        help="Number of text tokens before the image token block (tune to match your conv template).",
    )
    parser.add_argument("--fastv-image-len", type=int, default=576, help="Number of image tokens (336/14)^2 for CLIP-L/14-336.")
    parser.add_argument(
        "--fastv-rope-table-len",
        type=int,
        default=1000,
        help="RoPE cos/sin 下限（absolute 模式下更重要）；relative 模式下主要作剪枝前半段的下限。",
    )
    parser.add_argument(
        "--fastv-rope-positions-after-prune",
        type=str,
        default="absolute",
        choices=("relative", "absolute"),
        help="剪枝后 RoPE 的 position_ids：absolute=SparseVLM v2.0 keep_indexs（默认）；relative=0..L'-1。",
    )
    parser.add_argument(
        "--no-fastv-diff",
        action="store_true",
        help="关闭双差分打分，退回「最后一 token → 图像」原始 FastV 注意力排名。",
    )
    parser.add_argument(
        "--fastv-diff-lambda-tt",
        type=float,
        default=1.0,
        help="图像内部 token-token 项 c 的权重；s = lambda_tt * c + r（question→图像项 r 权重为 1）。",
    )
    parser.add_argument(
        "--fastv-diff-stage2-layer-offset",
        type=int,
        default=2,
        help="第二阶段相对第一阶段的层偏移；stage2_layer = fastv_k + offset。若为 0，则关闭第二阶段，直接单阶段压到最终保留数。",
    )
    parser.add_argument(
        "--fastv-diff-stage2-diversity-gamma",
        type=float,
        default=0.20,
        help="diversity-aware greedy 的去重惩罚强度；当前第一、第二阶段共用。",
    )
    parser.add_argument(
        "--fastv-prune-layers",
        type=str,
        default=None,
        help="可选 N 阶段剪枝层覆盖，例如 '2,5' 或 '2,5,9,13'。若不设置，则使用模型 preset 或默认 FastV schedule。",
    )
    parser.add_argument("--fastv-prune-schedule", type=str, default=None, help="显式 N 阶段 schedule，例如 '2:420,5:300' 或 '2:700,5:500,9:350,13:200'。")
    args = parser.parse_args()

    eval_model(args)
