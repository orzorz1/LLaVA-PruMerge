"""MMMU evaluation entry for FastV + diff/PruMerge models."""

import argparse
import json
import os

import shortuuid
import torch
from tqdm import tqdm

from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import SeparatorStyle, conv_templates
from llava.eval.mmmu_utils import (
    build_answer_dict_from_dataset,
    load_mmmu_dataset,
    parse_multi_choice_response,
    parse_subjects,
    process_sample,
    save_json,
)
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder_diff import load_pretrained_model_diff
from llava.utils import disable_torch_init


def _llava_lm_device(model) -> torch.device:
    try:
        return model.get_model().embed_tokens.weight.device
    except Exception:
        return next(model.parameters()).device


def split_list(items, n):
    chunk_size = (len(items) + n - 1) // n
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def get_chunk(items, n, k):
    chunks = split_list(items, n)
    return chunks[k] if k < len(chunks) else []


def build_llava_prompt(text: str, has_image: bool, model_config, conv_mode: str):
    qs = text
    if has_image:
        if model_config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt(), conv


def tokenize_prompt(prompt: str, has_image: bool, tokenizer, device: torch.device):
    if has_image:
        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0)
    else:
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    return input_ids.to(device=device, non_blocking=True)


def run_model(args, samples, tokenizer, model, image_processor, model_name):
    infer_device = _llava_lm_device(model)
    infer_dtype = getattr(model, "dtype", torch.float16)
    predictions = {}

    raw_file = None
    if args.raw_answers_file:
        os.makedirs(os.path.dirname(args.raw_answers_file) or ".", exist_ok=True)
        raw_file = open(args.raw_answers_file, "w", encoding="utf-8")

    for sample in tqdm(samples):
        has_image = sample["image"] is not None
        prompt, conv = build_llava_prompt(sample["final_input_prompt"], has_image, model.config, args.conv_mode)
        input_ids = tokenize_prompt(prompt, has_image, tokenizer, infer_device)
        image_tensor = None
        if has_image:
            image_tensor = process_images([sample["image"]], image_processor, model.config)[0]
            image_tensor = image_tensor.unsqueeze(0).to(dtype=infer_dtype, device=infer_device, non_blocking=True)

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        with torch.inference_mode():
            if has_image:
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor,
                    do_sample=True if args.temperature > 0 else False,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=False,
                )
            else:
                output_ids = model.generate(
                    input_ids,
                    do_sample=True if args.temperature > 0 else False,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=False,
                )

        input_token_len = input_ids.shape[1]
        n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f"[Warning] {n_diff_input_output} output_ids are not the same as the input_ids")
        response = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()
        if response.endswith(stop_str):
            response = response[: -len(stop_str)].strip()

        if sample["question_type"] == "multiple-choice":
            pred = parse_multi_choice_response(response, sample["all_choices"], sample["index2ans"])
        else:
            pred = response
        predictions[sample["id"]] = pred

        if raw_file:
            raw_file.write(
                json.dumps(
                    {
                        "question_id": sample["id"],
                        "prompt": sample["final_input_prompt"],
                        "text": response,
                        "parsed_answer": pred,
                        "answer_id": shortuuid.uuid(),
                        "model_id": model_name + "-fastv-diff",
                        "metadata": {
                            "subject": "_".join(sample["id"].split("_")[1:-1]),
                            "question_type": sample["question_type"],
                            "num_images": sample["num_images"],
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
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            raw_file.flush()

    if raw_file:
        raw_file.close()
    return predictions


def eval_model(args):
    disable_torch_init()
    subjects = parse_subjects(args.subjects)
    dataset = load_mmmu_dataset(args.data_path, args.split, subjects, cache_dir=args.cache_dir)
    samples = [process_sample(sample, multi_image_mode=args.multi_image_mode) for sample in dataset]
    samples = get_chunk(samples, args.num_chunks, args.chunk_idx)

    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model_diff(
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

    conv_mode = args.conv_mode
    if "plain" in model_name and "finetune" not in model_name.lower() and "mmtag" not in conv_mode:
        conv_mode = conv_mode + "_mmtag"
        print(f"It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {conv_mode}.")
    args.conv_mode = conv_mode

    predictions = run_model(args, samples, tokenizer, model, image_processor, model_name)
    os.makedirs(os.path.dirname(args.answers_file) or ".", exist_ok=True)
    save_json(args.answers_file, predictions)

    if args.answer_file:
        full_answer_dict = build_answer_dict_from_dataset(dataset)
        selected_ids = set(predictions)
        answer_dict = {data_id: meta for data_id, meta in full_answer_dict.items() if data_id in selected_ids}
        save_json(args.answer_file, answer_dict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="liuhaotian/llava-v1.5-7b")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--data-path", type=str, default="MMMU/MMMU")
    parser.add_argument("--split", type=str, default="validation", choices=("dev", "validation", "test"))
    parser.add_argument("--subjects", type=str, default="ALL", help="ALL, comma-separated full names, or short names like acc,math,cs.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional Hugging Face datasets cache directory.")
    parser.add_argument("--answers-file", type=str, default="./playground/data/eval/mmmu/answers/validation/answer.json")
    parser.add_argument("--raw-answers-file", type=str, default=None, help="Optional jsonl file with raw model responses.")
    parser.add_argument("--answer-file", type=str, default=None, help="Optional file to dump answer metadata for this chunk.")
    parser.add_argument("--conv-mode", type=str, default="vicuna_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument(
        "--multi-image-mode",
        type=str,
        default="grid",
        choices=("grid", "first", "skip"),
        help="How to handle rare MMMU samples with multiple image columns for this single-image LLaVA model.",
    )
    parser.add_argument("--fastv-k", type=int, default=2)
    parser.add_argument(
        "--fastv-r",
        type=float,
        default=0.8958333333333334,
        help="Default keeps 60/576 image tokens and triggers _FASTV_PRUNE_SCHEDULES[60].",
    )
    parser.add_argument("--fastv-sys-len", type=int, default=35)
    parser.add_argument("--fastv-image-len", type=int, default=576)
    parser.add_argument("--fastv-rope-table-len", type=int, default=1000)
    parser.add_argument(
        "--fastv-rope-positions-after-prune",
        type=str,
        default="absolute",
        choices=("relative", "absolute"),
    )
    parser.add_argument("--no-fastv-diff", action="store_true")
    parser.add_argument("--fastv-diff-lambda-tt", type=float, default=1.0)
    parser.add_argument("--fastv-diff-stage2-layer-offset", type=int, default=2)
    parser.add_argument("--fastv-diff-stage2-diversity-gamma", type=float, default=0.20)
    parser.add_argument("--fastv-prune-layers", type=str, default=None, help="Optional N-stage prune layers, e.g. '2,5' or '2,5,9,13'.")
    parser.add_argument("--fastv-prune-schedule", type=str, default=None, help="Explicit N-stage schedule, e.g. '2:420,5:300' or '2:700,5:500,9:350,13:200'.")
    args = parser.parse_args()

    eval_model(args)
