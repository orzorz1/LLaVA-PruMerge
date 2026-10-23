"""Video-LLaVA video QA inference with FastV + diff (双差分) token pruning.

Byte-compatible with the official ``run_inference_video_qa.py`` protocol:
- prompt: ``''.join([DEFAULT_IMAGE_TOKEN] * 8) + '\\n' + question`` under conv
  ``llava_v1`` (identical to Video-LLaVA / Video-ChatGPT zero-shot QA);
- video preprocessing: the official LanguageBind processor (8-frame uniform
  sampling, 224 center-crop, OpenAI normalization);
- decoding: greedy (do_sample=False, temperature=0.0), same stop criterion,
  same output JSON schema ({'id', 'question', 'answer', 'pred'}).

The only inference-time differences are (a) the decoder is patched with the
FastV+diff pruning forward, and (b) ``use_cache=False`` because inplace token
pruning is incompatible with the KV cache (same as the image eval stack).

``--video_name_prefix v_`` reproduces ``run_inference_video_qa_act.py``
(ActivityNet file naming) without duplicating this file.
"""

import math
import os
import argparse
import json

import torch
from tqdm import tqdm
from videollava.conversation import conv_templates, SeparatorStyle
from videollava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX, DEFAULT_VID_START_TOKEN, DEFAULT_VID_END_TOKEN
from videollava.mm_utils import get_model_name_from_path, tokenizer_image_token, KeywordsStoppingCriteria
from videollava.model.builder_diff import load_pretrained_model_diff


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def parse_args():
    """
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser()

    # Official Video-LLaVA arguments (unchanged).
    parser.add_argument('--model_path', help='', required=True)
    parser.add_argument('--cache_dir', help='', required=True)
    parser.add_argument('--video_dir', help='Directory containing video files.', required=True)
    parser.add_argument('--gt_file_question', help='Path to the ground truth file containing question.', required=True)
    parser.add_argument('--gt_file_answers', help='Path to the ground truth file containing answers.', required=True)
    parser.add_argument('--output_dir', help='Directory to save the model results JSON.', required=True)
    parser.add_argument('--output_name', help='Name of the file for storing results JSON.', required=True)
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk_idx", type=int, default=0)
    parser.add_argument("--device", type=str, required=False, default='cuda:0')
    parser.add_argument('--model_base', help='', default=None, type=str, required=False)
    parser.add_argument("--model_max_length", type=int, required=False, default=2048)

    # ActivityNet stores files as v_{video_name}; other datasets have no prefix.
    parser.add_argument("--video_name_prefix", type=str, default="",
                        help="Filename prefix before video_name, e.g. 'v_' for ActivityNet.")
    parser.add_argument("--max_new_tokens", type=int, default=1024,
                        help="Official Video-LLaVA video QA uses 1024.")

    # FastV + diff pruning arguments (mirrors llava/eval/model_vqa_loader_diff.py).
    parser.add_argument("--fastv_k", type=int, default=2)
    parser.add_argument("--fastv_r", type=float, default=0.5)
    parser.add_argument("--fastv_sys_len", type=int, default=35,
                        help="Fallback only; the image-token span is measured per sample at runtime.")
    parser.add_argument("--fastv_image_len", type=int, default=2048,
                        help="Nominal video token count (8 frames x 256; the LanguageBind tower "
                             "actually emits 257 per frame incl. CLS -- measured at runtime).")
    parser.add_argument("--fastv_rope_table_len", type=int, default=4096)
    parser.add_argument("--fastv_rope_positions_after_prune", type=str, default="absolute",
                        choices=("relative", "absolute"))
    parser.add_argument("--no_fastv_diff", action="store_true",
                        help="Fall back to plain attention-rank scoring (FastV-style).")
    parser.add_argument("--fastv_diff_lambda_tt", type=float, default=1.0)
    parser.add_argument("--fastv_diff_stage2_layer_offset", type=int, default=2)
    parser.add_argument("--fastv_diff_stage2_diversity_gamma", type=float, default=0.20)
    parser.add_argument("--fastv_prune_layers", type=str, default=None,
                        help="Optional N-stage prune layers, e.g. '2,6,15'.")
    parser.add_argument("--fastv_prune_schedule", type=str, default=None,
                        help="Explicit N-stage schedule, e.g. '2:162,6:84,15:49'.")

    return parser.parse_args()


def get_model_output(model, video_processor, tokenizer, video, qs, args, state):
    if model.config.mm_use_im_start_end:
        qs = DEFAULT_VID_START_TOKEN + ''.join([DEFAULT_IMAGE_TOKEN]*8) + DEFAULT_VID_END_TOKEN + '\n' + qs
    else:
        qs = ''.join([DEFAULT_IMAGE_TOKEN]*8) + '\n' + qs

    conv_mode = "llava_v1"
    args.conv_mode = conv_mode

    conv = conv_templates[args.conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    video_tensor = video_processor.preprocess(video, return_tensors='pt')['pixel_values'][0].half().to(args.device)
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(args.device)

    # ---- FastV+diff runtime span -------------------------------------------------
    # The 8 <image> placeholders sit contiguously right after the system prompt;
    # each expands to tokens_per_frame visual features, so the visual block is
    # one contiguous span starting at the first placeholder position.
    image_positions = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=False).flatten()
    if image_positions.numel() == 0:
        raise RuntimeError("Prompt contains no <image> placeholder tokens.")
    if int(image_positions.max() - image_positions.min()) + 1 != int(image_positions.numel()):
        print("[FastV+diff][WARN] <image> placeholders are not contiguous; "
              "the pruned span only covers the first block.")

    if state.get("tokens_per_frame") is None:
        with torch.inference_mode():
            probe = model.encode_videos(video_tensor.unsqueeze(0))  # [1, t, n, c]
        state["tokens_per_frame"] = int(probe.shape[2])
        print(f"[FastV+diff] measured tokens_per_frame={state['tokens_per_frame']} "
              f"(frames={int(probe.shape[1])}, total={int(probe.shape[1]) * int(probe.shape[2])})")

    decoder = model.get_model()
    decoder._fastv_runtime_image_start = int(image_positions.min().item())
    decoder._fastv_runtime_n_image = int(image_positions.numel()) * state["tokens_per_frame"]
    # ------------------------------------------------------------------------------

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    keywords = [stop_str]
    stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=[video_tensor],
            do_sample=False,
            temperature=0.0,
            max_new_tokens=args.max_new_tokens,
            use_cache=False,  # FastV inplace pruning is incompatible with the KV cache
            stopping_criteria=[stopping_criteria])

    input_token_len = input_ids.shape[1]
    n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
    if n_diff_input_output > 0:
        print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
    outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
    outputs = outputs.strip()
    if outputs.endswith(stop_str):
        outputs = outputs[:-len(stop_str)]
    outputs = outputs.strip()
    return outputs


def run_inference(args):
    """
    Run zero-shot video QA inference with the FastV+diff pruned Video-LLaVA.

    Args:
        args: Command-line arguments.
    """
    # Initialize the model
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, processor, context_len = load_pretrained_model_diff(
        args.model_path, args.model_base, model_name,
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
    model = model.to(args.device)

    gt_questions = json.load(open(args.gt_file_question, "r"))
    gt_questions = get_chunk(gt_questions, args.num_chunks, args.chunk_idx)
    gt_answers = json.load(open(args.gt_file_answers, "r"))
    gt_answers = get_chunk(gt_answers, args.num_chunks, args.chunk_idx)

    answers_file = os.path.join(args.output_dir, f"{args.output_name}.json")
    os.makedirs(args.output_dir, exist_ok=True)
    ans_file = open(answers_file, "w")

    output_list = []  # List to store the output results

    video_formats = ['.mp4', '.avi', '.mov', '.mkv']
    state = {"tokens_per_frame": None}

    # Iterate over each sample in the ground truth file
    index = 0
    for sample in tqdm(gt_questions):
        video_name = sample['video_name']
        question = sample['question']
        id = sample['question_id']
        answer = gt_answers[index]['answer']
        index += 1

        sample_set = {'id': id, 'question': question, 'answer': answer}

        # Load the video file
        for fmt in video_formats:
            temp_path = os.path.join(args.video_dir, f"{args.video_name_prefix}{video_name}{fmt}")
            if os.path.exists(temp_path):
                video_path = temp_path
                # Run inference on the video and add the output to the list
                output = get_model_output(model, processor['video'], tokenizer, video_path, question, args, state)
                sample_set['pred'] = output
                output_list.append(sample_set)
                ans_file.write(json.dumps(sample_set) + "\n")
                break

    ans_file.close()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)
