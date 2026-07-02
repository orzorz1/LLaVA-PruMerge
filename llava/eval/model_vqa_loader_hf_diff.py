"""Generic Hugging Face multimodal eval entry with FastV + diff patching.

This path is for SparseVLM+ backbones that use an ``AutoProcessor`` chat
template, such as Qwen2.5-VL and HF-packaged LLaVA-OneVision.  It reuses
``builder_diff.load_pretrained_model_diff`` so the decoder is patched with the
same diff pruning logic as the LLaVA-1.5 path.
"""

import argparse
import json
import math
import os

import shortuuid
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from llava.mm_utils import get_model_name_from_path
from llava.model.builder_diff import load_pretrained_model_diff
from llava.utils import disable_torch_init


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _move_inputs(inputs, device):
    if hasattr(inputs, "to"):
        return inputs.to(device)
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}


def _decode(processor, tokenizer, output_ids, prompt_len: int) -> str:
    generated = output_ids[:, prompt_len:]
    decoder = processor if hasattr(processor, "batch_decode") else tokenizer
    text = decoder.batch_decode(generated, skip_special_tokens=True)[0]
    return text.strip()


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


def build_processor_inputs(processor, question_text: str, image: Image.Image, device: torch.device):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question_text},
            ],
        }
    ]

    if hasattr(processor, "apply_chat_template"):
        try:
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            return _move_inputs(inputs, device)
        except Exception:
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
            return _move_inputs(inputs, device)

    inputs = processor(text=[question_text], images=[image], padding=True, return_tensors="pt")
    return _move_inputs(inputs, device)


def eval_model(args):
    disable_torch_init()

    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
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
    )
    if processor is None:
        raise RuntimeError("This eval entry requires an AutoProcessor-compatible backbone.")

    device = _model_device(model)
    questions = [json.loads(line) for line in open(os.path.expanduser(args.question_file), "r", encoding="utf-8")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    dataset = JsonlImageDataset(questions, args.image_folder)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=_collate)

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)
    with open(answers_file, "w", encoding="utf-8") as out:
        for row, image in tqdm(loader, total=len(dataset)):
            inputs = build_processor_inputs(processor, row["text"], image, device)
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
            out.write(
                json.dumps(
                    {
                        "question_id": row["question_id"],
                        "prompt": row["text"],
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
    parser.add_argument("--device-map", type=str, default="auto")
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
    eval_model(parser.parse_args())
