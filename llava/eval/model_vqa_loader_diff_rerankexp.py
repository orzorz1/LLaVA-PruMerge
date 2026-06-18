"""TextVQA-style eval loader for the isolated two-stage reranking analysis experiment."""

import argparse
import csv
import json
import math
import os

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder_diff_rerankexp import load_pretrained_model_diff_rerankexp
from llava.utils import disable_torch_init


_TQDM_DISABLE = os.environ.get("TQDM_DISABLE", "").strip().lower() in {"1", "true", "yes", "on"}

try:
    import shortuuid

    def _new_answer_id():
        return shortuuid.uuid()

except Exception:  # pragma: no cover - fallback for lighter local envs
    import uuid

    def _new_answer_id():
        return uuid.uuid4().hex


def _llava_lm_device(model) -> torch.device:
    try:
        return model.get_model().embed_tokens.weight.device
    except Exception:
        return next(model.parameters()).device


def build_prompt(line, model_config, conv_mode: str) -> str:
    qs = line["text"]
    if model_config.mm_use_im_start_end:
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def split_list(lst, n):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    return split_list(lst, n)[k]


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
        image = Image.open(os.path.join(self.image_folder, line["image"])).convert("RGB")
        prompt = build_prompt(line, self.model_config, self.conv_mode)
        image_tensor = process_images([image], self.image_processor, self.model_config)[0]
        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        return input_ids, image_tensor

    def __len__(self):
        return len(self.questions)


def create_data_loader(questions, image_folder, tokenizer, image_processor, model_config, conv_mode, batch_size=1, num_workers=0):
    assert batch_size == 1, "batch_size must be 1"
    dataset = CustomDataset(questions, image_folder, tokenizer, image_processor, model_config, conv_mode)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )


def _descending_ranks(values):
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i], reverse=True)
    ranks = [0] * n
    for pos, idx in enumerate(order, start=1):
        ranks[idx] = pos
    return ranks


def _spearman_rank_corr(rank_a, rank_b):
    n = len(rank_a)
    if n <= 1:
        return None
    diff2 = sum((a - b) ** 2 for a, b in zip(rank_a, rank_b))
    return 1.0 - (6.0 * diff2) / (n * (n * n - 1))


def _jaccard_at_m(rank_a, rank_b, m):
    if m <= 0:
        return None
    top_a = {i for i, r in enumerate(rank_a) if r <= m}
    top_b = {i for i, r in enumerate(rank_b) if r <= m}
    if not top_a and not top_b:
        return 1.0
    denom = len(top_a | top_b)
    return len(top_a & top_b) / float(denom) if denom else 1.0


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _build_sample_record(line, rerank_record, jaccard_m=None):
    stage1 = rerank_record["stage1"]
    stage2 = rerank_record["stage2"]

    token_ids = list(stage1["selected_original_local_indices"])
    stage1_scores = [stage1["scores"][i] for i in stage1["selected_current_local_indices_sorted"]]
    stage2_scores = list(stage2["scores"])
    stage1_ranks = _descending_ranks(stage1_scores)
    stage2_ranks = _descending_ranks(stage2_scores)

    final_ids = set(stage2["selected_original_local_indices"])
    if jaccard_m is None:
        jaccard_m = min(rerank_record["final_keep"], len(token_ids))
    else:
        jaccard_m = min(int(jaccard_m), len(token_ids))

    points = []
    for tok_id, s1, s2, r1, r2 in zip(token_ids, stage1_scores, stage2_scores, stage1_ranks, stage2_ranks):
        points.append(
            {
                "original_local_idx": int(tok_id),
                "stage1_score": float(s1),
                "stage2_score": float(s2),
                "stage1_rank": int(r1),
                "stage2_rank": int(r2),
                "kept_in_stage2": bool(tok_id in final_ids),
            }
        )

    return {
        "question_id": line["question_id"],
        "image": line["image"],
        "prompt": line["text"],
        "stage1_layer": rerank_record["stage1_layer"],
        "stage2_layer": rerank_record["stage2_layer"],
        "stage1_keep_count": len(token_ids),
        "final_keep_count": len(final_ids),
        "jaccard_m": int(jaccard_m),
        "rankcorr": _spearman_rank_corr(stage1_ranks, stage2_ranks),
        "jaccard_at_m": _jaccard_at_m(stage1_ranks, stage2_ranks, int(jaccard_m)),
        "points": points,
    }


def _choose_plot_sample(sample_records, preferred_question_id=None):
    if not sample_records:
        return None
    if preferred_question_id is not None:
        for rec in sample_records:
            if str(rec["question_id"]) == str(preferred_question_id):
                return rec
    ranked = [rec for rec in sample_records if rec["rankcorr"] is not None]
    if not ranked:
        return sample_records[0]
    sorted_rho = sorted(rec["rankcorr"] for rec in ranked)
    median_rho = sorted_rho[len(sorted_rho) // 2]
    ranked.sort(key=lambda rec: (abs(rec["rankcorr"] - median_rho), rec["question_id"]))
    return ranked[0]


def _rerank_strength_key(sample_record):
    rankcorr = sample_record.get("rankcorr")
    jaccard = sample_record.get("jaccard_at_m")
    # Smaller rank correlation / overlap means stronger re-ranking.
    rankcorr_key = 1e9 if rankcorr is None else float(rankcorr)
    jaccard_key = 1e9 if jaccard is None else float(jaccard)
    return (rankcorr_key, jaccard_key, sample_record.get("question_id"))


def _write_svg(sample_record, out_path):
    points = sample_record["points"]
    n = max(1, len(points))
    width, height = 920, 760
    left, right, top, bottom = 120, 70, 70, 120
    plot_w = width - left - right
    plot_h = height - top - bottom

    def px(rank):
        return left + (rank - 1) * (plot_w / max(1, n - 1))

    def py(rank):
        return top + (rank - 1) * (plot_h / max(1, n - 1))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="34" text-anchor="middle" font-size="24" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Importance Re-ranking</text>',
        f'<text x="{width/2:.1f}" y="62" text-anchor="middle" font-size="14" fill="#555" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">question_id={sample_record["question_id"]} | image={sample_record["image"]}</text>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfbfd" stroke="#c9ced8" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{top}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#c3c9d4" stroke-dasharray="8 6" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333" stroke-width="1.5"/>',
        f'<text x="{left + plot_w/2:.1f}" y="{height - 42}" text-anchor="middle" font-size="18" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 1 rank</text>',
        f'<text x="42" y="{top + plot_h/2:.1f}" text-anchor="middle" font-size="18" transform="rotate(-90 42 {top + plot_h/2:.1f})" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 2 rank</text>',
    ]

    tick_count = min(8, n)
    for i in range(tick_count):
        rank = 1 + round(i * (n - 1) / max(1, tick_count - 1))
        x = px(rank)
        y = py(rank)
        lines.append(f'<line x1="{x:.2f}" y1="{top + plot_h}" x2="{x:.2f}" y2="{top + plot_h + 8}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<line x1="{left - 8}" y1="{y:.2f}" x2="{left}" y2="{y:.2f}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<text x="{x:.2f}" y="{top + plot_h + 28}" text-anchor="middle" font-size="13" fill="#444">{rank}</text>')
        lines.append(f'<text x="{left - 16}" y="{y + 5:.2f}" text-anchor="end" font-size="13" fill="#444">{rank}</text>')

    for pt in points:
        x = px(pt["stage1_rank"])
        y = py(pt["stage2_rank"])
        color = "#2b8cbe" if not pt["kept_in_stage2"] else "#2ca25f"
        radius = 6.5 if pt["kept_in_stage2"] else 5.0
        lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" fill-opacity="0.82" stroke="#ffffff" stroke-width="1.1"/>'
        )

    legend_x = width - 260
    legend_y = height - 118
    lines.extend(
        [
            f'<rect x="{legend_x}" y="{legend_y}" width="210" height="78" rx="12" fill="#ffffff" stroke="#d6dbe5"/>',
            f'<circle cx="{legend_x + 22}" cy="{legend_y + 24}" r="6" fill="#2b8cbe" fill-opacity="0.82" stroke="#fff"/>',
            f'<text x="{legend_x + 38}" y="{legend_y + 29}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">stage1-kept token</text>',
            f'<circle cx="{legend_x + 22}" cy="{legend_y + 52}" r="7" fill="#2ca25f" fill-opacity="0.82" stroke="#fff"/>',
            f'<text x="{legend_x + 38}" y="{legend_y + 57}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">kept after stage2</text>',
        ]
    )
    lines.append("</svg>")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_plot_json(sample_record, out_path):
    payload = {
        "question_id": sample_record["question_id"],
        "image": sample_record["image"],
        "prompt": sample_record["prompt"],
        "stage1_layer": sample_record["stage1_layer"],
        "stage2_layer": sample_record["stage2_layer"],
        "stage1_keep_count": sample_record["stage1_keep_count"],
        "final_keep_count": sample_record["final_keep_count"],
        "jaccard_m": sample_record["jaccard_m"],
        "rankcorr": sample_record["rankcorr"],
        "jaccard_at_m": sample_record["jaccard_at_m"],
        "points": sample_record["points"],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _write_analysis_outputs(output_dir, sample_records, preferred_question_id=None):
    os.makedirs(output_dir, exist_ok=True)

    records_path = os.path.join(output_dir, "rerank_records.jsonl")
    points_csv_path = os.path.join(output_dir, "rerank_points.csv")
    metrics_csv_path = os.path.join(output_dir, "rerank_metrics.csv")
    summary_json_path = os.path.join(output_dir, "rerank_summary.json")
    svg_path = os.path.join(output_dir, "importance_reranking.svg")

    with open(records_path, "w", encoding="utf-8") as f:
        for rec in sample_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(points_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "question_id",
                "image",
                "original_local_idx",
                "stage1_score",
                "stage2_score",
                "stage1_rank",
                "stage2_rank",
                "kept_in_stage2",
            ],
        )
        writer.writeheader()
        for rec in sample_records:
            for pt in rec["points"]:
                writer.writerow(
                    {
                        "question_id": rec["question_id"],
                        "image": rec["image"],
                        **pt,
                    }
                )

    with open(metrics_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question_id", "image", "stage1_keep_count", "final_keep_count", "jaccard_m", "rankcorr", "jaccard_at_m"],
        )
        writer.writeheader()
        for rec in sample_records:
            writer.writerow(
                {
                    "question_id": rec["question_id"],
                    "image": rec["image"],
                    "stage1_keep_count": rec["stage1_keep_count"],
                    "final_keep_count": rec["final_keep_count"],
                    "jaccard_m": rec["jaccard_m"],
                    "rankcorr": rec["rankcorr"],
                    "jaccard_at_m": rec["jaccard_at_m"],
                }
            )

    chosen = _choose_plot_sample(sample_records, preferred_question_id=preferred_question_id)
    if chosen is not None:
        _write_svg(chosen, svg_path)
        _write_plot_json(chosen, os.path.join(output_dir, "importance_reranking.json"))

    summary = {
        "num_samples": len(sample_records),
        "mean_rankcorr": _mean([rec["rankcorr"] for rec in sample_records]),
        "mean_jaccard_at_m": _mean([rec["jaccard_at_m"] for rec in sample_records]),
        "plot_question_id": None if chosen is None else chosen["question_id"],
        "plot_image": None if chosen is None else chosen["image"],
        "records_file": records_path,
        "points_csv": points_csv_path,
        "metrics_csv": metrics_csv_path,
        "plot_svg": None if chosen is None else svg_path,
    }
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def _write_progress_snapshot(output_dir, sample_records, *, preferred_question_id=None):
    if not sample_records:
        return
    chosen = _choose_plot_sample(sample_records, preferred_question_id=preferred_question_id)
    if chosen is None:
        return
    _write_svg(chosen, os.path.join(output_dir, "importance_reranking_progress.svg"))
    _write_plot_json(chosen, os.path.join(output_dir, "importance_reranking_progress.json"))
    with open(os.path.join(output_dir, "importance_reranking_progress_meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_samples_so_far": len(sample_records),
                "question_id": chosen["question_id"],
                "image": chosen["image"],
                "rankcorr": chosen["rankcorr"],
                "jaccard_at_m": chosen["jaccard_at_m"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def _write_best_so_far(output_dir, sample_record, *, num_samples_so_far):
    if sample_record is None:
        return
    _write_svg(sample_record, os.path.join(output_dir, "importance_reranking_best_so_far.svg"))
    _write_plot_json(sample_record, os.path.join(output_dir, "importance_reranking_best_so_far.json"))
    with open(os.path.join(output_dir, "importance_reranking_best_so_far_meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_samples_so_far": num_samples_so_far,
                "question_id": sample_record["question_id"],
                "image": sample_record["image"],
                "rankcorr": sample_record["rankcorr"],
                "jaccard_at_m": sample_record["jaccard_at_m"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def eval_model(args):
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model_diff_rerankexp(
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
    )
    infer_device = _llava_lm_device(model)
    infer_dtype = getattr(model, "dtype", torch.float16)

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    if args.max_samples is not None and args.max_samples > 0:
        questions = questions[: args.max_samples]

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)
    ans_file = open(answers_file, "w")

    rerank_output_dir = os.path.expanduser(args.rerankexp_output_dir)
    os.makedirs(rerank_output_dir, exist_ok=True)
    rerank_records = []
    best_so_far = None

    conv_mode = args.conv_mode
    if "plain" in model_name and "finetune" not in model_name.lower() and "mmtag" not in conv_mode:
        conv_mode = conv_mode + "_mmtag"

    data_loader = create_data_loader(
        questions,
        args.image_folder,
        tokenizer,
        image_processor,
        model.config,
        conv_mode,
        num_workers=args.num_workers,
    )

    for (input_ids, image_tensor), line in tqdm(
        zip(data_loader, questions),
        total=len(questions),
        disable=_TQDM_DISABLE,
    ):
        idx = line["question_id"]
        cur_prompt = line["text"]
        input_ids = input_ids.to(device=infer_device, non_blocking=True)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor.to(dtype=infer_dtype, device=infer_device, non_blocking=True),
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                use_cache=False,
            )

        input_token_len = input_ids.shape[1]
        outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()

        rerank_meta = getattr(model.get_model(), "_rerankexp_last_record", None)
        if rerank_meta is not None and rerank_meta.get("stage1") and rerank_meta.get("stage2"):
            sample_record = _build_sample_record(
                line,
                rerank_meta,
                jaccard_m=args.rerankexp_jaccard_m,
            )
            rerank_records.append(sample_record)
            if best_so_far is None or _rerank_strength_key(sample_record) < _rerank_strength_key(best_so_far):
                best_so_far = sample_record
                _write_best_so_far(
                    rerank_output_dir,
                    best_so_far,
                    num_samples_so_far=len(rerank_records),
                )
            save_every = int(args.rerankexp_save_every)
            if save_every > 0 and len(rerank_records) % save_every == 0:
                _write_progress_snapshot(
                    rerank_output_dir,
                    rerank_records,
                    preferred_question_id=args.rerankexp_plot_question_id,
                )

        ans_id = _new_answer_id()
        ans_file.write(
            json.dumps(
                {
                    "question_id": idx,
                    "prompt": cur_prompt,
                    "text": outputs,
                    "answer_id": ans_id,
                    "model_id": model_name + "-fastv-diff-rerankexp",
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

    ans_file.close()
    _write_analysis_outputs(
        rerank_output_dir,
        rerank_records,
        preferred_question_id=args.rerankexp_plot_question_id,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="liuhaotian/llava-v1.5-7b")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--fastv-k", type=int, default=2)
    parser.add_argument("--fastv-r", type=float, default=0.5)
    parser.add_argument("--fastv-sys-len", type=int, default=35)
    parser.add_argument("--fastv-image-len", type=int, default=576)
    parser.add_argument("--fastv-rope-table-len", type=int, default=1000)
    parser.add_argument(
        "--fastv-rope-positions-after-prune",
        type=str,
        default="relative",
        choices=("relative", "absolute"),
    )
    parser.add_argument("--no-fastv-diff", action="store_true")
    parser.add_argument("--fastv-diff-lambda-tt", type=float, default=1.0)
    parser.add_argument("--fastv-diff-stage2-layer-offset", type=int, default=2)
    parser.add_argument("--fastv-diff-stage2-diversity-gamma", type=float, default=0.20)
    parser.add_argument("--rerankexp-output-dir", type=str, required=True)
    parser.add_argument("--rerankexp-jaccard-m", type=int, default=None)
    parser.add_argument("--rerankexp-plot-question-id", type=str, default=None)
    parser.add_argument(
        "--rerankexp-save-every",
        type=int,
        default=50,
        help="Every N valid rerank samples, write a progress SVG/JSON snapshot. Set 0 to disable.",
    )
    args = parser.parse_args()
    eval_model(args)
