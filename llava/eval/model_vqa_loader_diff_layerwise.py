"""TextVQA eval loader: layer-wise diff scores (no pruning) + JSON export + videos."""

import argparse
import json
import math
import os
import subprocess
import tempfile

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder_diff_layerwise import load_pretrained_model_diff_layerwise
from llava.utils import disable_torch_init


_TQDM_DISABLE = os.environ.get("TQDM_DISABLE", "").strip().lower() in {"1", "true", "yes", "on"}

try:
    import shortuuid

    def _new_answer_id():
        return shortuuid.uuid()

except Exception:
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


def select_unique_image_questions(questions, max_samples=None):
    """Keep the first question per image until reaching max_samples unique images."""
    if max_samples is None or max_samples <= 0:
        return questions
    seen = set()
    picked = []
    for line in questions:
        image_key = line.get("image")
        if not image_key or image_key in seen:
            continue
        seen.add(image_key)
        picked.append(line)
        if len(picked) >= max_samples:
            break
    return picked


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


def infer_grid_side(n_tokens: int) -> int:
    side = int(round(n_tokens ** 0.5))
    if side * side == n_tokens:
        return side
    for side in range(int(n_tokens ** 0.5), 0, -1):
        if n_tokens % side == 0:
            return side
    return int(math.ceil(n_tokens ** 0.5))


def _topk_indices(scores, k):
    k = min(int(k), len(scores))
    if k <= 0:
        return set()
    order = np.argsort(np.asarray(scores, dtype=np.float64))[::-1]
    return set(int(i) for i in order[:k])


def _load_font(size: int = 22):
    for name in ("Arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _viz_layout(frame_size: int):
    frame_size = int(frame_size)
    header_h = max(40, frame_size // 10)
    title_size = max(14, frame_size // 22)
    small_size = max(11, frame_size // 28)
    return frame_size, header_h, title_size, small_size


def _draw_frame_header(frame: Image.Image, *, title: str, subtitle: str, frame_size: int) -> Image.Image:
    _, header_h, title_size, small_size = _viz_layout(frame_size)
    draw = ImageDraw.Draw(frame)
    font = _load_font(title_size)
    small = _load_font(small_size)
    draw.rectangle((0, 0, frame_size, header_h), fill=(255, 255, 255))
    draw.text((10, 6), title, fill=(20, 20, 20), font=font)
    draw.text((10, 6 + title_size + 2), subtitle, fill=(80, 80, 80), font=small)
    return frame


def _save_compressed_image(image: Image.Image, out_path: str, *, jpeg_quality: int = 82) -> str:
    image = image.convert("RGB")
    root, ext = os.path.splitext(out_path)
    if ext.lower() in {".jpg", ".jpeg"}:
        image.save(out_path, format="JPEG", quality=int(jpeg_quality), optimize=True)
        return out_path
    if ext.lower() == ".png":
        image.save(out_path, format="PNG", optimize=True)
        return out_path
    jpg_path = root + ".jpg"
    image.save(jpg_path, format="JPEG", quality=int(jpeg_quality), optimize=True)
    return jpg_path


def render_topk_overlay_frame(
    pil_image: Image.Image,
    scores,
    *,
    top_k: int,
    layer_idx: int,
    grid_side: int,
    title: str,
    frame_size: int = 448,
) -> Image.Image:
    scores = np.asarray(scores, dtype=np.float64)
    n_tokens = len(scores)
    grid_w = grid_side
    grid_h = max(1, (n_tokens + grid_w - 1) // grid_w)
    top_set = _topk_indices(scores, top_k)

    frame_size, _, _, _ = _viz_layout(frame_size)
    canvas = pil_image.convert("RGB").resize((frame_size, frame_size), Image.BICUBIC)
    arr = np.asarray(canvas, dtype=np.float32)
    h, w = arr.shape[:2]
    cell_h = h / grid_h
    cell_w = w / grid_w

    out = arr.copy()
    for idx in range(n_tokens):
        row = idx // grid_w
        col = idx % grid_w
        y0 = int(round(row * cell_h))
        x0 = int(round(col * cell_w))
        y1 = int(round((row + 1) * cell_h))
        x1 = int(round((col + 1) * cell_w))
        patch = out[y0:y1, x0:x1]
        if idx not in top_set:
            gray = patch.mean(axis=2, keepdims=True)
            out[y0:y1, x0:x1] = 0.25 * gray + 0.20 * patch
        else:
            out[y0:y1, x0:x1] = np.clip(patch * 1.05, 0, 255)

    frame = Image.fromarray(out.astype(np.uint8))
    return _draw_frame_header(
        frame,
        title=title,
        subtitle=f"Layer {layer_idx + 1}/32 | top-{top_k} highlighted",
        frame_size=frame_size,
    )


def _normalize_scores(scores, *, clip_percentile=(5, 95), gamma=0.75):
    """Per-layer score normalization: percentile clip -> min-max -> gamma."""
    vals = np.asarray(scores, dtype=np.float64)
    if vals.size == 0:
        return vals
    lo, hi = np.percentile(vals, clip_percentile)
    if abs(hi - lo) < 1e-12:
        return np.zeros_like(vals)
    clipped = np.clip(vals, lo, hi)
    norm = (clipped - lo) / (hi - lo)
    return np.power(norm, gamma)


def _score_colormap(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    r = np.clip(1.35 * vals - 0.10, 0, 1)
    g = np.clip(1.20 - 2.20 * np.abs(vals - 0.55), 0, 1)
    b = np.clip(1.10 - 1.35 * vals, 0, 1)
    return np.stack([r, g, b], axis=-1).reshape(values.shape + (3,))


def render_heatmap_frame(
    pil_image: Image.Image,
    scores,
    *,
    layer_idx: int,
    grid_side: int,
    title: str,
    frame_size: int = 448,
) -> Image.Image:
    scores = np.asarray(scores, dtype=np.float64)
    norm_scores = _normalize_scores(scores)
    n_tokens = len(scores)
    grid_w = grid_side
    grid_h = max(1, (n_tokens + grid_w - 1) // grid_w)

    score_grid = np.zeros((grid_h, grid_w), dtype=np.float64)
    for idx in range(n_tokens):
        score_grid[idx // grid_w, idx % grid_w] = norm_scores[idx]

    grid_rgb = (_score_colormap(score_grid) * 255.0).astype(np.uint8)

    frame_size, _, _, _ = _viz_layout(frame_size)
    canvas = pil_image.convert("RGB").resize((frame_size, frame_size), Image.BICUBIC)
    arr = np.asarray(canvas, dtype=np.float32)
    h, w = arr.shape[:2]
    heat_up = np.asarray(
        Image.fromarray(grid_rgb, mode="RGB").resize((w, h), Image.NEAREST),
        dtype=np.float32,
    )

    blended = np.clip(0.28 * arr + 0.72 * heat_up, 0, 255).astype(np.uint8)
    frame = Image.fromarray(blended)
    return _draw_frame_header(
        frame,
        title=title,
        subtitle=f"Layer {layer_idx + 1}/32 | diff heatmap (p5-p95 norm)",
        frame_size=frame_size,
    )


def write_video(frames, out_path: str, fps: float = 1.0, *, video_quality: int = 5) -> None:
    if not frames:
        return
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    arrays = [np.asarray(frame.convert("RGB"), dtype=np.uint8) for frame in frames]

    try:
        import imageio.v2 as imageio

        writer = imageio.get_writer(
            out_path,
            fps=fps,
            codec="libx264",
            quality=int(video_quality),
            macro_block_size=1,
        )
        try:
            for arr in arrays:
                writer.append_data(arr)
        finally:
            writer.close()
        return
    except Exception:
        pass

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, arr in enumerate(arrays):
            Image.fromarray(arr).save(
                os.path.join(tmpdir, f"frame_{i:03d}.jpg"),
                format="JPEG",
                quality=82,
                optimize=True,
            )
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            os.path.join(tmpdir, "frame_%03d.jpg"),
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "28",
            out_path,
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except (FileNotFoundError, subprocess.CalledProcessError):
            gif_path = os.path.splitext(out_path)[0] + ".gif"
            frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=int(1000 / max(fps, 1e-6)), loop=0)


def save_layerwise_summary_chart(
    layer_records,
    out_path: str,
    *,
    question_id,
    prompt: str,
    chart_dpi: int = 110,
    jpeg_quality: int = 82,
) -> str:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return out_path

    if not layer_records:
        return out_path

    layers = [rec["layer"] + 1 for rec in layer_records]
    mean_abs = [float(np.mean(np.abs(rec["scores"]))) for rec in layer_records]
    max_score = [float(np.max(rec["scores"])) for rec in layer_records]

    score_matrix = np.array(
        [_normalize_scores(rec["scores"]) for rec in layer_records],
        dtype=np.float64,
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(layers, mean_abs, marker="o", linewidth=1.8, label="mean |score|")
    axes[0].plot(layers, max_score, marker="s", linewidth=1.2, alpha=0.8, label="max score")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"Layer-wise diff score stats (qid={question_id})")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    im = axes[1].imshow(score_matrix, aspect="auto", cmap="viridis", interpolation="nearest")
    axes[1].set_xlabel("Image token index")
    axes[1].set_ylabel("Layer")
    axes[1].set_title("All layers x tokens heatmap (p5-p95 norm per layer)")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle(prompt[:120] + ("..." if len(prompt) > 120 else ""), fontsize=10, y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    png_path = out_path if out_path.lower().endswith(".png") else os.path.splitext(out_path)[0] + ".png"
    fig.savefig(png_path, dpi=int(chart_dpi), bbox_inches="tight")
    plt.close(fig)
    jpg_path = _save_compressed_image(Image.open(png_path), out_path, jpeg_quality=jpeg_quality)
    if jpg_path != png_path and os.path.exists(png_path):
        os.remove(png_path)
    return jpg_path


def generate_sample_visuals(
    pil_image: Image.Image,
    layer_records,
    sample_dir: str,
    *,
    question_id,
    prompt: str,
    grid_side: int,
    video_fps: float = 1.0,
    frame_size: int = 448,
    jpeg_quality: int = 82,
    video_quality: int = 5,
    chart_dpi: int = 110,
) -> dict:
    os.makedirs(sample_dir, exist_ok=True)
    title_base = f"question_id={question_id}"

    frames64 = []
    frames128 = []
    frames_heat = []
    for rec in layer_records:
        layer_idx = int(rec["layer"])
        scores = rec["scores"]
        frames64.append(
            render_topk_overlay_frame(
                pil_image,
                scores,
                top_k=64,
                layer_idx=layer_idx,
                grid_side=grid_side,
                title=title_base,
                frame_size=frame_size,
            )
        )
        frames128.append(
            render_topk_overlay_frame(
                pil_image,
                scores,
                top_k=128,
                layer_idx=layer_idx,
                grid_side=grid_side,
                title=title_base,
                frame_size=frame_size,
            )
        )
        frames_heat.append(
            render_heatmap_frame(
                pil_image,
                scores,
                layer_idx=layer_idx,
                grid_side=grid_side,
                title=title_base,
                frame_size=frame_size,
            )
        )

    video_top64 = os.path.join(sample_dir, "layerwise_top64.mp4")
    video_top128 = os.path.join(sample_dir, "layerwise_top128.mp4")
    video_heatmap = os.path.join(sample_dir, "layerwise_heatmap.mp4")
    chart_path = os.path.join(sample_dir, "layerwise_summary.jpg")

    write_video(frames64, video_top64, fps=video_fps, video_quality=video_quality)
    write_video(frames128, video_top128, fps=video_fps, video_quality=video_quality)
    write_video(frames_heat, video_heatmap, fps=video_fps, video_quality=video_quality)
    chart_path = save_layerwise_summary_chart(
        layer_records,
        chart_path,
        question_id=question_id,
        prompt=prompt,
        chart_dpi=chart_dpi,
        jpeg_quality=jpeg_quality,
    )

    preview_path = os.path.join(sample_dir, "layerwise_preview_layer32_top64.jpg")
    if frames64:
        preview_path = _save_compressed_image(frames64[-1], preview_path, jpeg_quality=jpeg_quality)

    return {
        "video_top64": video_top64,
        "video_top128": video_top128,
        "video_heatmap": video_heatmap,
        "summary_chart": chart_path,
        "preview_png": preview_path,
    }


def eval_model(args):
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _context_len = load_pretrained_model_diff_layerwise(
        model_path,
        args.model_base,
        model_name,
        fastv_sys_len=args.fastv_sys_len,
        fastv_image_len=args.fastv_image_len,
        use_fastv_diff=not args.no_fastv_diff,
        fastv_diff_lambda_tt=args.fastv_diff_lambda_tt,
    )
    infer_device = _llava_lm_device(model)
    infer_dtype = getattr(model, "dtype", torch.float16)

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    total_before = len(questions)
    if args.max_samples is not None and args.max_samples > 0:
        if args.allow_duplicate_images:
            questions = questions[: args.max_samples]
        else:
            questions = select_unique_image_questions(questions, args.max_samples)
            print(
                f"[layerwise] unique images: kept {len(questions)}/{args.max_samples} "
                f"from {total_before} questions"
            )
            if len(questions) < args.max_samples:
                print(
                    f"[layerwise] warning: only found {len(questions)} unique images "
                    f"(requested {args.max_samples})"
                )

    output_dir = os.path.expanduser(args.layerwise_output_dir)
    os.makedirs(output_dir, exist_ok=True)

    ans_file = None
    if args.answers_file:
        answers_file = os.path.expanduser(args.answers_file)
        os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)
        ans_file = open(answers_file, "w")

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

    all_records = []

    for (input_ids, image_tensor), line in tqdm(
        zip(data_loader, questions),
        total=len(questions),
        disable=_TQDM_DISABLE,
    ):
        input_ids = input_ids.to(device=infer_device, non_blocking=True)
        image_batch = image_tensor.to(dtype=infer_dtype, device=infer_device, non_blocking=True)
        pil_image = Image.open(os.path.join(args.image_folder, line["image"])).convert("RGB")

        with torch.inference_mode():
            model(
                input_ids=input_ids,
                images=image_batch,
                use_cache=False,
            )
            layerwise_meta = getattr(model.get_model(), "_layerwise_last_record", None)

            output_ids = model.generate(
                input_ids,
                images=image_batch,
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                use_cache=False,
            )

        input_token_len = input_ids.shape[1]
        answer = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()

        layer_records = []
        grid_side = infer_grid_side(args.fastv_image_len)
        if layerwise_meta and layerwise_meta.get("layers"):
            layer_records = layerwise_meta["layers"]
            grid_side = infer_grid_side(layerwise_meta.get("n_image_tokens") or len(layer_records[0]["scores"]))

        sample_tag = f"q{line['question_id']}"
        sample_dir = os.path.join(output_dir, "samples", sample_tag)
        visuals = {}
        if layer_records:
            visuals = generate_sample_visuals(
                pil_image,
                layer_records,
                sample_dir,
                question_id=line["question_id"],
                prompt=line["text"],
                grid_side=grid_side,
                video_fps=args.layerwise_video_fps,
                frame_size=args.layerwise_frame_size,
                jpeg_quality=args.layerwise_jpeg_quality,
                video_quality=args.layerwise_video_quality,
                chart_dpi=args.layerwise_chart_dpi,
            )

        sample_payload = {
            "question_id": line["question_id"],
            "image": line["image"],
            "prompt": line["text"],
            "answer": answer,
            "num_layers": layerwise_meta.get("num_layers") if layerwise_meta else 0,
            "n_image_tokens": layerwise_meta.get("n_image_tokens") if layerwise_meta else 0,
            "sys_len": layerwise_meta.get("sys_len") if layerwise_meta else args.fastv_sys_len,
            "use_diff": layerwise_meta.get("use_diff") if layerwise_meta else (not args.no_fastv_diff),
            "lambda_tt": layerwise_meta.get("lambda_tt") if layerwise_meta else args.fastv_diff_lambda_tt,
            "grid_side": grid_side,
            "layers": layer_records,
            "visuals": visuals,
        }
        if "category" in line:
            sample_payload["category"] = line["category"]
        all_records.append(sample_payload)

        if ans_file is not None:
            ans_file.write(
                json.dumps(
                    {
                        "question_id": line["question_id"],
                        "prompt": line["text"],
                        "text": answer,
                        "answer_id": _new_answer_id(),
                        "model_id": model_name + "-fastv-diff-layerwise",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    if ans_file is not None:
        ans_file.close()

    json_path = os.path.join(output_dir, "layerwise_records.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_samples": len(all_records),
                "model_id": model_name + "-fastv-diff-layerwise",
                "fastv_sys_len": args.fastv_sys_len,
                "fastv_image_len": args.fastv_image_len,
                "use_fastv_diff": not args.no_fastv_diff,
                "fastv_diff_lambda_tt": args.fastv_diff_lambda_tt,
                "samples": all_records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[layerwise] json: {json_path}")
    print(f"[layerwise] samples dir: {os.path.join(output_dir, 'samples')}")
    if args.answers_file:
        print(f"[layerwise] answers: {os.path.expanduser(args.answers_file)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="liuhaotian/llava-v1.5-7b")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, default=None)
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument(
        "--allow-duplicate-images",
        action="store_true",
        help="If set, max-samples takes the first N questions without deduplicating by image.",
    )
    parser.add_argument("--fastv-sys-len", type=int, default=35)
    parser.add_argument("--fastv-image-len", type=int, default=576)
    parser.add_argument("--no-fastv-diff", action="store_true")
    parser.add_argument("--fastv-diff-lambda-tt", type=float, default=1.0)
    parser.add_argument("--layerwise-output-dir", type=str, required=True)
    parser.add_argument("--layerwise-video-fps", type=float, default=1.0)
    parser.add_argument("--layerwise-frame-size", type=int, default=448)
    parser.add_argument("--layerwise-jpeg-quality", type=int, default=82)
    parser.add_argument("--layerwise-video-quality", type=int, default=5)
    parser.add_argument("--layerwise-chart-dpi", type=int, default=110)
    args = parser.parse_args()
    eval_model(args)
