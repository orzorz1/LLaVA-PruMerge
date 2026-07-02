#!/usr/bin/env python3
"""Prepare SparseVLM+ extra image benchmarks in LLaVA jsonl format.

The output can be consumed by ``llava.eval.model_vqa_loader_diff``:

  python -m llava.eval.model_vqa_loader_diff \
    --question-file playground/data/eval/mmstar/questions.jsonl \
    --image-folder playground/data/eval/mmstar/images
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


DATASET_PRESETS = {
    "ai2d": {
        "hf_path": "lmms-lab/ai2d",
        "split": "test",
        "out_dir": "playground/data/eval/ai2d",
    },
    "mmstar": {
        "hf_path": "Lin-Chen/MMStar",
        "split": "val",
        "out_dir": "playground/data/eval/mmstar",
    },
    "mathvista": {
        "hf_path": "AI4Math/MathVista",
        "split": "testmini",
        "out_dir": "playground/data/eval/mathvista",
    },
    "realworldqa": {
        "hf_path": "xai-org/RealworldQA",
        "split": "test",
        "out_dir": "playground/data/eval/realworldqa",
    },
    "chartqa": {
        "hf_path": "HuggingFaceM4/ChartQA",
        "split": "test",
        "out_dir": "playground/data/eval/chartqa",
    },
    "mmvp": {
        "hf_path": "MMVP/MMVP",
        "split": "test",
        "out_dir": "playground/data/eval/mmvp",
    },
}

IMAGE_KEYS = ("image", "decoded_image", "img", "picture")
IMAGE_PATH_KEYS = ("image_path", "img_path", "filename", "file_name")
QUESTION_KEYS = ("question", "query", "prompt", "text")
CHOICE_KEYS = ("choices", "options", "candidates")
ANSWER_KEYS = ("answer", "gt_answer", "label", "correct_answer")


def first_value(row: Dict[str, Any], keys: Iterable[str]) -> Any:
    lower_to_key = {str(k).lower(): k for k in row}
    for key in keys:
        real_key = key if key in row else lower_to_key.get(str(key).lower())
        if real_key is not None and row[real_key] not in (None, ""):
            return row[real_key]
    return None


def normalize_choices(choices: Any) -> Optional[str]:
    if choices is None:
        return None
    if isinstance(choices, dict):
        items = sorted(choices.items(), key=lambda x: str(x[0]))
        return "\n".join(f"{k}. {v}" for k, v in items)
    if isinstance(choices, (list, tuple)):
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        lines = []
        for idx, item in enumerate(choices):
            label = labels[idx] if idx < len(labels) else str(idx)
            text = item.get("text", item.get("value", item)) if isinstance(item, dict) else item
            lines.append(f"{label}. {text}")
        return "\n".join(lines)
    return str(choices)


def _looks_like_choice_prompt(text: str) -> bool:
    return bool(re.search(r"(^|\n)\s*[A-H][\.\)]\s+", text)) or "Options:" in text or "Choices:" in text


def build_prompt(row: Dict[str, Any], default_question: Optional[str] = None) -> str:
    question = first_value(row, QUESTION_KEYS) or default_question
    if question is None:
        raise ValueError(f"Cannot find a question field in row keys: {sorted(row.keys())}")
    question = str(question).strip()
    choices = normalize_choices(first_value(row, CHOICE_KEYS))
    if choices:
        return f"{question}\n{choices}\nAnswer with the option's letter from the given choices directly."
    if _looks_like_choice_prompt(question):
        return f"{question}\nAnswer with the option's letter from the given choices directly."
    return f"{question}\nAnswer the question using a single word or phrase."


def save_image(row: Dict[str, Any], image_dir: Path, idx: int) -> str:
    image = first_value(row, IMAGE_KEYS)
    if image is not None:
        filename = f"{idx:06d}.jpg"
        out_path = image_dir / filename
        if hasattr(image, "convert"):
            image.convert("RGB").save(out_path)
            return filename
        if isinstance(image, dict) and "path" in image:
            src = Path(image["path"])
            filename = src.name
            out_path = image_dir / filename
            out_path.write_bytes(src.read_bytes())
            return filename

    image_path = first_value(row, IMAGE_PATH_KEYS)
    if image_path is not None:
        src = Path(str(image_path))
        if src.exists():
            filename = src.name
            (image_dir / filename).write_bytes(src.read_bytes())
            return filename
        return str(image_path)

    raise ValueError(f"Cannot find an image field in row keys: {sorted(row.keys())}")


def convert_dataset(
    name: str,
    hf_path: str,
    split: str,
    out_dir: Path,
    cache_dir: Optional[str],
    default_question: Optional[str] = None,
) -> None:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install datasets first: pip install -e '.[eval]' or pip install datasets") from exc

    ds = load_dataset(hf_path, split=split, cache_dir=cache_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    q_file = out_dir / "questions.jsonl"
    meta_file = out_dir / "metadata.jsonl"

    with q_file.open("w", encoding="utf-8") as qf, meta_file.open("w", encoding="utf-8") as mf:
        for idx, row in enumerate(ds):
            image_name = save_image(row, image_dir, idx)
            question_id = row.get("id", row.get("question_id", f"{name}_{idx:06d}"))
            prompt = build_prompt(row, default_question=default_question)
            record = {"question_id": str(question_id), "image": image_name, "text": prompt}
            qf.write(json.dumps(record, ensure_ascii=False) + "\n")

            answer = first_value(row, ANSWER_KEYS)
            mf.write(
                json.dumps(
                    {
                        "question_id": str(question_id),
                        "answer": answer,
                        "source_index": idx,
                        "source_keys": sorted(row.keys()),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"[{name}] wrote {q_file} and {meta_file}; images in {image_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASET_PRESETS) + ["all"], required=True)
    parser.add_argument("--hf-path", default=None, help="Override Hugging Face dataset path for one dataset.")
    parser.add_argument("--split", default=None, help="Override split for one dataset.")
    parser.add_argument("--out-dir", default=None, help="Override output dir for one dataset.")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument(
        "--default-question",
        default=None,
        help="Fallback question text for datasets whose HF rows only contain images.",
    )
    args = parser.parse_args()

    names = sorted(DATASET_PRESETS) if args.dataset == "all" else [args.dataset]
    for name in names:
        preset = dict(DATASET_PRESETS[name])
        if args.dataset != "all":
            if args.hf_path:
                preset["hf_path"] = args.hf_path
            if args.split:
                preset["split"] = args.split
            if args.out_dir:
                preset["out_dir"] = args.out_dir
        convert_dataset(
            name,
            preset["hf_path"],
            preset["split"],
            Path(preset["out_dir"]),
            args.cache_dir,
            default_question=args.default_question,
        )


if __name__ == "__main__":
    main()
