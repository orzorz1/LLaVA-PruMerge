#!/usr/bin/env python3
"""Prepare SparseVLM+ extra image benchmarks in LLaVA jsonl format.

The output can be consumed by ``llava.eval.model_vqa_loader_diff``:

  python -m llava.eval.model_vqa_loader_diff \
    --question-file playground/data/eval/mmstar/questions.jsonl \
    --image-folder playground/data/eval/mmstar/images
"""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


DATASET_PRESETS = {
    "ai2d": {
        "hf_path": "lmms-lab/ai2d",
        "split": "test",
        "out_dir": "playground/data/eval/ai2d",
        # The official dataset stores ``answer`` as the integer index of the
        # correct entry in ``options`` (lmms-eval: ``options[int(doc["answer"])]``),
        # not the letter itself. Convert it so ground truth matches the
        # letter the model is asked to output.
        "answer_transform": "index_to_letter",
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
        # MathVista ships an official pre-built ``query`` field (0-shot,
        # solution-type prompt with the ``Hint:`` line). Use it verbatim so the
        # prompt matches the official evaluation exactly instead of the generic
        # suffix built by ``build_prompt``.
        "prompt_field": "query",
        # Identify each record by the official problem id so answers/metadata
        # line up with the official scorer.
        "id_field": "pid",
        # Extra columns the official scorer needs, copied verbatim into metadata.
        "extra_meta_keys": [
            "question_type",
            "answer_type",
            "choices",
            "precision",
            "query",
            "pid",
        ],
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
        # ChartQA official metric compares the raw short answer; discourage prose.
        "answer_suffix": (
            "Answer the question using a single word or phrase. "
            "Output only the final answer (number, name, or short phrase), with no explanation."
        ),
    },
    "mmvp": {
        # Official ``MMVP/MMVP`` is imagefolder-only (no Question/Options columns).
        # Use the lmms-eval corrected mirror that merges Questions.csv + GT fixes.
        "hf_path": "lmms-lab-eval/MMVP",
        "split": "train",
        "out_dir": "playground/data/eval/mmvp",
        "id_field": "Index",
        # Official MMVP fields don't match the generic CHOICE_KEYS/ANSWER_KEYS:
        # ``Options`` is a single string like "(a) foo (b) bar" (not a list),
        # and ``Correct Answer`` is formatted like "(a)"/"(b)".
        "choice_field": "Options",
        "choice_field_parser": "paren_options",
        "answer_field": "Correct Answer",
        "answer_transform": "paren_letter",
        "require_text_fields": ("Question", "Options", "Correct Answer"),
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


def parse_paren_options(options_text: str) -> List[str]:
    """Parse "(a) foo (b) bar" style strings into ``["foo", "bar"]``.

    Mirrors lmms-eval's MMVP ``_parse_options``: MMVP's official ``Options``
    column is a single string, not a list/dict, so the generic
    ``normalize_choices`` string fallback (which just echoes the raw text)
    doesn't produce the "A. foo\nB. bar" format the model expects.
    """
    matches = re.findall(r"\([a-zA-Z]\)\s*([^(]+?)(?=\s*\([a-zA-Z]\)|$)", options_text)
    return [m.strip() for m in matches]


CHOICE_FIELD_PARSERS = {
    "paren_options": parse_paren_options,
}


def build_prompt(
    row: Dict[str, Any],
    default_question: Optional[str] = None,
    preset: Optional[Dict[str, Any]] = None,
) -> str:
    preset = preset or {}
    question = first_value(row, QUESTION_KEYS) or default_question
    if question is None:
        raise ValueError(f"Cannot find a question field in row keys: {sorted(row.keys())}")
    question = str(question).strip()

    choice_field = preset.get("choice_field")
    if choice_field:
        raw_choices = first_value(row, (choice_field,))
        parser_name = preset.get("choice_field_parser")
        if raw_choices and parser_name:
            raw_choices = CHOICE_FIELD_PARSERS[parser_name](str(raw_choices))
        choices = normalize_choices(raw_choices)
    else:
        choices = normalize_choices(first_value(row, CHOICE_KEYS))

    if choices:
        return f"{question}\n{choices}\nAnswer with the option's letter from the given choices directly."
    if _looks_like_choice_prompt(question):
        return f"{question}\nAnswer with the option's letter from the given choices directly."
    suffix = preset.get("answer_suffix") or "Answer the question using a single word or phrase."
    return f"{question}\n{suffix}"


def _save_image_value(image: Any, image_dir: Path, idx: int) -> Optional[str]:
    if image is None or image == "":
        return None

    filename = f"{idx:06d}.jpg"
    out_path = image_dir / filename

    if hasattr(image, "convert"):
        image.convert("RGB").save(out_path)
        return filename

    if isinstance(image, (bytes, bytearray)):
        from PIL import Image

        Image.open(io.BytesIO(image)).convert("RGB").save(out_path)
        return filename

    if isinstance(image, dict):
        raw_bytes = image.get("bytes")
        if raw_bytes:
            from PIL import Image

            Image.open(io.BytesIO(raw_bytes)).convert("RGB").save(out_path)
            return filename

        raw_path = image.get("path")
        if raw_path:
            src = Path(str(raw_path))
            if src.exists():
                filename = src.name
                (image_dir / filename).write_bytes(src.read_bytes())
                return filename

    if isinstance(image, str):
        src = Path(image)
        if src.exists():
            filename = src.name
            (image_dir / filename).write_bytes(src.read_bytes())
            return filename

    return None


def save_image(row: Dict[str, Any], image_dir: Path, idx: int) -> str:
    for key in IMAGE_KEYS:
        real_key = key if key in row else next((k for k in row if str(k).lower() == key), None)
        if real_key is None:
            continue
        image_name = _save_image_value(row[real_key], image_dir, idx)
        if image_name:
            return image_name

    image_path = first_value(row, IMAGE_PATH_KEYS)
    if image_path is not None:
        src = Path(str(image_path))
        if src.exists():
            filename = src.name
            (image_dir / filename).write_bytes(src.read_bytes())
            return filename
        return str(image_path)

    raise ValueError(f"Cannot find an image field in row keys: {sorted(row.keys())}")


def _resolve_prompt(row: Dict[str, Any], preset: Dict[str, Any], default_question: Optional[str]) -> str:
    """Prompt text for one row.

    When the preset declares ``prompt_field``, use that column verbatim (e.g.
    MathVista's official pre-built ``query``) instead of the generic
    ``build_prompt`` suffix logic.
    """
    prompt_field = preset.get("prompt_field")
    if prompt_field:
        value = first_value(row, (prompt_field,))
        if value in (None, ""):
            raise ValueError(f"prompt_field={prompt_field!r} is empty in row keys: {sorted(row.keys())}")
        return str(value)
    return build_prompt(row, default_question=default_question, preset=preset)


def _resolve_question_id(row: Dict[str, Any], preset: Dict[str, Any], name: str, idx: int) -> str:
    id_field = preset.get("id_field")
    if id_field:
        value = first_value(row, (id_field,))
        if value not in (None, ""):
            return str(value)
    return str(row.get("id", row.get("question_id", f"{name}_{idx:06d}")))


def _index_to_letter(row: Dict[str, Any], raw_answer: Any) -> str:
    """AI2D: ``answer`` is the integer index into ``options``."""
    return chr(ord("A") + int(raw_answer))


def _paren_letter(row: Dict[str, Any], raw_answer: Any) -> str:
    """MMVP: ``Correct Answer`` looks like "(a)"/"(b)"."""
    text = str(raw_answer).strip()
    match = re.search(r"\(([a-zA-Z])\)", text)
    if match:
        return match.group(1).upper()
    return text[:1].upper() if text else text


ANSWER_TRANSFORMS = {
    "index_to_letter": _index_to_letter,
    "paren_letter": _paren_letter,
}


def _resolve_answer(row: Dict[str, Any], preset: Dict[str, Any]) -> Any:
    answer_field = preset.get("answer_field")
    raw_answer = first_value(row, (answer_field,)) if answer_field else first_value(row, ANSWER_KEYS)
    transform_name = preset.get("answer_transform")
    if transform_name and raw_answer not in (None, ""):
        return ANSWER_TRANSFORMS[transform_name](row, raw_answer)
    return raw_answer


def convert_records(
    name: str,
    ds: Iterable[Dict[str, Any]],
    out_dir: Path,
    default_question: Optional[str] = None,
    preset: Optional[Dict[str, Any]] = None,
) -> None:
    preset = preset or {}
    extra_meta_keys = preset.get("extra_meta_keys", [])
    require_text_fields = tuple(preset.get("require_text_fields") or ())
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    q_file = out_dir / "questions.jsonl"
    meta_file = out_dir / "metadata.jsonl"

    n_written = 0
    with q_file.open("w", encoding="utf-8") as qf, meta_file.open("w", encoding="utf-8") as mf:
        for idx, row in enumerate(ds):
            if idx == 0 and require_text_fields:
                missing = [k for k in require_text_fields if first_value(row, (k,)) in (None, "")]
                if missing:
                    raise ValueError(
                        f"[{name}] required annotation fields missing from HF row: {missing}. "
                        f"Got keys={sorted(row.keys())}. "
                        f"If you used image-only ``MMVP/MMVP``, switch to ``lmms-lab-eval/MMVP`` "
                        f"and re-download with --force-download."
                    )
            image_name = save_image(row, image_dir, idx)
            question_id = _resolve_question_id(row, preset, name, idx)
            prompt = _resolve_prompt(row, preset, default_question)
            record = {"question_id": question_id, "image": image_name, "text": prompt}
            qf.write(json.dumps(record, ensure_ascii=False) + "\n")

            answer = _resolve_answer(row, preset)
            meta_record = {
                "question_id": question_id,
                "answer": answer,
                "source_index": idx,
                "source_keys": sorted(row.keys()),
            }
            for key in extra_meta_keys:
                real_key = key if key in row else next((k for k in row if str(k).lower() == key), None)
                if real_key is not None:
                    meta_record[key] = row[real_key]
            mf.write(json.dumps(meta_record, ensure_ascii=False) + "\n")
            n_written += 1

    print(f"[{name}] wrote {n_written} rows to {q_file} and {meta_file}; images in {image_dir}")


def convert_dataset(
    name: str,
    hf_path: str,
    split: str,
    out_dir: Path,
    cache_dir: Optional[str],
    default_question: Optional[str] = None,
    preset: Optional[Dict[str, Any]] = None,
) -> None:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install datasets first: pip install -e '.[eval]' or pip install datasets") from exc

    ds = load_dataset(hf_path, split=split, cache_dir=cache_dir)
    convert_records(name, ds, out_dir, default_question=default_question, preset=preset)


# Known short-answer tails we may replace when rewriting local questions offline.
_KNOWN_SHORT_ANSWER_SUFFIXES = (
    (
        "Answer the question using a single word or phrase. "
        "Output only the final answer (number, name, or short phrase), with no explanation."
    ),
    "Answer the question using a single word or phrase.",
)


def _strip_short_answer_suffix(text: str) -> str:
    text = text.rstrip()
    for suffix in sorted(_KNOWN_SHORT_ANSWER_SUFFIXES, key=len, reverse=True):
        if text.endswith(suffix):
            return text[: -len(suffix)].rstrip()
    return text


def rewrite_local_prompts(name: str, out_dir: Path, preset: Dict[str, Any]) -> None:
    """Rewrite ``questions.jsonl`` answer suffixes in-place without Hugging Face access.

    Use this when ChartQA (etc.) images/questions already exist on disk but the
    Hub is offline / unreachable.
    """
    q_file = out_dir / "questions.jsonl"
    if not q_file.exists():
        raise SystemExit(f"[{name}] missing {q_file}; cannot rewrite prompts offline.")

    new_suffix = preset.get("answer_suffix") or "Answer the question using a single word or phrase."
    tmp_file = out_dir / "questions.jsonl.tmp"
    n_total = n_rewritten = n_skipped = 0
    with q_file.open("r", encoding="utf-8") as src, tmp_file.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            record = json.loads(line)
            n_total += 1
            text = str(record.get("text", ""))
            # Leave multiple-choice prompts alone.
            if "Answer with the option's letter" in text:
                dst.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_skipped += 1
                continue
            base = _strip_short_answer_suffix(text)
            updated = f"{base}\n{new_suffix}"
            if updated != text:
                n_rewritten += 1
            record["text"] = updated
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp_file.replace(q_file)
    print(
        f"[{name}] rewrite-local-prompts: total={n_total} rewritten={n_rewritten} "
        f"skipped_choice={n_skipped} -> {q_file}"
    )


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
    parser.add_argument(
        "--rewrite-local-prompts",
        action="store_true",
        help="Only rewrite answer_suffix in existing questions.jsonl; no Hub download.",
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
        out_dir = Path(preset["out_dir"])
        if args.rewrite_local_prompts:
            rewrite_local_prompts(name, out_dir, preset)
            continue
        convert_dataset(
            name,
            preset["hf_path"],
            preset["split"],
            out_dir,
            args.cache_dir,
            default_question=args.default_question or preset.get("default_question"),
            preset=preset,
        )


if __name__ == "__main__":
    main()
