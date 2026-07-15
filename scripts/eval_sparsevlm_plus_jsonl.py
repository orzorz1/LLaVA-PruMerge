#!/usr/bin/env python3
"""Lightweight local scoring for converted SparseVLM+ jsonl datasets."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def normalize_text(text):
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[\"'`]+|[\"'`]+$", "", text)
    return text


def normalize_choice(text):
    text = normalize_text(text)
    match = re.search(r"\b([a-h])\b", text)
    if match:
        return match.group(1)
    match = re.match(r"^([a-h])[\.\)]", text)
    if match:
        return match.group(1)
    return text


def extract_mcq_letter(text, choices=("A", "B", "C", "D", "E", "F", "G", "H")):
    """Stronger MCQ letter extraction, closer to lmms-eval / MMMU-style parsers.

    Prefer explicit answer patterns before falling back to a bare letter match.
    """
    if text is None:
        return ""
    raw = str(text).strip()
    if not raw:
        return ""

    choice_set = {c.upper() for c in choices}
    choice_class = "".join(sorted(choice_set))

    # Already a clean letter.
    if raw.upper() in choice_set:
        return raw.upper()

    patterns = [
        rf"(?:answer|option|choice)\s*(?:is|:)?\s*[\(\[]?([{choice_class}])\b",
        rf"\bANSWER\s*:\s*[\(\[]?([{choice_class}])\b",
        rf"(?:^|\n)\s*[\(\[]?([{choice_class}])[\)\].:\s]*\s*$",
        rf"(?:^|\n)\s*[\(\[]?([{choice_class}])[\)\].:\s]",
        rf"\b([{choice_class}])\s*(?:is\s+(?:the\s+)?(?:correct|right)\s+answer)\b",
        rf"[\(\[]([{choice_class}])[\)\]]",
    ]
    for pattern in patterns:
        match = re.search(pattern, raw, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            letter = match.group(1).upper()
            if letter in choice_set:
                return letter

    # Last resort: first standalone letter token.
    match = re.search(rf"\b([{choice_class}])\b", raw, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return raw


def _to_float(text):
    text = text.strip()
    try:
        if text.endswith("%"):
            return float(text.rstrip("%")) / 100.0
        return float(text)
    except ValueError:
        return None


def relaxed_correctness(prediction, target, max_relative_change=0.05):
    """Official ChartQA metric (Masry et al. 2022): numeric answers tolerate a
    5% relative error; non-numeric answers require an exact case-insensitive
    match. Ported verbatim from lmms-eval's chartqa utils.
    """
    prediction_float = _to_float(prediction)
    target_float = _to_float(target)
    if prediction_float is not None and target_float:
        relative_change = abs(prediction_float - target_float) / abs(target_float)
        return relative_change <= max_relative_change
    return prediction.lower() == target.lower()


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def score_prediction(pred, gt, dataset_name: str):
    dataset_name = (dataset_name or "").strip().lower()
    pred = "" if pred is None else str(pred)
    gt = "" if gt is None else str(gt)

    if dataset_name == "chartqa":
        return relaxed_correctness(pred.strip(), gt.strip()), pred

    if dataset_name in {"mmstar", "ai2d", "mmvp"}:
        pred_letter = extract_mcq_letter(pred)
        gt_letter = extract_mcq_letter(gt)
        if gt_letter and len(gt_letter) == 1 and gt_letter.isalpha():
            return pred_letter == gt_letter, pred_letter
        # Fall through if GT is not a letter.

    ok = normalize_text(pred) == normalize_text(gt) or normalize_choice(pred) == normalize_choice(gt)
    return ok, pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers-file", required=True)
    parser.add_argument("--metadata-file", required=True)
    parser.add_argument("--metric-out", default=None)
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Dataset-specific scoring. chartqa uses relaxed accuracy; "
        "mmstar/ai2d/mmvp use stronger MCQ letter extraction.",
    )
    args = parser.parse_args()
    dataset_name = (args.dataset_name or "").strip().lower()

    answers = {str(row["question_id"]): row for row in load_jsonl(args.answers_file)}
    metadata = {str(row["question_id"]): row for row in load_jsonl(args.metadata_file)}

    total = 0
    correct = 0
    missing = 0
    details = []
    for qid, meta in metadata.items():
        gt = meta.get("answer")
        if gt is None or gt == "":
            continue
        total += 1
        pred_row = answers.get(qid)
        if pred_row is None:
            missing += 1
            ok = False
            pred = ""
            scored_pred = ""
        else:
            pred = pred_row.get("text", "")
            ok, scored_pred = score_prediction(pred, gt, dataset_name)
        correct += int(ok)
        details.append(
            {
                "question_id": qid,
                "prediction": pred,
                "scored_prediction": scored_pred,
                "answer": gt,
                "correct": ok,
            }
        )

    result = {
        "total": total,
        "correct": correct,
        "missing_predictions": missing,
        "accuracy": correct / total if total else 0.0,
        "dataset_name": dataset_name or None,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.metric_out:
        out_path = Path(args.metric_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"summary": result, "details": details}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
