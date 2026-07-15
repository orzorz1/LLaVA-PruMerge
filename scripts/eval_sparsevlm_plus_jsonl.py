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
    prediction = prediction.strip()
    target = target.strip()
    # Common decode/prefix artifacts from chatty models.
    if prediction.startswith(":"):
        prediction = prediction.lstrip(":").strip()
    prediction_float = _to_float(prediction)
    target_float = _to_float(target)
    if prediction_float is not None and target_float:
        relative_change = abs(prediction_float - target_float) / abs(target_float)
        return relative_change <= max_relative_change
    return prediction.lower() == target.lower()


def answer_candidates(answer):
    if answer is None:
        return []
    if isinstance(answer, (list, tuple, set)):
        return [str(item) for item in answer if item is not None and str(item).strip() != ""]
    if str(answer).strip() == "":
        return []
    return [str(answer)]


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
    gt_candidates = answer_candidates(gt)
    if not gt_candidates:
        return False, pred

    if dataset_name == "chartqa":
        return any(relaxed_correctness(pred.strip(), target.strip()) for target in gt_candidates), pred

    if dataset_name in {"mmstar", "ai2d", "mmvp"}:
        pred_letter = extract_mcq_letter(pred)
        gt_letters = [extract_mcq_letter(target) for target in gt_candidates]
        gt_letters = [letter for letter in gt_letters if letter and len(letter) == 1 and letter.isalpha()]
        if gt_letters:
            return pred_letter in gt_letters, pred_letter
        # Fall through if GT is not a letter.

    ok = any(
        normalize_text(pred) == normalize_text(target) or normalize_choice(pred) == normalize_choice(target)
        for target in gt_candidates
    )
    return ok, pred


def _mmvp_pair_id(question_id: str):
    try:
        idx = int(str(question_id))
    except (TypeError, ValueError):
        return None
    if idx <= 0:
        return None
    return (idx + 1) // 2


def _mmvp_pair_accuracy(details):
    pairs = {}
    for item in details:
        pair_id = _mmvp_pair_id(item["question_id"])
        if pair_id is None:
            return None, []
        pairs.setdefault(pair_id, []).append(item)

    pair_details = []
    for pair_id in sorted(pairs):
        items = sorted(pairs[pair_id], key=lambda row: int(str(row["question_id"])))
        if len(items) != 2:
            return None, []
        correct = all(bool(item["correct"]) for item in items)
        pair_details.append(
            {
                "pair_id": str(pair_id),
                "question_ids": [str(item["question_id"]) for item in items],
                "predictions": [item["prediction"] for item in items],
                "scored_predictions": [item["scored_prediction"] for item in items],
                "answers": [item["answer"] for item in items],
                "correct": correct,
            }
        )
    return (sum(item["correct"] for item in pair_details) / len(pair_details) if pair_details else 0.0), pair_details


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
        if not answer_candidates(gt):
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

    single_question_accuracy = correct / total if total else 0.0
    result = {
        "total": total,
        "correct": correct,
        "missing_predictions": missing,
        "accuracy": single_question_accuracy,
        "dataset_name": dataset_name or None,
    }
    pair_details = None
    if dataset_name == "mmvp":
        pair_accuracy, pair_details = _mmvp_pair_accuracy(details)
        if pair_accuracy is not None:
            pair_total = len(pair_details)
            pair_correct = sum(item["correct"] for item in pair_details)
            result.update(
                {
                    "total_questions": total,
                    "correct_questions": correct,
                    "single_question_accuracy": single_question_accuracy,
                    "total": pair_total,
                    "correct": pair_correct,
                    "accuracy": pair_accuracy,
                    "metric": "paired_accuracy",
                }
            )
        else:
            result["metric"] = "single_question_accuracy"
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.metric_out:
        out_path = Path(args.metric_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": result, "details": details}
        if pair_details is not None:
            payload["pair_details"] = pair_details
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
