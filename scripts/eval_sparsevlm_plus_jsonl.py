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


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers-file", required=True)
    parser.add_argument("--metadata-file", required=True)
    parser.add_argument("--metric-out", default=None)
    args = parser.parse_args()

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
        else:
            pred = pred_row.get("text", "")
            ok = normalize_text(pred) == normalize_text(gt) or normalize_choice(pred) == normalize_choice(gt)
        correct += int(ok)
        details.append({"question_id": qid, "prediction": pred, "answer": gt, "correct": ok})

    result = {
        "total": total,
        "correct": correct,
        "missing_predictions": missing,
        "accuracy": correct / total if total else 0.0,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.metric_out:
        out_path = Path(args.metric_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"summary": result, "details": details}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
