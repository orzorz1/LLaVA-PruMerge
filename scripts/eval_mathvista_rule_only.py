#!/usr/bin/env python3
"""Rule-only (no-GPT) MathVista scoring, for comparison against
eval_mathvista_official.py.

This is a standalone script -- it is NOT wired into eval_result.sh / run_all.sh
and does not touch any other file. Run it manually on the same answers.jsonl /
metadata.jsonl to see how much the GPT extraction fallback actually buys over
plain rule-based extraction.

Pipeline (identical to eval_mathvista_official.py) minus the GPT fallback:
  1. extract_answer   -- same rule-based short-circuits, but if none of them
                          fire, the raw model response is used as-is (no GPT
                          call) instead of falling back to an LLM extractor.
  2. normalize_extracted_answer -- verbatim, same as the official script.
  3. safe_equal        -- verbatim, same as the official script.

Usage:
  python scripts/eval_mathvista_rule_only.py \
    --answers-file work_dirs/.../answers.jsonl \
    --metadata-file playground/data/eval/mathvista/metadata.jsonl \
    --metric-out /tmp/mathvista_rule_only.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def get_most_similar(prediction: str, choices: List[str]) -> str:
    distances = [edit_distance(prediction, choice) for choice in choices]
    ind = distances.index(min(distances))
    return choices[ind]


def extract_answer_rule_only(response: str, problem: Dict[str, Any], quick_extract: bool = True) -> str:
    """Same as the official extract_answer, but returns the raw response
    verbatim instead of calling GPT when no rule short-circuits."""
    question_type = problem["question_type"]
    answer_type = problem["answer_type"]
    choices = problem["choices"]

    if response == "":
        return ""

    if question_type == "multi_choice" and response in choices:
        return response

    if answer_type == "integer":
        try:
            return str(int(response))
        except Exception:
            pass

    if answer_type == "float":
        try:
            return str(float(response))
        except Exception:
            pass

    if quick_extract:
        try:
            result = re.search(r'The answer is "(.*)"\.', response)
            if result:
                return result.group(1)
        except Exception:
            pass

    # No GPT fallback: just hand back the raw response and let
    # normalize_extracted_answer's edit-distance matching do its best.
    return response


def normalize_extracted_answer(
    extraction: Any,
    choices: List[str],
    question_type: str,
    answer_type: str,
    precision: Any,
    ignore_empty_extractions: bool = False,
) -> Optional[str]:
    if question_type == "multi_choice":
        if isinstance(extraction, str):
            extraction = extraction.strip()
        else:
            try:
                extraction = str(extraction)
            except Exception:
                extraction = ""

        if ignore_empty_extractions and not extraction:
            return None

        letter = re.findall(r"\(([a-zA-Z])\)", extraction)
        if len(letter) > 0:
            extraction = letter[0].upper()

        sequential_characters = [chr(ord("A") + i) for i in range(len(choices))]

        if extraction in sequential_characters:
            option_index = sequential_characters.index(extraction)
            normalized_extraction = choices[option_index]
        else:
            normalized_extraction = get_most_similar(extraction, choices)
        assert normalized_extraction in choices

    elif answer_type == "integer":
        try:
            normalized_extraction = str(int(float(extraction)))
        except Exception:
            normalized_extraction = None

    elif answer_type == "float":
        try:
            normalized_extraction = str(round(float(extraction), int(precision)))
        except Exception:
            normalized_extraction = None

    elif answer_type == "list":
        try:
            normalized_extraction = str(extraction)
        except Exception:
            normalized_extraction = None

    else:
        normalized_extraction = None

    return normalized_extraction


def safe_equal(prediction: Any, answer: Any) -> bool:
    try:
        return prediction == answer
    except Exception:
        return False


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers-file", required=True)
    parser.add_argument("--metadata-file", required=True)
    parser.add_argument("--metric-out", default=None)
    parser.add_argument(
        "--no-quick-extract",
        action="store_true",
        help="Disable the rule-based quick extraction shortcut (on by default).",
    )
    parser.add_argument("--ignore-empty-extractions", action="store_true")
    args = parser.parse_args()

    answers = {str(row["question_id"]): row for row in load_jsonl(args.answers_file)}
    metadata = {str(row["question_id"]): row for row in load_jsonl(args.metadata_file)}

    total = 0
    correct = 0
    missing = 0
    details = []
    per_type: Dict[str, Dict[str, int]] = {}

    for qid, meta in metadata.items():
        answer = meta.get("answer")
        if answer is None or answer == "":
            continue
        total += 1

        problem = {
            "question_type": meta.get("question_type"),
            "answer_type": meta.get("answer_type"),
            "choices": meta.get("choices") or [],
            "precision": meta.get("precision") if meta.get("precision") is not None else 0,
            "query": meta.get("query", ""),
            "pid": meta.get("pid", qid),
        }

        pred_row = answers.get(qid)
        if pred_row is None:
            missing += 1
            response = ""
        else:
            response = pred_row.get("text", "") or ""

        extraction = extract_answer_rule_only(response, problem, quick_extract=not args.no_quick_extract)
        prediction = normalize_extracted_answer(
            extraction,
            problem["choices"],
            problem["question_type"],
            problem["answer_type"],
            problem["precision"],
            ignore_empty_extractions=args.ignore_empty_extractions,
        )
        ok = safe_equal(prediction, answer)
        correct += int(ok)

        qtype = str(problem["question_type"])
        bucket = per_type.setdefault(qtype, {"correct": 0, "total": 0})
        bucket["total"] += 1
        bucket["correct"] += int(ok)

        details.append(
            {
                "question_id": qid,
                "response": response,
                "extraction": extraction,
                "prediction": prediction,
                "answer": answer,
                "correct": ok,
            }
        )

    result = {
        "total": total,
        "correct": correct,
        "missing_predictions": missing,
        "accuracy": correct / total if total else 0.0,
        "by_question_type": {
            k: {"correct": v["correct"], "total": v["total"], "accuracy": v["correct"] / v["total"] if v["total"] else 0.0}
            for k, v in per_type.items()
        },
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
