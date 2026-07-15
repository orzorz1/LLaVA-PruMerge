#!/usr/bin/env python3
"""Official-aligned MathVista scoring for converted SparseVLM+ jsonl outputs.

This replicates the official ``lupantech/MathVista`` evaluation pipeline so the
numbers are comparable to the official leaderboard:

  1. ``extract_answer``  -- rule-based short-circuits + GPT extraction fallback
     (``evaluation/extract_answer.py`` + ``evaluation/prompts/ext_ans.py``)
  2. ``normalize_extracted_answer`` -- map to the required answer format
     (``evaluation/calculate_score.py``)
  3. ``safe_equal`` -- final comparison against the ground truth answer

Inputs are the repo's standard artifacts:
  --answers-file   answers.jsonl  (question_id -> text  == model response)
  --metadata-file  metadata.jsonl (question_id -> answer/question_type/
                    answer_type/choices/precision/query/pid)

The GPT extraction step uses the standard OpenAI client. ``OPENAI_API_KEY`` is
required (the script exits immediately if it is unset), with optional
``OPENAI_BASE_URL`` and ``OPENAI_MODEL`` (default ``gpt-4o-mini``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Official answer-extraction demo prompt (verbatim from
# lupantech/MathVista evaluation/prompts/ext_ans.py)
# ---------------------------------------------------------------------------
DEMO_PROMPT = """
Please read the following example. Then extract the answer from the model response and type it at the end of the prompt.

Hint: Please answer the question requiring an integer answer and provide the final value, e.g., 1, 2, 3, at the end.
Question: Which number is missing?

Model response: The number missing in the sequence is 14.

Extracted answer: 14

Hint: Please answer the question requiring a floating-point number with one decimal place and provide the final value, e.g., 1.2, 1.3, 1.4, at the end.
Question: What is the fraction of females facing the camera?

Model response: The fraction of females facing the camera is 0.6, which means that six out of ten females in the group are facing the camera.

Extracted answer: 0.6

Hint: Please answer the question requiring a floating-point number with two decimal places and provide the final value, e.g., 1.23, 1.34, 1.45, at the end.
Question: How much money does Luca need to buy a sour apple candy and a butterscotch candy? (Unit: $)

Model response: Luca needs $1.45 to buy a sour apple candy and a butterscotch candy.

Extracted answer: 1.45

Hint: Please answer the question requiring a Python list as an answer and provide the final list, e.g., [1, 2, 3], [1.2, 1.3, 1.4], at the end.
Question: Between which two years does the line  graph saw its maximum peak?

Model response: The line graph saw its maximum peak between 2007 and 2008.

Extracted answer: [2007, 2008]

Hint: Please answer the question and provide the correct option letter, e.g., A, B, C, D, at the end.
Question: What fraction of the shape is blue?\nChoices:\n(A) 3/11\n(B) 8/11\n(C) 6/11\n(D) 3/5

Model response: The correct answer is (B) 8/11.

Extracted answer: B
"""


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (pure Python, avoids a compiled dependency)."""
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
    """Choice with the smallest edit distance to ``prediction`` (official)."""
    distances = [edit_distance(prediction, choice) for choice in choices]
    ind = distances.index(min(distances))
    return choices[ind]


class GPTExtractor:
    """Minimal OpenAI text client mirroring the official models/gpt.py path."""

    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 1024, patience: int = 3):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise SystemExit("Install openai first: pip install -e '.[eval]' or pip install openai") from exc

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit(
                "OPENAI_API_KEY is required for MathVista official answer extraction. "
                "Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL / OPENAI_MODEL) and rerun."
            )
        base_url = os.environ.get("OPENAI_BASE_URL") or None
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.patience = patience

    def get_response(self, user_prompt: str) -> str:
        patience = self.patience
        max_tokens = self.max_tokens
        messages = [{"role": "user", "content": user_prompt}]
        while patience > 0:
            patience -= 1
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=max_tokens,
                    n=1,
                )
                prediction = response.choices[0].message.content
                if prediction:
                    return prediction.strip()
            except Exception as exc:  # noqa: BLE001 - mirror official resilience
                print(f"[mathvista][extract][WARN] {exc}")
                if "Please reduce the length of the messages or completion" in str(exc):
                    max_tokens = int(max_tokens * 0.9)
                    if max_tokens < 8:
                        return ""
                time.sleep(1)
        return ""


def create_test_prompt(demo_prompt: str, query: str, response: str) -> str:
    demo_prompt = demo_prompt.strip()
    test_prompt = f"{query}\n\n{response}"
    return f"{demo_prompt}\n\n{test_prompt}\n\nExtracted answer: "


def extract_answer(model: GPTExtractor, response: str, problem: Dict[str, Any], quick_extract: bool = True) -> str:
    """Verbatim port of the official extract_answer (evaluation/extract_answer.py)."""
    question_type = problem["question_type"]
    answer_type = problem["answer_type"]
    choices = problem["choices"]
    query = problem["query"]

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
        # The answer is "text". -> "text"
        try:
            result = re.search(r'The answer is "(.*)"\.', response)
            if result:
                return result.group(1)
        except Exception:
            pass

    # general extraction via GPT
    try:
        full_prompt = create_test_prompt(DEMO_PROMPT, query, response)
        return model.get_response(user_prompt=full_prompt)
    except Exception as exc:  # noqa: BLE001
        print(f"[mathvista][extract][WARN] failed for pid={problem.get('pid')}: {exc}")
    return ""


def normalize_extracted_answer(
    extraction: Any,
    choices: List[str],
    question_type: str,
    answer_type: str,
    precision: Any,
    ignore_empty_extractions: bool = False,
) -> Optional[str]:
    """Verbatim port of the official normalize_extracted_answer."""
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

        # extract "A" from "(A) text"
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
        "--openai-model",
        default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        help="OpenAI model for the answer-extraction fallback.",
    )
    parser.add_argument(
        "--no-quick-extract",
        action="store_true",
        help="Disable the rule-based quick extraction shortcut (official --quick_extract is on here by default).",
    )
    parser.add_argument("--ignore-empty-extractions", action="store_true")
    parser.add_argument(
        "--extract-workers",
        type=int,
        default=int(os.environ.get("MATHVISTA_EXTRACT_WORKERS", 50)),
        help="Concurrent GPT extraction requests (rule-based short-circuits never hit the API).",
    )
    args = parser.parse_args()

    # Validate the OpenAI client up front so behaviour is deterministic even when
    # no sample actually reaches the GPT fallback.
    model = GPTExtractor(model=args.openai_model)

    answers = {str(row["question_id"]): row for row in load_jsonl(args.answers_file)}
    metadata = {str(row["question_id"]): row for row in load_jsonl(args.metadata_file)}

    total = 0
    correct = 0
    missing = 0
    details = []
    per_type: Dict[str, Dict[str, int]] = {}

    tasks = []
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
        tasks.append((qid, problem, response, answer))

    # Extraction is the only network-bound step; run it concurrently while
    # keeping input order (pool.map preserves ordering), then score serially.
    with ThreadPoolExecutor(max_workers=max(1, args.extract_workers)) as pool:
        extractions = list(
            pool.map(
                lambda t: extract_answer(model, t[2], t[1], quick_extract=not args.no_quick_extract),
                tasks,
            )
        )

    for (qid, problem, response, answer), extraction in zip(tasks, extractions):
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
