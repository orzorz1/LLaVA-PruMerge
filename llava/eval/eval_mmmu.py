"""Local MMMU evaluator for prediction JSON files."""

import argparse
import os
import sys

try:
    from llava.eval.mmmu_utils import (
        build_answer_dict_from_dataset,
        evaluate_predictions,
        load_json,
        load_mmmu_dataset,
        parse_subjects,
        save_json,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {"llava", "transformers"}:
        raise
    sys.path.insert(0, os.path.dirname(__file__))
    from mmmu_utils import (
        build_answer_dict_from_dataset,
        evaluate_predictions,
        load_json,
        load_mmmu_dataset,
        parse_subjects,
        save_json,
    )


def load_answer_dict(args):
    if args.answer_path:
        answer_dict = load_json(args.answer_path)
        normalized = {}
        for data_id, value in answer_dict.items():
            if isinstance(value, dict) and "ground_truth" in value:
                value.setdefault("category", "_".join(data_id.split("_")[1:-1]))
                normalized[data_id] = value
            else:
                normalized[data_id] = {
                    "question_type": "multiple-choice" if str(value).strip().upper() in ["A", "B", "C", "D", "E"] else "short-answer",
                    "ground_truth": value,
                    "category": "_".join(data_id.split("_")[1:-1]),
                }
        return normalized

    subjects = parse_subjects(args.subjects)
    dataset = load_mmmu_dataset(args.data_path, args.split, subjects, cache_dir=args.cache_dir)
    return build_answer_dict_from_dataset(dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-path", type=str, required=True, help="Prediction JSON from model_vqa_mmmu_diff.py.")
    parser.add_argument("--answer-path", type=str, default=None, help="Optional answer metadata JSON.")
    parser.add_argument("--data-path", type=str, default="MMMU/MMMU")
    parser.add_argument("--split", type=str, default="validation", choices=("dev", "validation", "test"))
    parser.add_argument("--subjects", type=str, default="ALL")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--result-path", type=str, default=None)
    args = parser.parse_args()

    predictions = load_json(args.output_path)
    answer_dict = load_answer_dict(args)
    result = evaluate_predictions(predictions, answer_dict)

    for name, metric in result["summary"].items():
        print(f"{name}: num={metric['num']} acc={metric['acc']}")

    if args.result_path:
        os.makedirs(os.path.dirname(args.result_path) or ".", exist_ok=True)
        save_json(args.result_path, result)


if __name__ == "__main__":
    main()
