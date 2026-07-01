#!/usr/bin/env python
"""Download/cache MMMU and optionally dump local answer metadata."""

import argparse
import os
import sys

try:
    from llava.eval.mmmu_utils import build_answer_dict_from_dataset, load_mmmu_dataset, parse_subjects, save_json
except ModuleNotFoundError as exc:
    if exc.name not in {"llava", "transformers"}:
        raise
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "llava", "eval"))
    from mmmu_utils import build_answer_dict_from_dataset, load_mmmu_dataset, parse_subjects, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="MMMU/MMMU")
    parser.add_argument("--cache-dir", type=str, default="./playground/data/eval/mmmu/hf_cache")
    parser.add_argument("--splits", type=str, default="validation,test", help="Comma-separated: dev,validation,test.")
    parser.add_argument("--subjects", type=str, default="ALL")
    parser.add_argument("--answer-dir", type=str, default="./playground/data/eval/mmmu")
    parser.add_argument("--write-answer-dicts", action="store_true")
    args = parser.parse_args()

    subjects = parse_subjects(args.subjects)
    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.answer_dir, exist_ok=True)

    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        print(f"[MMMU] caching split={split} subjects={len(subjects)} cache_dir={args.cache_dir}")
        dataset = load_mmmu_dataset(args.data_path, split, subjects, cache_dir=args.cache_dir)
        print(f"[MMMU] loaded {len(dataset)} samples")
        if args.write_answer_dicts:
            answer_path = os.path.join(args.answer_dir, f"answer_dict_{split}.json")
            save_json(answer_path, build_answer_dict_from_dataset(dataset))
            print(f"[MMMU] wrote {answer_path}")


if __name__ == "__main__":
    main()
