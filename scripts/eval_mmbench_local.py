"""MMBench 本地评测脚本（按 Level-3 能力维度平均）。

用法：
  python scripts/eval_mmbench_local.py \
    --tsv playground/data/eval/mmbench/mmbench_dev_20230712.tsv \
    --result playground/data/eval/mmbench/answers/mmbench_dev_20230712/YOUR_EXPERIMENT.jsonl

也可以直接传 xlsx：
  python scripts/eval_mmbench_local.py \
    --tsv playground/data/eval/mmbench/mmbench_dev_20230712.tsv \
    --xlsx playground/data/eval/mmbench/answers_upload/mmbench_dev_20230712/YOUR_EXPERIMENT.xlsx
"""
import argparse
import json
import re
import pandas as pd
from collections import defaultdict


def extract_option(pred: str) -> str | None:
    if not isinstance(pred, str) or not pred.strip():
        return None
    pred = pred.strip()
    if pred in ("A", "B", "C", "D"):
        return pred
    m = re.match(r"^([A-D])[\.\,\s\:\)]", pred)
    if m:
        return m.group(1)
    found = re.findall(r"\b([A-D])\b", pred)
    if len(found) == 1:
        return found[0]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", required=True, help="原始 MMBench TSV（含 category / l2-category）")
    parser.add_argument("--result", default=None, help="模型预测 jsonl")
    parser.add_argument("--xlsx", default=None, help="模型预测 xlsx（与 --result 二选一）")
    args = parser.parse_args()

    if not args.result and not args.xlsx:
        parser.error("需要 --result 或 --xlsx 之一")

    # ---- 读 TSV，拿 category ----
    tsv = pd.read_table(args.tsv)
    cat_col = "l2-category" if "l2-category" in tsv.columns else "category"
    cat_map = dict(zip(tsv["index"], tsv[cat_col]))
    answer_map = dict(zip(tsv["index"], tsv["answer"]))

    # ---- 读预测 ----
    preds = {}
    if args.result:
        with open(args.result) as f:
            for line in f:
                obj = json.loads(line)
                qid = obj["question_id"]
                preds[qid] = extract_option(obj["text"])
    else:
        df = pd.read_excel(args.xlsx)
        df = df.dropna(subset=["index"])
        for _, row in df.iterrows():
            qid = int(row["index"])
            preds[qid] = extract_option(str(row["prediction"]))

    # ---- 按 L3 category 分组计算准确率 ----
    cat_correct = defaultdict(int)
    cat_total = defaultdict(int)
    total_correct = 0
    total_count = 0
    unparsed = 0

    for qid, gt in answer_map.items():
        if qid not in preds:
            continue
        cat = cat_map.get(qid, "Unknown")
        pred = preds[qid]
        total_count += 1
        if pred is None:
            unparsed += 1
            cat_total[cat] += 1
            continue
        cat_total[cat] += 1
        if pred == gt:
            cat_correct[cat] += 1
            total_correct += 1

    # ---- 输出 ----
    print(f"\n{'='*60}")
    print(f"  MMBench Evaluation ({cat_col})")
    print(f"{'='*60}")
    print(f"  Total matched: {total_count}  |  Unparsed: {unparsed}")
    print(f"  Simple accuracy: {total_correct}/{total_count} = {total_correct/total_count*100:.2f}%")
    print()

    l3_accs = []
    l2_groups = defaultdict(list)

    L2_MAP = {
        "Coarse Perception": "CP",
        "Fine-Grained Perception (Single-Instance)": "FP-S",
        "Fine-Grained Perception (Cross-Instance)": "FP-C",
        "Logic Reasoning": "LR",
        "Attribute Reasoning": "AR",
        "Relation Reasoning": "RR",
    }

    print(f"  {'Category':<50s} {'Acc':>8s}  {'Correct':>7s} / {'Total':>5s}")
    print(f"  {'-'*50} {'-'*8}  {'-'*7}   {'-'*5}")

    for cat in sorted(cat_total.keys()):
        c = cat_correct[cat]
        t = cat_total[cat]
        acc = c / t * 100 if t > 0 else 0
        l3_accs.append(acc)
        print(f"  {cat:<50s} {acc:>7.2f}%  {c:>7d} / {t:>5d}")

        matched_l2 = None
        for l2_name in L2_MAP:
            if l2_name.lower() in cat.lower() or cat.lower() in l2_name.lower():
                matched_l2 = l2_name
                break
        if matched_l2:
            l2_groups[matched_l2].append(acc)

    overall = sum(l3_accs) / len(l3_accs) if l3_accs else 0
    print(f"\n  {'='*60}")
    print(f"  Overall (avg of {len(l3_accs)} L3 categories): {overall:.2f}%")

    if l2_groups:
        print(f"\n  Level-2 Scores:")
        for l2_name, short in L2_MAP.items():
            if l2_name in l2_groups:
                avg = sum(l2_groups[l2_name]) / len(l2_groups[l2_name])
                print(f"    {short:<6s} ({l2_name}): {avg:.2f}%")
    print()


if __name__ == "__main__":
    main()
