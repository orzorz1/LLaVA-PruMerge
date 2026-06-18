"""MMBench 本地评测（支持 CircularEval + L3 宏平均，与 OpenCompass 口径对齐）。

用法：
  python scripts/eval_mmbench_local.py \\
    --tsv playground/data/eval/mmbench/mmbench_dev_20230712.tsv \\
    --result playground/data/eval/mmbench/answers/mmbench_dev_20230712/YOUR_EXPERIMENT.jsonl

也可以直接传 xlsx：
  python scripts/eval_mmbench_local.py \\
    --tsv playground/data/eval/mmbench/mmbench_dev_20230712.tsv \\
    --xlsx playground/data/eval/mmbench/answers_upload/mmbench_dev_20230712/YOUR_EXPERIMENT.xlsx

说明：
  - legacy dev TSV（如 mmbench_dev_20230712）常含 ~4377 行，是 CircularEval 展开后的多次选项置换。
  - **推荐主指标**：CircularEval（同一 image 的所有 pass 全对才算对）+ 20 个 L3 category 宏平均。
  - 1-pass 逐行准确率仅作参考，不可与论文 Table 直接对比。
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

import pandas as pd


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


def load_predictions(result: str | None, xlsx: str | None) -> dict[int, str | None]:
    preds: dict[int, str | None] = {}
    if result:
        with open(result) as f:
            for line in f:
                obj = json.loads(line)
                preds[obj["question_id"]] = extract_option(obj["text"])
    else:
        df = pd.read_excel(xlsx)
        df = df.dropna(subset=["index"])
        for _, row in df.iterrows():
            preds[int(row["index"])] = extract_option(str(row["prediction"]))
    return preds


def build_merged_df(tsv: pd.DataFrame, preds: dict[int, str | None]) -> pd.DataFrame:
    merged = tsv.copy()
    merged["pred"] = merged["index"].map(preds)
    merged["parsed"] = merged["pred"].notna()
    merged["correct"] = merged["parsed"] & (merged["pred"] == merged["answer"])
    return merged


def category_macro_accuracy(
    groups: pd.DataFrame,
    cat_col: str,
) -> tuple[float, dict[str, tuple[int, int, float]]]:
    """按 category 统计：每组全对计 1 分。"""
    cat_correct: dict[str, int] = defaultdict(int)
    cat_total: dict[str, int] = defaultdict(int)
    for _, row in groups.iterrows():
        cat = row[cat_col]
        cat_total[cat] += 1
        if row["all_correct"]:
            cat_correct[cat] += 1

    breakdown: dict[str, tuple[int, int, float]] = {}
    accs: list[float] = []
    for cat in sorted(cat_total):
        c, t = cat_correct[cat], cat_total[cat]
        acc = c / t * 100 if t else 0.0
        breakdown[cat] = (c, t, acc)
        accs.append(acc)
    overall = sum(accs) / len(accs) if accs else 0.0
    return overall, breakdown


def eval_circular(
    merged: pd.DataFrame,
    group_col: str,
    cat_col: str,
) -> tuple[int, float, float, dict[str, tuple[int, int, float]], dict[str, tuple[int, int, float]] | None]:
    grouped = (
        merged.groupby(group_col, sort=False)
        .agg(
            all_correct=("correct", "all"),
            n_passes=("index", "count"),
            parsed=("parsed", "all"),
        )
        .reset_index()
    )
    meta_cols = [group_col, cat_col]
    if "l2-category" in merged.columns:
        meta_cols.append("l2-category")
    grouped = grouped.merge(
        merged.drop_duplicates(group_col, keep="first")[meta_cols],
        on=group_col,
        how="left",
    )
    n_groups = len(grouped)
    circular_acc = grouped["all_correct"].mean() * 100 if n_groups else 0.0

    l3_overall, l3_breakdown = category_macro_accuracy(grouped, cat_col)
    l2_overall, l2_breakdown = None, None
    if "l2-category" in grouped.columns:
        l2_overall, l2_breakdown = category_macro_accuracy(grouped, "l2-category")
    return n_groups, circular_acc, l3_overall, l3_breakdown, l2_overall, l2_breakdown


def row_level_macro(
    merged: pd.DataFrame,
    cat_col: str,
) -> tuple[float, dict[str, tuple[int, int, float]]]:
    cat_correct: dict[str, int] = defaultdict(int)
    cat_total: dict[str, int] = defaultdict(int)
    for _, row in merged.iterrows():
        cat = row[cat_col]
        cat_total[cat] += 1
        if row["correct"]:
            cat_correct[cat] += 1

    breakdown: dict[str, tuple[int, int, float]] = {}
    accs: list[float] = []
    for cat in sorted(cat_total):
        c, t = cat_correct[cat], cat_total[cat]
        acc = c / t * 100 if t else 0.0
        breakdown[cat] = (c, t, acc)
        accs.append(acc)
    macro = sum(accs) / len(accs) if accs else 0.0
    return macro, breakdown


def eval_1pass(
    merged: pd.DataFrame,
    cat_col: str,
) -> tuple[float, float, int, int, dict[str, tuple[int, int, float]], float | None, dict[str, tuple[int, int, float]] | None]:
    total = len(merged)
    unparsed = int((~merged["parsed"]).sum())
    simple_acc = merged["correct"].sum() / total * 100 if total else 0.0
    l3_macro, l3_breakdown = row_level_macro(merged, cat_col)

    l2_macro, l2_breakdown = None, None
    if "l2-category" in merged.columns:
        l2_macro, l2_breakdown = row_level_macro(merged, "l2-category")
    return simple_acc, l3_macro, total, unparsed, l3_breakdown, l2_macro, l2_breakdown


def print_breakdown(title: str, breakdown: dict[str, tuple[int, int, float]]) -> None:
    print(f"\n  {title}")
    print(f"  {'Category':<50s} {'Acc':>8s}  {'Correct':>7s} / {'Total':>5s}")
    print(f"  {'-'*50} {'-'*8}  {'-'*7}   {'-'*5}")
    for cat, (c, t, acc) in breakdown.items():
        print(f"  {cat:<50s} {acc:>7.2f}%  {c:>7d} / {t:>5d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", required=True, help="MMBench TSV（含 answer / category / image）")
    parser.add_argument("--result", default=None, help="模型预测 jsonl")
    parser.add_argument("--xlsx", default=None, help="模型预测 xlsx（与 --result 二选一）")
    parser.add_argument(
        "--group-by",
        default="image",
        help="CircularEval 分组列，legacy dev 默认 image（默认: image）",
    )
    parser.add_argument(
        "--show-1pass",
        action="store_true",
        help="额外打印 1-pass 参考指标（默认只打印 CircularEval）",
    )
    args = parser.parse_args()

    if not args.result and not args.xlsx:
        parser.error("需要 --result 或 --xlsx 之一")
    if args.group_by not in pd.read_table(args.tsv, nrows=0).columns:
        parser.error(f"TSV 中不存在分组列: {args.group_by}")

    tsv = pd.read_table(args.tsv)
    if "category" not in tsv.columns:
        parser.error("TSV 缺少 category 列，无法计算 L3 宏平均")
    if args.group_by not in tsv.columns:
        parser.error(f"TSV 缺少分组列: {args.group_by}")

    preds = load_predictions(args.result, args.xlsx)
    merged = build_merged_df(tsv, preds)

    n_groups, circ_acc, l3_circ_macro, l3_circ_bd, l2_circ_macro, l2_circ_bd = eval_circular(
        merged, args.group_by, "category"
    )
    simple_acc, l3_1pass_macro, total, unparsed, l3_1pass_bd, l2_1pass_macro, l2_1pass_bd = eval_1pass(
        merged, "category"
    )

    result_path = args.result or args.xlsx
    print(f"\n{'='*60}")
    print("  MMBench Local Evaluation")
    print(f"  TSV: {args.tsv}")
    print(f"  Result: {result_path}")
    print(f"{'='*60}")
    print(f"  Rows (circular-expanded): {total}  |  Unparsed: {unparsed}")
    print(f"  Circular groups ({args.group_by}): {n_groups}")
    print()
    print("  >>> Primary (compare with papers / OpenCompass) <<<")
    print(f"  CircularEval accuracy: {circ_acc:.2f}%")
    print(f"  L3 macro avg ({len(l3_circ_bd)} categories, CircularEval): {l3_circ_macro:.2f}%")
    if l2_circ_macro is not None:
        print(f"  L2 macro avg ({len(l2_circ_bd)} categories, CircularEval): {l2_circ_macro:.2f}%")

    print_breakdown("L3 breakdown (CircularEval)", l3_circ_bd)
    if l2_circ_bd is not None:
        print_breakdown("L2 breakdown (CircularEval)", l2_circ_bd)

    if args.show_1pass:
        print(f"\n  {'='*60}")
        print("  Reference only (1-pass, NOT for paper comparison)")
        print(f"  1-pass simple accuracy: {simple_acc:.2f}%")
        print(f"  L3 macro avg (1-pass): {l3_1pass_macro:.2f}%")
        if l2_1pass_macro is not None:
            print(f"  L2 macro avg (1-pass): {l2_1pass_macro:.2f}%")
        print_breakdown("L3 breakdown (1-pass)", l3_1pass_bd)
    print()


if __name__ == "__main__":
    main()
