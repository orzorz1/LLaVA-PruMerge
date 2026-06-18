#!/usr/bin/env python3
"""Draw a bump chart from importance reranking JSON.

Default behavior:
- Read `importance_reranking_best_so_far.json` in the same directory.
- Keep only tokens with `kept_in_stage2 = true`.
- Draw a bump chart from Stage 1 rank to Stage 2 rank.

Usage:
  python draw_bump_chart_from_json.py
  python draw_bump_chart_from_json.py importance_reranking_best_so_far.json
  python draw_bump_chart_from_json.py importance_reranking_best_so_far.json --all
"""

from __future__ import annotations

import json
import os
import sys


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _svg_escape(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _choose_points(record: dict, keep_all: bool):
    points = record["points"]
    if keep_all:
        return sorted(points, key=lambda p: (p["stage2_rank"], p["stage1_rank"]))
    kept = [p for p in points if p.get("kept_in_stage2")]
    return sorted(kept, key=lambda p: (p["stage2_rank"], p["stage1_rank"]))


def _draw_bump_chart(record: dict, out_path: str, *, keep_all: bool) -> None:
    points = _choose_points(record, keep_all=keep_all)
    n = len(points)
    if n == 0:
        raise ValueError("No points available to draw.")

    width, height = 1080, 920
    left, right, top, bottom = 220, 220, 100, 80
    plot_h = height - top - bottom
    x1 = left
    x2 = width - right

    def py(pos: int) -> float:
        return top + (pos - 1) * (plot_h / max(1, n - 1))

    # Re-index rows by stage-1/stage-2 order among the selected subset,
    # so the chart stays readable even when absolute ranks are sparse.
    by_stage1 = sorted(points, key=lambda p: p["stage1_rank"])
    by_stage2 = sorted(points, key=lambda p: p["stage2_rank"])
    row_stage1 = {id(p): i + 1 for i, p in enumerate(by_stage1)}
    row_stage2 = {id(p): i + 1 for i, p in enumerate(by_stage2)}

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        '<defs>',
        '  <filter id="softShadow" x="-20%" y="-20%" width="140%" height="140%">',
        '    <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#9aa4b2" flood-opacity="0.22"/>',
        "  </filter>",
        "</defs>",
        f'<text x="{width/2:.1f}" y="42" text-anchor="middle" font-size="28" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Importance Re-ranking Bump Chart</text>',
        f'<text x="{width/2:.1f}" y="72" text-anchor="middle" font-size="15" fill="#555" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">question_id={_svg_escape(record["question_id"])} | image={_svg_escape(record["image"])} | {"all candidates" if keep_all else "final kept tokens only"}</text>',
        f'<line x1="{x1}" y1="{top}" x2="{x1}" y2="{height-bottom}" stroke="#333" stroke-width="1.8"/>',
        f'<line x1="{x2}" y1="{top}" x2="{x2}" y2="{height-bottom}" stroke="#333" stroke-width="1.8"/>',
        f'<text x="{x1}" y="{height - 28}" text-anchor="middle" font-size="20" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 1</text>',
        f'<text x="{x2}" y="{height - 28}" text-anchor="middle" font-size="20" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 2</text>',
    ]

    tick_count = min(8, n)
    for i in range(tick_count):
        row = 1 + round(i * (n - 1) / max(1, tick_count - 1))
        y = py(row)
        lines.append(f'<line x1="{x1 - 8}" y1="{y:.2f}" x2="{x1}" y2="{y:.2f}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<line x1="{x2}" y1="{y:.2f}" x2="{x2 + 8}" y2="{y:.2f}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<text x="{x1 - 14}" y="{y + 5:.2f}" text-anchor="end" font-size="13" fill="#444">{row}</text>')
        lines.append(f'<text x="{x2 + 14}" y="{y + 5:.2f}" text-anchor="start" font-size="13" fill="#444">{row}</text>')

    for p in points:
        y1 = py(row_stage1[id(p)])
        y2 = py(row_stage2[id(p)])
        rank1 = int(p["stage1_rank"])
        rank2 = int(p["stage2_rank"])
        delta = rank1 - rank2
        if delta > 0:
            color = "#2ca25f"  # moved up in stage 2
        elif delta < 0:
            color = "#3182bd"  # moved down in stage 2
        else:
            color = "#8c8c8c"

        lines.append(
            f'<path d="M {x1},{y1:.2f} C {x1 + 180},{y1:.2f} {x2 - 180},{y2:.2f} {x2},{y2:.2f}" '
            f'stroke="{color}" stroke-width="2.2" fill="none" stroke-opacity="0.78"/>'
        )
        lines.append(
            f'<circle cx="{x1}" cy="{y1:.2f}" r="5.4" fill="{color}" stroke="#fff" stroke-width="1.0" filter="url(#softShadow)"/>'
        )
        lines.append(
            f'<circle cx="{x2}" cy="{y2:.2f}" r="5.4" fill="{color}" stroke="#fff" stroke-width="1.0" filter="url(#softShadow)"/>'
        )

    legend_x = width - 280
    legend_y = top + 10
    lines.extend(
        [
            f'<rect x="{legend_x}" y="{legend_y}" width="220" height="102" rx="12" fill="#ffffff" stroke="#d6dbe5"/>',
            f'<line x1="{legend_x + 16}" y1="{legend_y + 24}" x2="{legend_x + 44}" y2="{legend_y + 24}" stroke="#2ca25f" stroke-width="3"/>',
            f'<text x="{legend_x + 56}" y="{legend_y + 29}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">rank goes up</text>',
            f'<line x1="{legend_x + 16}" y1="{legend_y + 52}" x2="{legend_x + 44}" y2="{legend_y + 52}" stroke="#3182bd" stroke-width="3"/>',
            f'<text x="{legend_x + 56}" y="{legend_y + 57}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">rank goes down</text>',
            f'<line x1="{legend_x + 16}" y1="{legend_y + 80}" x2="{legend_x + 44}" y2="{legend_y + 80}" stroke="#8c8c8c" stroke-width="3"/>',
            f'<text x="{legend_x + 56}" y="{legend_y + 85}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">rank unchanged</text>',
        ]
    )

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    default_json = os.path.join(os.path.dirname(__file__), "importance_reranking_best_so_far.json")
    data_path = default_json
    keep_all = False

    for arg in sys.argv[1:]:
        if arg == "--all":
            keep_all = True
        else:
            data_path = arg

    data_path = os.path.abspath(data_path)
    record = _load_json(data_path)

    if keep_all:
        out_svg = os.path.join(os.path.dirname(data_path), "importance_reranking_best_so_far_bump_all.svg")
    else:
        out_svg = os.path.join(os.path.dirname(data_path), "importance_reranking_best_so_far_bump_kept64.svg")

    _draw_bump_chart(record, out_svg, keep_all=keep_all)
    print(f"[bump] data: {data_path}")
    print(f"[bump] mode: {'all candidates' if keep_all else 'final kept tokens only'}")
    print(f"[bump] wrote: {out_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
