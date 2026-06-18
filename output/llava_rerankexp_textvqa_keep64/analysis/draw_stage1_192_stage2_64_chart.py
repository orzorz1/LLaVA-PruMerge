#!/usr/bin/env python3
"""Draw a two-column stage1-192 vs stage2-top64 chart from reranking JSON.

Left column:
  all stage-1 candidate tokens (typically 192), ordered by stage1 rank.
Right column:
  final kept tokens (typically top-64 under stage2), ordered by stage2 rank.

The chart is meant to answer:
  among the stage-1 candidates, which tokens survive into the final stage-2 top64,
  and how much their ordering changes.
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


def _draw_chart(record: dict, out_path: str) -> None:
    points = record["points"]
    left_points = sorted(points, key=lambda p: p["stage1_rank"])
    kept_points = sorted([p for p in points if p.get("kept_in_stage2")], key=lambda p: p["stage2_rank"])

    n_left = len(left_points)
    n_right = len(kept_points)
    if n_left == 0 or n_right == 0:
        raise ValueError("Need both stage1 candidates and stage2-kept tokens.")

    width, height = 1080, 980
    left_margin, right_margin, top, bottom = 170, 170, 110, 90
    x_left = left_margin
    x_right = width - right_margin
    plot_h = height - top - bottom

    def y_left(pos: int) -> float:
        return top + (pos - 1) * (plot_h / max(1, n_left - 1))

    def y_right(pos: int) -> float:
        return top + (pos - 1) * (plot_h / max(1, n_right - 1))

    left_row = {p["original_local_idx"]: i + 1 for i, p in enumerate(left_points)}
    right_row = {p["original_local_idx"]: i + 1 for i, p in enumerate(kept_points)}

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="42" text-anchor="middle" font-size="28" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 1 Candidates vs Stage 2 Top-64</text>',
        f'<text x="{width/2:.1f}" y="74" text-anchor="middle" font-size="15" fill="#555" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">question_id={_svg_escape(record["question_id"])} | image={_svg_escape(record["image"])}</text>',
        f'<line x1="{x_left}" y1="{top}" x2="{x_left}" y2="{height-bottom}" stroke="#333" stroke-width="1.8"/>',
        f'<line x1="{x_right}" y1="{top}" x2="{x_right}" y2="{height-bottom}" stroke="#333" stroke-width="1.8"/>',
        f'<text x="{x_left}" y="{height - 32}" text-anchor="middle" font-size="20" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 1 candidates (192)</text>',
        f'<text x="{x_right}" y="{height - 32}" text-anchor="middle" font-size="20" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 2 kept tokens (64)</text>',
    ]

    tick_count_left = min(8, n_left)
    for i in range(tick_count_left):
        row = 1 + round(i * (n_left - 1) / max(1, tick_count_left - 1))
        y = y_left(row)
        lines.append(f'<line x1="{x_left - 8}" y1="{y:.2f}" x2="{x_left}" y2="{y:.2f}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<text x="{x_left - 14}" y="{y + 5:.2f}" text-anchor="end" font-size="13" fill="#444">{row}</text>')

    tick_count_right = min(8, n_right)
    for i in range(tick_count_right):
        row = 1 + round(i * (n_right - 1) / max(1, tick_count_right - 1))
        y = y_right(row)
        lines.append(f'<line x1="{x_right}" y1="{y:.2f}" x2="{x_right + 8}" y2="{y:.2f}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<text x="{x_right + 14}" y="{y + 5:.2f}" text-anchor="start" font-size="13" fill="#444">{row}</text>')

    # Background: all left candidate tokens.
    for p in left_points:
        y = y_left(left_row[p["original_local_idx"]])
        fill = "#2ca25f" if p.get("kept_in_stage2") else "#9ecae1"
        radius = 5.8 if p.get("kept_in_stage2") else 4.0
        lines.append(
            f'<circle cx="{x_left}" cy="{y:.2f}" r="{radius}" fill="{fill}" fill-opacity="0.88" stroke="#ffffff" stroke-width="1.0"/>'
        )

    # Foreground: only kept tokens on the right, with re-ranking-aware line colors.
    for p in kept_points:
        tok = p["original_local_idx"]
        yl = y_left(left_row[tok])
        yr = y_right(right_row[tok])
        rank1 = int(p["stage1_rank"])
        rank2 = int(p["stage2_rank"])
        delta = rank1 - rank2
        if delta > 0:
            color = "#2ca25f"   # moved up
        elif delta < 0:
            color = "#3182bd"   # moved down
        else:
            color = "#8c8c8c"
        lines.append(
            f'<path d="M {x_left},{yl:.2f} C {x_left + 210},{yl:.2f} {x_right - 210},{yr:.2f} {x_right},{yr:.2f}" '
            f'stroke="{color}" stroke-width="2.1" fill="none" stroke-opacity="0.72"/>'
        )
        lines.append(
            f'<circle cx="{x_right}" cy="{yr:.2f}" r="5.8" fill="#2ca25f" fill-opacity="0.92" stroke="#ffffff" stroke-width="1.0"/>'
        )

    legend_x = width - 315
    legend_y = top + 10
    lines.extend(
        [
            f'<rect x="{legend_x}" y="{legend_y}" width="250" height="120" rx="12" fill="#ffffff" stroke="#d6dbe5"/>',
            f'<circle cx="{legend_x + 20}" cy="{legend_y + 24}" r="4.5" fill="#9ecae1" stroke="#fff"/>',
            f'<text x="{legend_x + 36}" y="{legend_y + 29}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">stage1 candidate only</text>',
            f'<circle cx="{legend_x + 20}" cy="{legend_y + 52}" r="5.8" fill="#2ca25f" stroke="#fff"/>',
            f'<text x="{legend_x + 36}" y="{legend_y + 57}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">selected by stage2</text>',
            f'<line x1="{legend_x + 12}" y1="{legend_y + 80}" x2="{legend_x + 36}" y2="{legend_y + 80}" stroke="#2ca25f" stroke-width="3"/>',
            f'<text x="{legend_x + 48}" y="{legend_y + 85}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">rank goes up</text>',
            f'<line x1="{legend_x + 12}" y1="{legend_y + 104}" x2="{legend_x + 36}" y2="{legend_y + 104}" stroke="#3182bd" stroke-width="3"/>',
            f'<text x="{legend_x + 48}" y="{legend_y + 109}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">rank goes down</text>',
        ]
    )

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    default_json = os.path.join(os.path.dirname(__file__), "importance_reranking_best_so_far.json")
    data_path = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else default_json
    record = _load_json(data_path)
    out_svg = os.path.join(os.path.dirname(data_path), "importance_reranking_best_so_far_stage1_192_stage2_64.svg")
    _draw_chart(record, out_svg)
    print(f"[stage1-192-vs-stage2-64] data: {data_path}")
    print(f"[stage1-192-vs-stage2-64] wrote: {out_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
