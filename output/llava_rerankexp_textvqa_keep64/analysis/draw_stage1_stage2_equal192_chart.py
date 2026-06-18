#!/usr/bin/env python3
"""Draw a two-column reranking chart with equal 192-row scales on both sides.

Left column:
  all Stage-1 candidate tokens (typically 192), ordered by Stage-1 rank.
Right column:
  the same 192 candidate tokens, ordered by Stage-2 rank on the same 192-row scale.

This is useful when you want strict rank comparability across the two stages,
rather than emphasizing the 192 -> 64 budget reduction.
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
    points = sorted(record["points"], key=lambda p: p["stage1_rank"])
    n = len(points)
    if n == 0:
        raise ValueError("No points available to draw.")

    width, height = 1120, 980
    left_margin, right_margin, top, bottom = 180, 180, 110, 90
    x_left = left_margin
    x_right = width - right_margin
    plot_h = height - top - bottom

    def y_pos(rank: int) -> float:
        return top + (rank - 1) * (plot_h / max(1, n - 1))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="42" text-anchor="middle" font-size="28" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Importance Re-ranking (Equal 192-Scale)</text>',
        f'<text x="{width/2:.1f}" y="74" text-anchor="middle" font-size="15" fill="#555" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">question_id={_svg_escape(record["question_id"])} | image={_svg_escape(record["image"])}</text>',
        f'<line x1="{x_left}" y1="{top}" x2="{x_left}" y2="{height-bottom}" stroke="#333" stroke-width="1.8"/>',
        f'<line x1="{x_right}" y1="{top}" x2="{x_right}" y2="{height-bottom}" stroke="#333" stroke-width="1.8"/>',
        f'<text x="{x_left}" y="{height - 32}" text-anchor="middle" font-size="20" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 1 (192 ranks)</text>',
        f'<text x="{x_right}" y="{height - 32}" text-anchor="middle" font-size="20" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 2 (same 192 candidates)</text>',
    ]

    tick_count = min(8, n)
    for i in range(tick_count):
        rank = 1 + round(i * (n - 1) / max(1, tick_count - 1))
        y = y_pos(rank)
        lines.append(f'<line x1="{x_left - 8}" y1="{y:.2f}" x2="{x_left}" y2="{y:.2f}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<line x1="{x_right}" y1="{y:.2f}" x2="{x_right + 8}" y2="{y:.2f}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<text x="{x_left - 14}" y="{y + 5:.2f}" text-anchor="end" font-size="13" fill="#444">{rank}</text>')
        lines.append(f'<text x="{x_right + 14}" y="{y + 5:.2f}" text-anchor="start" font-size="13" fill="#444">{rank}</text>')

    main_color = "#2ca25f"
    candidate_color = "#b7d8ee"

    for p in points:
        rank1 = int(p["stage1_rank"])
        rank2 = int(p["stage2_rank"])
        y1 = y_pos(rank1)
        y2 = y_pos(rank2)
        left_fill = main_color if p.get("kept_in_stage2") else candidate_color
        right_fill = main_color if p.get("kept_in_stage2") else candidate_color
        left_radius = 5.8 if p.get("kept_in_stage2") else 4.1
        right_radius = 5.8 if p.get("kept_in_stage2") else 4.1

        if p.get("kept_in_stage2"):
            lines.append(
                f'<path d="M {x_left},{y1:.2f} C {x_left + 220},{y1:.2f} {x_right - 220},{y2:.2f} {x_right},{y2:.2f}" '
                f'stroke="{main_color}" stroke-width="2.2" fill="none" stroke-opacity="0.78"/>'
            )
        lines.append(
            f'<circle cx="{x_left}" cy="{y1:.2f}" r="{left_radius}" fill="{left_fill}" fill-opacity="0.9" stroke="#ffffff" stroke-width="1.0"/>'
        )
        lines.append(
            f'<circle cx="{x_right}" cy="{y2:.2f}" r="{right_radius}" fill="{right_fill}" fill-opacity="0.9" stroke="#ffffff" stroke-width="1.0"/>'
        )

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    default_json = os.path.join(os.path.dirname(__file__), "importance_reranking_best_so_far.json")
    data_path = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else default_json
    record = _load_json(data_path)
    out_svg = os.path.join(os.path.dirname(data_path), "importance_reranking_best_so_far_equal192.svg")
    _draw_chart(record, out_svg)
    print(f"[equal192] data: {data_path}")
    print(f"[equal192] wrote: {out_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
