#!/usr/bin/env python3
"""Re-draw importance reranking SVG from the saved JSON artifacts.

Usage:
  python redraw_importance_reranking_from_meta.py
  python redraw_importance_reranking_from_meta.py /path/to/importance_reranking_best_so_far_meta.json

Notes:
  - The meta JSON only stores summary fields.
  - The actual point coordinates come from the sibling
    `importance_reranking_best_so_far.json`.
"""

from __future__ import annotations

import json
import os
import sys


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_svg(sample_record: dict, out_path: str) -> None:
    points = sample_record["points"]
    n = max(1, len(points))
    width, height = 920, 760
    left, right, top, bottom = 120, 70, 70, 120
    plot_w = width - left - right
    plot_h = height - top - bottom

    def px(rank: int) -> float:
        return left + (rank - 1) * (plot_w / max(1, n - 1))

    def py(rank: int) -> float:
        return top + (rank - 1) * (plot_h / max(1, n - 1))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="34" text-anchor="middle" font-size="24" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Importance Re-ranking</text>',
        f'<text x="{width/2:.1f}" y="62" text-anchor="middle" font-size="14" fill="#555" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">question_id={sample_record["question_id"]} | image={sample_record["image"]}</text>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfbfd" stroke="#c9ced8" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{top}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#c3c9d4" stroke-dasharray="8 6" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333" stroke-width="1.5"/>',
        f'<text x="{left + plot_w/2:.1f}" y="{height - 42}" text-anchor="middle" font-size="18" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 1 rank</text>',
        f'<text x="42" y="{top + plot_h/2:.1f}" text-anchor="middle" font-size="18" transform="rotate(-90 42 {top + plot_h/2:.1f})" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">Stage 2 rank</text>',
    ]

    tick_count = min(8, n)
    for i in range(tick_count):
        rank = 1 + round(i * (n - 1) / max(1, tick_count - 1))
        x = px(rank)
        y = py(rank)
        lines.append(f'<line x1="{x:.2f}" y1="{top + plot_h}" x2="{x:.2f}" y2="{top + plot_h + 8}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<line x1="{left - 8}" y1="{y:.2f}" x2="{left}" y2="{y:.2f}" stroke="#555" stroke-width="1"/>')
        lines.append(f'<text x="{x:.2f}" y="{top + plot_h + 28}" text-anchor="middle" font-size="13" fill="#444">{rank}</text>')
        lines.append(f'<text x="{left - 16}" y="{y + 5:.2f}" text-anchor="end" font-size="13" fill="#444">{rank}</text>')

    for pt in points:
        x = px(int(pt["stage1_rank"]))
        y = py(int(pt["stage2_rank"]))
        color = "#2b8cbe" if not pt["kept_in_stage2"] else "#2ca25f"
        radius = 6.5 if pt["kept_in_stage2"] else 5.0
        lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" fill-opacity="0.82" stroke="#ffffff" stroke-width="1.1"/>'
        )

    legend_x = width - 260
    legend_y = height - 118
    lines.extend(
        [
            f'<rect x="{legend_x}" y="{legend_y}" width="210" height="78" rx="12" fill="#ffffff" stroke="#d6dbe5"/>',
            f'<circle cx="{legend_x + 22}" cy="{legend_y + 24}" r="6" fill="#2b8cbe" fill-opacity="0.82" stroke="#fff"/>',
            f'<text x="{legend_x + 38}" y="{legend_y + 29}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">stage1-kept token</text>',
            f'<circle cx="{legend_x + 22}" cy="{legend_y + 52}" r="7" fill="#2ca25f" fill-opacity="0.82" stroke="#fff"/>',
            f'<text x="{legend_x + 38}" y="{legend_y + 57}" font-size="14" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">kept after stage2</text>',
        ]
    )
    lines.append("</svg>")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    default_meta = os.path.join(os.path.dirname(__file__), "importance_reranking_best_so_far_meta.json")
    meta_path = sys.argv[1] if len(sys.argv) > 1 else default_meta
    meta_path = os.path.abspath(meta_path)
    meta = _load_json(meta_path)

    base_dir = os.path.dirname(meta_path)
    data_path = os.path.join(base_dir, "importance_reranking_best_so_far.json")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Missing point-data json: {data_path}. "
            "The meta file alone is not enough to redraw the figure."
        )
    data = _load_json(data_path)

    out_svg = os.path.join(base_dir, "importance_reranking_best_so_far_redrawn.svg")
    _write_svg(data, out_svg)
    print(f"[redraw] meta: {meta_path}")
    print(f"[redraw] data: {data_path}")
    print(f"[redraw] question_id={meta.get('question_id')} rankcorr={meta.get('rankcorr')} jaccard_at_m={meta.get('jaccard_at_m')}")
    print(f"[redraw] wrote: {out_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
