# -*- coding: utf-8 -*-
"""One-off: write SVGs with UTF-8 Chinese + math layout. Run: python _write_svg_formulas.py"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MS = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xml:lang="zh-Hans" viewBox="0 0 1020 780" width="1020" height="780">
  <rect width="1020" height="780" fill="#ffffff"/>
  <defs>
    <style type="text/css"><![CDATA[
      .t { font-family: "PingFang SC","Microsoft YaHei","SimHei",sans-serif; font-size:18px; font-weight:bold; fill:#1a1a1a; }
      .h { font-family: "PingFang SC","Microsoft YaHei",sans-serif; font-size:14px; fill:#1565c0; }
      .n { font-family: "PingFang SC","Microsoft YaHei",sans-serif; font-size:12px; fill:#555; }
      .fm { font-family: "Times New Roman","STIX Two Text","Songti SC","SimSun",serif; font-size:16px; fill:#111; }
      .fm .sub { font-size:0.58em; baseline-shift: sub; }
      .blk { stroke:#2e7d32; stroke-width:2.2; fill:#e8f5e9; }
      .blu { stroke:#1565c0; stroke-width:2.2; fill:#e3f2fd; }
      .red { stroke:#c62828; stroke-width:2; fill:#ffebee; }
      .grd { stroke:#888; stroke-width:1.3; fill:none; }
      .sys { stroke:#6a1b9a; stroke-width:1.5; fill:#f3e5f5; }
      .cell { stroke:#bbb; stroke-width:1; fill:#fafafa; }
      .lab { font-size:13px; fill:#333; }
      .split { stroke:#e0e0e0; stroke-width:1.5; stroke-dasharray:4 3; }
    ]]></style>
  </defs>
  <text x="510" y="36" text-anchor="middle" class="t">注意力子块与打分</text>
  <text x="510" y="58" text-anchor="middle" class="n">行：query token；列：key token。</text>
  <text x="510" y="78" text-anchor="middle" class="n">序列结构：系统前缀（窄）→ 图像（宽）→ 问题（窄）。</text>
  <line x1="400" y1="92" x2="400" y2="760" class="split"/>
  <!-- 左：比例 系统50 + 图像220 + 问题50 = 320；矩阵放大 -->
  <g transform="translate(40, 102)">
    <text x="25" y="-14" text-anchor="middle" class="lab">系统</text>
    <text x="160" y="-14" text-anchor="middle" class="lab">图像</text>
    <text x="295" y="-14" text-anchor="middle" class="lab">问题</text>
    <rect x="0" y="0" width="320" height="320" fill="none" class="grd"/>
    <line x1="50" y1="0" x2="50" y2="320" class="grd"/>
    <line x1="270" y1="0" x2="270" y2="320" class="grd"/>
    <line x1="0" y1="50" x2="320" y2="50" class="grd"/>
    <line x1="0" y1="270" x2="320" y2="270" class="grd"/>
    <rect x="0" y="0" width="50" height="50" class="sys"/>
    <rect x="50" y="0" width="220" height="50" class="sys"/>
    <rect x="270" y="0" width="50" height="50" class="sys"/>
    <rect x="0" y="50" width="50" height="220" fill="#e8f5e9" stroke="#81c784"/>
    <rect x="50" y="50" width="220" height="220" class="blk"/>
    <rect x="270" y="50" width="50" height="220" class="red"/>
    <rect x="0" y="270" width="50" height="50" class="cell"/>
    <rect x="50" y="270" width="220" height="50" class="blu"/>
    <rect x="270" y="270" width="50" height="50" fill="#eeeeee" stroke="#999"/>
    <text x="160" y="168" text-anchor="middle" class="n" font-size="15px">Img→Img</text>
    <text x="160" y="192" text-anchor="middle" class="n" font-size="14px">a×a · c</text>
    <text x="160" y="304" text-anchor="middle" class="n" font-size="14px">Q→Img · b×a · r</text>
    <text x="25" y="30" text-anchor="middle" class="n" font-size="11px">Sys</text>
    <text x="295" y="30" text-anchor="middle" class="n" font-size="11px">…</text>
    <text x="25" y="295" text-anchor="middle" class="n" font-size="11px">…</text>
  </g>
  <text x="200" y="448" text-anchor="middle" class="n">绿色：图像→图像（c）；蓝色：问题→图像（r）；紫：系统相关。</text>
  <!-- 右：公式列 -->
  <text x="430" y="118" class="h">Token-Token（图像子矩阵 a×a）</text>
  <text x="430" y="152" class="fm">
    <tspan>S</tspan><tspan class="sub">ij</tspan>
    <tspan> = </tspan>
    <tspan>A</tspan><tspan class="sub">ij</tspan>
    <tspan> − </tspan>
    <tspan>Avg</tspan><tspan class="sub">k≠i</tspan>
    <tspan> </tspan>
    <tspan>A</tspan><tspan class="sub">kj</tspan>
  </text>
  <g transform="translate(430, 180)">
    <text x="0" y="0" class="fm">
      <tspan>c</tspan><tspan class="sub">i</tspan>
      <tspan> = </tspan>
    </text>
    <text x="36" y="-6" text-anchor="middle" class="fm" font-size="14px">1</text>
    <line x1="22" y1="2" x2="50" y2="2" stroke="#111" stroke-width="1.1"/>
    <text x="36" y="16" text-anchor="middle" class="fm" font-size="14px">a</text>
    <text x="58" y="0" class="fm">
      <tspan> </tspan>
      <tspan font-size="19px">∑</tspan><tspan class="sub">j</tspan>
      <tspan> </tspan>
      <tspan>S</tspan><tspan class="sub">ij</tspan>
    </text>
  </g>
  <text x="430" y="248" class="n">先在 (i,j) 上相对其它行 k 做差，再对 j 平均得到 cᵢ。</text>
  <text x="430" y="288" class="h">Question-Token（问题行×图像列，b×a）</text>
  <text x="430" y="322" class="fm">
    <tspan>D</tspan><tspan class="sub">qi</tspan>
    <tspan> = </tspan>
    <tspan>A</tspan><tspan class="sub">qi</tspan>
    <tspan> − </tspan>
    <tspan>Avg</tspan><tspan class="sub">k≠i</tspan>
    <tspan> </tspan>
    <tspan>A</tspan><tspan class="sub">qk</tspan>
  </text>
  <g transform="translate(430, 350)">
    <text x="0" y="0" class="fm">
      <tspan>r</tspan><tspan class="sub">i</tspan>
      <tspan> = </tspan>
    </text>
    <text x="34" y="-6" text-anchor="middle" class="fm" font-size="14px">1</text>
    <line x1="20" y1="2" x2="48" y2="2" stroke="#111" stroke-width="1.1"/>
    <text x="34" y="16" text-anchor="middle" class="fm" font-size="14px">b</text>
    <text x="56" y="0" class="fm">
      <tspan> </tspan>
      <tspan font-size="19px">∑</tspan><tspan class="sub">q</tspan>
      <tspan> </tspan>
      <tspan>D</tspan><tspan class="sub">qi</tspan>
    </text>
  </g>
  <text x="430" y="418" class="n">对每个问题位置 q、每个图像列 i 做差，再对 q 平均得到 rᵢ。</text>
  <text x="430" y="458" class="h">合成</text>
  <text x="430" y="492" class="fm">
    <tspan>s</tspan><tspan class="sub">i</tspan>
    <tspan> = </tspan>
    <tspan>c</tspan><tspan class="sub">i</tspan>
    <tspan> + </tspan>
    <tspan>β</tspan>
    <tspan>·</tspan>
    <tspan>r</tspan><tspan class="sub">i</tspan>
  </text>
</svg>
"""

CODE = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xml:lang="zh-Hans" viewBox="0 0 900 800" width="900" height="800">
  <rect width="900" height="800" fill="#ffffff"/>
  <defs>
    <style type="text/css"><![CDATA[
      .t { font-family: "PingFang SC","Microsoft YaHei","SimHei",sans-serif; font-size:17px; font-weight:bold; fill:#1a1a1a; }
      .h { font-family: "PingFang SC","Microsoft YaHei",sans-serif; font-size:14px; fill:#0d47a1; }
      .n { font-family: "PingFang SC","Microsoft YaHei",sans-serif; font-size:12px; fill:#555; }
      .code { font-family: Menlo,Consolas,monospace; font-size:13px; fill:#1a237e; }
      .fm { font-family: "Times New Roman","STIX Two Text","Songti SC",serif; font-size:15px; fill:#111; }
      .fm .sub { font-size:0.58em; baseline-shift: sub; }
      .warn { fill:#b71c1c; font-size:12px; font-family: "PingFang SC","Microsoft YaHei",sans-serif; }
      .blk { stroke:#2e7d32; stroke-width:2; fill:#e8f5e9; }
      .blu { stroke:#1565c0; stroke-width:2; fill:#e3f2fd; }
      .red { stroke:#c62828; stroke-width:2; fill:#ffebee; }
      .grd { stroke:#666; stroke-width:1.2; fill:none; }
      .sys { stroke:#6a1b9a; stroke-width:1.5; fill:#f3e5f5; }
      .cell { stroke:#bbb; stroke-width:1; fill:#fafafa; }
    ]]></style>
  </defs>
  <text x="450" y="32" text-anchor="middle" class="t">代码实现：fastv_diff.py → fastv_diff_image_scores</text>
  <text x="450" y="52" text-anchor="middle" class="n">输入：多头平均后的 attn_avg [L,L]；img_start = sys_len。</text>
  <text x="450" y="70" text-anchor="middle" class="n">序列：系统前缀（sys_len）→ 图像（n_eff）→ 问题（L−img_end）。</text>
  <g transform="translate(108, 88)">
    <text x="40" y="-10" text-anchor="middle" class="n">系统</text>
    <text x="120" y="-10" text-anchor="middle" class="n">图像</text>
    <text x="200" y="-10" text-anchor="middle" class="n">问题</text>
    <rect x="0" y="0" width="240" height="240" fill="none" class="grd"/>
    <line x1="80" y1="0" x2="80" y2="240" class="grd"/>
    <line x1="160" y1="0" x2="160" y2="240" class="grd"/>
    <line x1="0" y1="80" x2="240" y2="80" class="grd"/>
    <line x1="0" y1="160" x2="240" y2="160" class="grd"/>
    <rect x="0" y="0" width="80" height="80" class="sys"/>
    <rect x="80" y="0" width="80" height="80" class="sys"/>
    <rect x="160" y="0" width="80" height="80" class="sys"/>
    <rect x="0" y="80" width="80" height="80" fill="#e8f5e9" stroke="#81c784"/>
    <rect x="80" y="80" width="80" height="80" class="blk"/>
    <rect x="160" y="80" width="80" height="80" class="red"/>
    <rect x="0" y="160" width="80" height="80" class="cell"/>
    <rect x="80" y="160" width="80" height="80" class="blu"/>
    <rect x="160" y="160" width="80" height="80" fill="#f5f5f5" stroke="#999"/>
    <text x="120" y="128" text-anchor="middle" class="n">m → m_sym</text>
    <text x="120" y="208" text-anchor="middle" class="n">q_to_img</text>
    <text x="120" y="-32" text-anchor="middle" class="n">用于 c / r 的子块</text>
  </g>
  <text x="48" y="348" class="h">c：图像内部（对称化 → 列聚合 → 一维 ATE）</text>
  <text x="48" y="374" class="code">m = attn_avg[img_start:img_end, img_start:img_end]</text>
  <text x="48" y="398" class="code">m_sym = (m + m.T) / 2</text>
  <text x="48" y="422" class="code">col_means = m_sym.sum(dim=0) / n_eff</text>
  <text x="48" y="446" class="code">c = _ate_diff_1d(col_means)</text>
  <text x="48" y="478" class="n">一维 ATE（与代码一致）：</text>
  <g transform="translate(48, 504)">
    <text x="0" y="0" class="fm">
      <tspan>ATE</tspan><tspan class="sub">i</tspan>
      <tspan>(</tspan><tspan>x</tspan><tspan>) = </tspan>
      <tspan>x</tspan><tspan class="sub">i</tspan>
      <tspan> − </tspan>
      <tspan>avg</tspan><tspan class="sub">k≠i</tspan>
      <tspan>(</tspan><tspan>x</tspan><tspan class="sub">k</tspan><tspan>) = </tspan>
    </text>
    <text x="248" y="-8" text-anchor="middle" class="fm" font-size="13px">
      <tspan>n·</tspan><tspan>x</tspan><tspan class="sub">i</tspan>
      <tspan> − </tspan>
      <tspan>∑</tspan><tspan>x</tspan>
    </text>
    <line x1="200" y1="4" x2="296" y2="4" stroke="#111" stroke-width="1.1"/>
    <text x="248" y="20" text-anchor="middle" class="fm" font-size="13px">n − 1</text>
  </g>
  <text x="48" y="554" class="h">r：问题 → 图像（列上求和 → 一维 ATE）</text>
  <text x="48" y="580" class="code">q_to_img = attn_avg[img_end:, img_start:img_end]</text>
  <text x="48" y="604" class="code">q_col_sums = q_to_img.sum(dim=0)</text>
  <text x="48" y="628" class="code">r = _ate_diff_1d(q_col_sums)</text>
  <text x="48" y="664" class="h">合成（与 fastv_base 注释不一致处）</text>
  <text x="48" y="694" class="fm">
    <tspan>return </tspan>
    <tspan font-style="italic">λ</tspan>
    <tspan>·</tspan>
    <tspan>c</tspan>
    <tspan> + </tspan>
    <tspan>r</tspan>
  </text>
  <text x="200" y="694" class="n">（代码中变量名为 lambda_tt）</text>
  <text x="48" y="722" class="n">λ 乘在 token-token 项 c 上；r 的系数为 1。</text>
  <text x="48" y="748" class="warn">注：计算了 fastv_base = attn_avg[qi, img_start:img_end]，当前 return 未加入。</text>
  <text x="48" y="774" class="n">文件：llava/model/language_model/fastv_diff.py</text>
</svg>
"""

if __name__ == "__main__":
    for name, content in [
        ("fastv_diff_手稿公式.svg", MS),
        ("fastv_diff_代码实现.svg", CODE),
    ]:
        p = ROOT / name
        p.write_text(content, encoding="utf-8")
        print("Wrote", p, len(content), "chars")
