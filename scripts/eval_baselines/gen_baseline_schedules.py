#!/usr/bin/env python3
"""Derive per-layer token schedules for the baseline pruning methods.

All methods share one budget convention (the SparseVLM+ paper convention):
``KEEP_TOKENS`` is the *layer-averaged* retained visual token count. For a
schedule [(l1, k1), ..., (ln, kn)] over an L-layer decoder with N original
visual tokens, the average is counted from each prune layer onward:

    avg = (l1*N + (l2-l1)*k1 + ... + (L-ln)*kn) / L

This matches the accounting already used by scripts/eval_diff/sparsevlm_plus
(e.g. qwen25_vl keep256 -> 2:506,5:189,13:103 averages to exactly 256).

Method-specific derivations:

- FastV: single prune before layer K=2, so  avg = (K*N + (L-K)*R)/L  and
  R = round((T*L - K*N) / (L - K)).

- SparseVLM / SparseVLM+: the reference repo (Gumpest/SparseVLMs score.py)
  ships hand-tuned 3-stage tables for LLaVA-1.5 (576 tokens, 32 layers,
  prune layers 2/6/15). For a new backbone we keep the reference row's stage
  *shape* (the ratios k_i/576) and scale it by a single factor lambda solved
  so the layer average hits the target exactly:
      k_i = lambda * ref_k_i * (N / 576)
      lambda = (T*L - l1*N) / sum_i(w_i * ref_k_i * N/576),  w_i = layer span
  The reference row is chosen by nearest compression ratio T/N.

- PDrop (PyramidDrop): official ratio structure (r, r^2, r^3 per stage), r
  solved numerically so the layer average hits T. The official stage
  boundaries (L/4, L/2, 3L/4) put the first drop at layer 8 of 32, which
  caps the reachable average at 8*N/32 = 144 -- keep128/keep64 would be
  unreachable. We therefore run PDrop at the same scaled stage layers as
  the other decoder-side methods (2/6/15-style); its distinguishing parts
  (last-instruction-token ranking, geometric ratios) are preserved.

- VisPruner prunes before the LLM, so avg == retained count; no table needed.

Run with --verify to print achieved averages for every entry.
"""

import argparse

# SparseVLMs reference tables (llava/model/language_model/score.py), keyed by
# the paper keep setting for LLaVA-1.5 7B: 576 tokens, 32 layers, layers 2/6/15.
REF_N = 576
REF_LAYERS = (2, 6, 15)
REF_L = 32
SPARSEVLM_V1_ROWS = {
    192: (300, 200, 110),
    128: (303, 110, 36),
    96: (238, 48, 26),
    64: (66, 30, 17),
}
SPARSEVLM_V2_ROWS = {
    192: (300, 200, 118),
    128: (238, 108, 60),
    96: (246, 54, 28),
    64: (66, 34, 20),
}

# name -> (N visual tokens, L layers, sparse prune layers, keep settings)
# Prune layers follow docs/SparseVLMPlus_Backbones.md: first stage fixed at 2,
# later stages scaled from the 32-layer reference (2, 6, 15) by decoder depth.
BACKBONES = {
    "qwen25_vl": dict(n=1296, layers=28, prune_layers=(2, 5, 13), keeps=(512, 384, 256)),
    "llava_onevision": dict(n=729, layers=28, prune_layers=(2, 5, 13), keeps=(292, 219, 146)),
    "convllava": dict(n=576, layers=32, prune_layers=(2, 6, 15), keeps=(192, 128, 64)),
    "cambrian": dict(n=576, layers=40, prune_layers=(2, 8, 19), keeps=(192, 128, 64)),
}

# Which backbones run which decoder-side methods (paper Tables 4-7 matrix).
METHOD_BACKBONES = {
    "fastv": ("qwen25_vl", "llava_onevision"),
    "sparsevlm": ("qwen25_vl", "llava_onevision", "convllava", "cambrian"),
    "sparsevlm_plus": ("qwen25_vl", "llava_onevision", "convllava", "cambrian"),
    "pdrop": ("convllava", "cambrian"),
}


def stage_weights(prune_layers, num_layers):
    layers = list(prune_layers)
    spans = [layers[i + 1] - layers[i] for i in range(len(layers) - 1)]
    spans.append(num_layers - layers[-1])
    return spans


def schedule_average(n, num_layers, schedule):
    layers = [l for l, _ in schedule]
    targets = [k for _, k in schedule]
    weights = stage_weights(layers, num_layers)
    total = layers[0] * n + sum(w * k for w, k in zip(weights, targets))
    return total / num_layers


def fastv_keep(n, num_layers, k_layer, target_avg):
    if target_avg >= n:
        return n
    r = (target_avg * num_layers - k_layer * n) / (num_layers - k_layer)
    return max(1, min(n, int(round(r))))


def nearest_reference_row(rows, ratio):
    return min(rows, key=lambda keep: abs(keep / REF_N - ratio))


def sparsevlm_schedule(n, num_layers, prune_layers, target_avg, rows):
    ref_keep = nearest_reference_row(rows, target_avg / n)
    ref_row = rows[ref_keep]
    scale = n / REF_N
    weights = stage_weights(prune_layers, num_layers)
    denom = sum(w * k * scale for w, k in zip(weights, ref_row))
    lam = (target_avg * num_layers - prune_layers[0] * n) / denom
    targets = [max(1, min(n, int(round(lam * k * scale)))) for k in ref_row]
    # Keep stages non-increasing after rounding.
    for i in range(1, len(targets)):
        targets[i] = min(targets[i], targets[i - 1])
    return list(zip(prune_layers, targets)), ref_keep, lam


def pdrop_schedule(n, num_layers, prune_layers, target_avg):
    layers = tuple(prune_layers)
    weights = stage_weights(layers, num_layers)

    def avg_for(r):
        targets = [n * (r ** (i + 1)) for i in range(3)]
        return (layers[0] * n + sum(w * k for w, k in zip(weights, targets))) / num_layers

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if avg_for(mid) < target_avg:
            lo = mid
        else:
            hi = mid
    r = (lo + hi) / 2
    targets = [max(1, min(n, int(round(n * (r ** (i + 1)))))) for i in range(3)]
    for i in range(1, len(targets)):
        targets[i] = min(targets[i], targets[i - 1])
    return list(zip(layers, targets)), r


def fmt_schedule(schedule):
    return ",".join(f"{layer}:{keep}" for layer, keep in schedule)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="print achieved layer averages")
    args = parser.parse_args()

    for method in ("fastv", "sparsevlm", "sparsevlm_plus", "pdrop"):
        print(f"\n### {method}")
        for name in METHOD_BACKBONES[method]:
            spec = BACKBONES[name]
            n, num_layers = spec["n"], spec["layers"]
            for keep in spec["keeps"]:
                if method == "fastv":
                    r = fastv_keep(n, num_layers, 2, keep)
                    schedule = [(2, r)]
                    extra = f"R={r}"
                elif method in ("sparsevlm", "sparsevlm_plus"):
                    rows = SPARSEVLM_V1_ROWS if method == "sparsevlm" else SPARSEVLM_V2_ROWS
                    schedule, ref_keep, lam = sparsevlm_schedule(
                        n, num_layers, spec["prune_layers"], keep, rows
                    )
                    extra = f"ref_row={ref_keep} lambda={lam:.4f}"
                else:
                    schedule, ratio = pdrop_schedule(n, num_layers, spec["prune_layers"], keep)
                    extra = f"ratio={ratio:.6f}"
                line = f"{name}:{keep}) echo \"{fmt_schedule(schedule)}\" ;;"
                if args.verify:
                    avg = schedule_average(n, num_layers, schedule)
                    line += f"   # avg={avg:.1f} target={keep} {extra}"
                print(f"  {line}")


if __name__ == "__main__":
    main()
