# SparseVLM+ Backbone Comparison — Baseline Reproductions

Companion to [`SparseVLMPlus_Backbones.md`](SparseVLMPlus_Backbones.md) (which
covers this repo's own "diff" method, backbone setup, and dataset prep). This
document records the five **comparison baselines** reproduced for the SparseVLM+
backbone study — how each is implemented, why the implementations are faithful
to their sources, and how they are made mutually comparable. It is the
design/correctness companion to the runnable suite under
[`scripts/eval_baselines/`](../scripts/eval_baselines/README.md).

## 1. Methods and backbone matrix

Five methods are reproduced, each in its **own** set of files (algorithm cores
are copied-then-modified per method, never shared), so a change to one method
can never silently alter another:

| Method        | Where it prunes                      | Backbones evaluated |
|---------------|--------------------------------------|---------------------|
| FastV         | inside the LLM, single cut @ layer 2 | Qwen2.5-VL, LLaVA-OneVision |
| VisPruner     | **before** the LLM (vision stage)    | Qwen2.5-VL, LLaVA-OneVision |
| SparseVLM     | inside the LLM, multi-stage          | Qwen2.5-VL, LLaVA-OneVision, ConvLLaVA, Cambrian-1 |
| SparseVLM+    | inside the LLM, multi-stage          | Qwen2.5-VL, LLaVA-OneVision, ConvLLaVA, Cambrian-1 |
| PDrop         | inside the LLM, multi-stage          | ConvLLaVA, Cambrian-1 |

This is the matrix confirmed for the study: FastV/VisPruner on the two HF
chat-template backbones only; SparseVLM/SparseVLM+ on all four; PDrop on the two
native (non-HF) backbones.

## 2. The token-budget convention (the key comparability fix)

**All methods are compared at equal *layer-averaged* retained-token budgets, not
equal final-stage counts** — the convention the SparseVLM+ paper uses when it
reports a "target token count". For a prune schedule `[(l1,k1), …, (ln,kn)]`
over an `L`-layer decoder with `N` original visual tokens, the budget is the
retained count averaged across all layers, counted from each prune layer onward:

```
avg = ( l1*N + (l2-l1)*k1 + … + (L-ln)*kn ) / L
```

Consequences, applied consistently across every method:

* **FastV** originally cut to a *final* count `R` at layer `K`, giving an
  average retained count `(K*N + (L-K)*R)/L` — *higher* than `R`, so not
  comparable to a method whose average is `R`. The FastV reproduction therefore
  takes the layer-averaged budget (`KEEP_TOKENS_AVG`) and solves internally for
  the `R` that yields exactly that average. See `common.sh: fastv_keep_avg` for
  the audit strings.
* **SparseVLM / SparseVLM+ / PDrop** use multi-stage schedules whose per-stage
  `k` values are chosen (by `gen_baseline_schedules.py`) so the layer-average
  equals the shared `KEEP` target.
* **VisPruner** prunes once, *before* layer 0, so every decoder layer sees the
  retained set and the layer-average trivially equals the retained count. The
  budget passes straight through as `--visual-token-num`.

Because all five reduce to the same layer-averaged budget for a given `KEEP`,
accuracy-vs-budget curves are directly comparable.

Budgets per backbone (the `KEEP` sweep):

* Qwen2.5-VL: `512 / 384 / 256` (of 1296 image tokens ref.)
* LLaVA-OneVision: `292 / 219 / 146` (of a 729-token reference image; AnyRes
  runs scale by `n_img/729`)
* ConvLLaVA / Cambrian-1: `192 / 128 / 64` (of 576)

## 3. Per-method implementation notes

### FastV
Last-token attention at the prune layer selects the top-`R` visual tokens;
single cut at layer 2. The reproduction reuses the validated FastV-baseline
decoder scaffolding (mask construction, M-RoPE / position re-indexing after
prune, and the "Equal Tokens" audit print). Files: `llama_model_fastv_baseline.py`,
`llava_llama_fastv_baseline.py`, `builder_fastv_baseline.py`,
`model_vqa_loader_hf_fastv_baseline.py`.

### VisPruner (CVPR 2025)
Two-stage **pre-LLM** selection ported verbatim from the official
implementation (`Theia-4869/VisPruner`):

1. **Important tokens** — top `T·r` by *received* visual attention.
2. **Diverse tokens** — the remaining `T·(1−r)` filled by iterative even/odd
   cosine-similarity dedup over the residual (non-important) tokens.

`r = important_ratio` (default 0.5). The pure selection core lives in
`vispruner_select.py` (no torch-model / CUDA deps, unit-tested on CPU). The one
adaptation for CLS-free towers (SigLIP): received attention is the mean over all
query rows of the last vision attention layer (`(B,H,N,N) → mean(query) →
mean(head)`), since there is no CLS row to read.

**Integration (Strategy B).** HF backbones inject visual features via
`masked_scatter`, which requires `#features == #<image> placeholders`, and Qwen
uses grid-dependent M-RoPE. To keep those invariants intact while still pruning
*before* the LLM, VisPruner: (a) computes the keep-set at the vision stage,
(b) lets the *full* visual sequence flow through `masked_scatter` unchanged,
(c) stashes a boolean keep-mask on the decoder, and (d) prunes **once** before
decoder layer 0 — reusing the same FastV-baseline mask / M-RoPE / position /
Equal-Tokens scaffolding for maximal comparability. Files: `vispruner_select.py`,
`llama_model_vispruner.py`, `vispruner_llava_onevision.py`,
`vispruner_qwen25_vl.py`, `builder_vispruner.py`,
`model_vqa_loader_hf_vispruner.py`.

* *OneVision*: the SigLIP received attention and pre-projection features are
  threaded faithfully through `pack_image_features` (base + AnyRes crops +
  newline separators). Newline tokens are structural and always kept; the budget
  is AnyRes-ratio-scaled by `n_packed/729`.
* *Qwen2.5-VL*: received attention is recomputed by a manual eager pass at the
  deepest full-attention vision block (the windowed vision blocks do not return
  attentions), aggregated patch→merged, and un-permuted via the window
  `reverse_indices` so per-token importance lands in true spatial order.

### SparseVLM (v1) and SparseVLM+ (v2)
Multi-stage in-LLM pruning with the official rank/recycle logic, each method in
its own files. Schedules come from `common.sh` (`sparsevlm_prune_schedule`,
`sparsevlm_plus_prune_schedule`). Files: `llama_model_sparsevlm{,_plus}.py`,
`llava_llama_sparsevlm{,_plus}.py`, `builder_sparsevlm{,_plus}.py`, and both the
HF (`model_vqa_loader_hf_sparsevlm{,_plus}.py`) and native
(`model_vqa_loader_sparsevlm{,_plus}.py`) eval entries.

### PDrop
Progressive multi-stage drop; native backbones only. Files:
`llama_model_pdrop.py`, `llava_llama_pdrop.py`, `builder_pdrop.py`,
`model_vqa_loader_pdrop.py`. Schedule: `pdrop_prune_schedule` in `common.sh`.

## 4. Correctness verification (CPU / no-GPU)

The following are validated without a GPU:

* `ast.parse` on every method Python file.
* `bash -n` on every suite script and the runners.
* `scripts/eval_baselines/smoke_check.sh` — schedule coverage for every
  `(backbone, keep)` the suites request, that every dispatched `ENTRY_MODULE`
  exists and parses, and that both runners' `BASELINE_METHOD` dispatch covers
  every method.
* VisPruner selection core unit tests (exact keep-count incl. clamping,
  important-subset guarantee, received-attention reduction, dedup convergence
  for even **and** odd residual counts, determinism).

> **VisPruner dedup robustness.** The official diversity loop uses
> `r = min(8, R − div)`, valid only while the residual count `R` is even and
> large (its tested regime); for odd/small `R` the even-slot index goes negative
> and the official code crashes. The port additionally caps `r ≤ ceil(R/2)`, a
> no-op in the official regime (`ceil(R/2) ≥ 8` for `R ≥ 15`) that only changes
> configurations the official implementation could not run at all. This keeps
> the two bit-for-bit identical wherever the official runs.

GPU-required end-to-end runs are driven by the suite (see the suite README).

## 5. Environment

* `transformers==4.49.0` (pinned), `torch>=2.0.1`.
* Qwen2.5-VL and LLaVA-OneVision run in **bfloat16** (fp16 overflows → NaN);
  `torch<2.1` uses the bf16 `interpolate` fallback in the builders.
* `attn_implementation="eager"` (needed to read vision attentions).
* `use_cache=False` during generation (the prune stage rewrites the KV layout).
