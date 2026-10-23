# Baseline evaluation suite (SparseVLM+ backbone comparison)

Per-method, per-backbone evaluation scripts for the five token-pruning
comparison baselines: **FastV, VisPruner, SparseVLM, SparseVLM+, PDrop**.

Design/correctness rationale lives in
[`docs/SparseVLMPlus_Baselines.md`](../../docs/SparseVLMPlus_Baselines.md). This
README is the operational guide.

## Layout

```
scripts/eval_baselines/
├── common.sh                 # shared schedule tables + schedule functions
├── gen_baseline_schedules.py # regenerates the schedule lines in common.sh
├── run_all.sh                # orchestrator over the whole matrix
├── smoke_check.sh            # GPU-free static validation
├── fastv/{qwen25_vl,llava_onevision}.sh
├── vispruner/{qwen25_vl,llava_onevision}.sh
├── sparsevlm/{qwen25_vl,llava_onevision,convllava,cambrian}.sh
├── sparsevlm_plus/{qwen25_vl,llava_onevision,convllava,cambrian}.sh
└── pdrop/{convllava,cambrian}.sh
```

Matrix (14 suites): FastV & VisPruner on the two HF backbones; SparseVLM &
SparseVLM+ on all four; PDrop on the two native backbones.

## How it fits together

Each suite script only decides the sweep (which `KEEP_TOKENS`, which datasets)
and sets `BASELINE_METHOD`; it then delegates to a shared parallel runner:

* HF chat-template backbones (Qwen2.5-VL, LLaVA-OneVision) →
  `scripts/eval_diff/hf_jsonl_parallel.sh`
* native LLaVA-compatible backbones (ConvLLaVA, Cambrian-1) →
  `scripts/eval_diff/native_jsonl_parallel.sh`

The runner reads `BASELINE_METHOD` and dispatches to the method's eval entry
(e.g. `vispruner` → `llava.eval.model_vqa_loader_hf_vispruner`), threading the
method-specific flags. Prune schedules / budgets come from `common.sh`, whose
numbers are the verbatim output of `gen_baseline_schedules.py` — **do not
hand-edit the schedule lines; regenerate instead.**

All budgets are *layer-averaged* retained-token counts (see the design doc, §2).

## Quick start

Static check first (no GPU, no model download):

```bash
bash scripts/eval_baselines/smoke_check.sh
```

Preview the full run plan without executing:

```bash
DRY_RUN=1 bash scripts/eval_baselines/run_all.sh
```

Run the whole matrix (needs GPUs + checkpoints in `checkpoints/`):

```bash
bash scripts/eval_baselines/run_all.sh
```

Run a single suite directly:

```bash
MODEL_PATH=checkpoints/qwen2.5-vl-7b-instruct NUM_GPUS=4 \
  bash scripts/eval_baselines/vispruner/qwen25_vl.sh
```

## Selecting a subset

`run_all.sh` honors `METHODS` and `BACKBONES` (space-separated); it runs the
intersection with each method's matrix:

```bash
# only FastV + VisPruner, only the Qwen backbone
METHODS="fastv vispruner" BACKBONES="qwen25_vl" \
  bash scripts/eval_baselines/run_all.sh

# one keep budget, one dataset (passed through to every suite)
DATASETS="gqa" KEEP_TOKENS="256" \
  METHODS="sparsevlm_plus" bash scripts/eval_baselines/run_all.sh
```

Per-backbone model-path overrides use `MODEL_PATH_<UPPER(backbone)>`:

```bash
MODEL_PATH_QWEN25_VL=/data/ckpt/qwen2.5-vl-7b \
MODEL_PATH_LLAVA_ONEVISION=/data/ckpt/llava-ov-7b-hf \
  bash scripts/eval_baselines/run_all.sh
```

## Common knobs (read by the suite scripts)

| Env var | Meaning | Typical default |
|---|---|---|
| `MODEL_PATH` | checkpoint dir (or HF repo id) | per-backbone |
| `DATASETS` | space-separated dataset dirs under `DATA_ROOT` | `gqa` |
| `KEEP_TOKENS` | layer-averaged budget sweep | per-backbone |
| `DATA_ROOT` | eval data root | `playground/data/eval` |
| `NUM_GPUS` / `GPU_IDS` | parallel workers | env |
| `VISPRUNER_IMPORTANT_RATIO` | VisPruner `r` (important vs diverse split) | `0.5` |
| `FASTV_IMAGE_LEN` | original visual-token count for the backbone | per-backbone |
| `TEMPERATURE` / `TOP_P` / `NUM_BEAMS` / `MAX_NEW_TOKENS` | decoding | greedy |

Each suite script lists its full knob set at the top. Outputs land under
`work_dirs/sparsevlm_plus/<backbone>/<dataset>/<experiment>/` with `run.log`,
`answers.jsonl`, and `metric.txt`; scoring uses
`scripts/eval_diff/sparsevlm_plus/eval_result.sh`.

## Regenerating schedules

```bash
python3 scripts/eval_baselines/gen_baseline_schedules.py   # prints common.sh body
```

If you change budgets, decoder depths, or prune layers, regenerate and paste the
output back into `common.sh`, then re-run `smoke_check.sh` to confirm coverage.
