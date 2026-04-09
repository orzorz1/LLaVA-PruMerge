#!/usr/bin/env bash
# POPE 多卡并行：结构同 scripts/eval_diff/pope_parallel.sh，推理入口为原版
# llava.eval.model_vqa_loader（与 pope.sh 一致，非 FastV / 非 diff）。
#
# 用法（项目根目录）：
#   NUM_GPUS=4 bash scripts/v1_5/eval/pope_parallel.sh
#   NUM_GPUS=4 GPU_IDS=0,1,6,7 bash scripts/v1_5/eval/pope_parallel.sh
#
# 可选环境变量：MODEL_PATH, MODEL_BASE, MERGED_JSONL, PART_DIR, NUM_GPUS, GPU_IDS
# 需大缓存时可：export XDG_CACHE_HOME=/path/to/cache
#
# 【重要】load_pretrained_model 用路径最后一段判断是否走 LoRA：若目录名含子串「lora」
# 且设置了 --model-base，则必须在 MODEL_PATH 下存在 adapter_config.json（PEFT）。
# 若目录无 LoRA 文件却起了含 lora 的名字，会报 Can't find adapter_config.json。
# 全量权重请用例如 liuhaotian/llava-v1.5-7b，且不要设 MODEL_BASE（默认空）。

set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

NUM_GPUS="${NUM_GPUS:-4}"
GPU_IDS="${GPU_IDS:-}"
MODEL_PATH="${MODEL_PATH:-liuhaotian/llava-v1.5-7b}"
MODEL_BASE="${MODEL_BASE:-}"
MERGED_JSONL="${MERGED_JSONL:-./playground/data/eval/pope/answers/llava-v1.5-7b.jsonl}"
PART_DIR="${PART_DIR:-./playground/data/eval/pope/answers/_v1_5_parallel_parts}"
# 默认 0：走 clip_encoder 里 PruMerge（token_prune_merge_advanced_plus）。
# 若要与原版 LLaVA 一致用满 576 token，请 export DISABLE_PRUMERGE=1。
# 注意：不要在 python 行前再写 DISABLE_PRUMERGE=1，否则会覆盖上面的 export。
export DISABLE_PRUMERGE="${DISABLE_PRUMERGE:-0}"

mkdir -p "$(dirname "$MERGED_JSONL")" "$PART_DIR"
rm -f "$PART_DIR"/part_*.jsonl

pids=()
_parallel_kill_workers() {
  local p
  for p in "${pids[@]:-}"; do
    if kill -0 "$p" 2>/dev/null; then kill -TERM "$p" 2>/dev/null || true; fi
  done
  for p in "${pids[@]:-}"; do wait "$p" 2>/dev/null || true; done
}
trap '_parallel_kill_workers; echo "[parallel] SIGINT"; exit 130' INT
trap '_parallel_kill_workers; exit 143' TERM

if [[ -n "$GPU_IDS" ]]; then
  IFS=',' read -ra _GPU_ARR <<< "$GPU_IDS"
  if [[ ${#_GPU_ARR[@]} -ne "$NUM_GPUS" ]]; then
    echo "[parallel] 错误：GPU_IDS 须有 ${NUM_GPUS} 个编号" >&2
    exit 1
  fi
fi

_mb=()
[[ -n "$MODEL_BASE" ]] && _mb=(--model-base "$MODEL_BASE")

for i in $(seq 0 $((NUM_GPUS - 1))); do
  if [[ -n "$GPU_IDS" ]]; then
    export CUDA_VISIBLE_DEVICES="${_GPU_ARR[$i]// /}"
  else
    export CUDA_VISIBLE_DEVICES=$i
  fi
  echo "[parallel] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} DISABLE_PRUMERGE=${DISABLE_PRUMERGE} chunk ${i}/${NUM_GPUS}"
  python -m llava.eval.model_vqa_loader \
    "${_mb[@]}" \
    --model-path "${MODEL_PATH}" \
    --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
    --image-folder ./playground/data/eval/pope/val2014 \
    --answers-file "${PART_DIR}/part_${i}.jsonl" \
    --temperature 0 \
    --conv-mode vicuna_v1 \
    --num-chunks "${NUM_GPUS}" \
    --chunk-idx "${i}" &
  pids+=($!)
done

wait_fail=0
set +e
for pid in "${pids[@]}"; do
  wait "$pid"
  s=$?
  if [[ $s -ne 0 ]]; then wait_fail=$s; echo "[parallel] worker exit=${s}"; break; fi
done
set -e
if [[ $wait_fail -ne 0 ]]; then _parallel_kill_workers; exit "$wait_fail"; fi
trap - INT TERM

echo "[parallel] 合并到 ${MERGED_JSONL}"
: > "${MERGED_JSONL}"
for j in $(seq 0 $((NUM_GPUS - 1))); do cat "${PART_DIR}/part_${j}.jsonl" >> "${MERGED_JSONL}"; done

python llava/eval/eval_pope.py \
  --annotation-dir ./playground/data/eval/pope/coco \
  --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
  --result-file "${MERGED_JSONL}"

echo "[parallel] 完成。"
