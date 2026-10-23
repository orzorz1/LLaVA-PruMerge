#!/usr/bin/env bash
# Download everything needed for the SparseVLM+ LLaVA-1.6 34B (Table 3) runs:
#   1. llava-hf/llava-v1.6-34b-hf weights (~68 GB, Transformers-native format)
#   2. Benchmark data for POPE / SEED / TextVQA / GQA if missing
#
# Usage:
#   bash scripts/download_llava16_34b.sh                 # weights only
#   WITH_DATASETS=1 bash scripts/download_llava16_34b.sh # weights + dataset hints
#   HF_ENDPOINT=https://huggingface.co bash scripts/download_llava16_34b.sh

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
MODEL_DIR="${MODEL_DIR:-checkpoints/llava-v1.6-34b-hf}"
WITH_DATASETS="${WITH_DATASETS:-0}"

echo "[download] HF_ENDPOINT=${HF_ENDPOINT}"
echo "[download] model -> ${MODEL_DIR}"

if command -v hf >/dev/null 2>&1; then
  HF_CLI=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF_CLI=(huggingface-cli download)
else
  echo "[download][ERROR] neither 'hf' nor 'huggingface-cli' found; pip install -U huggingface_hub" >&2
  exit 1
fi

# Prefer safetensors shards; skip stray .bin/.pth duplicates if the repo has any.
"${HF_CLI[@]}" llava-hf/llava-v1.6-34b-hf \
  --local-dir "$MODEL_DIR" \
  --exclude "*.pth" "*.bin"

if [ ! -f "${MODEL_DIR}/model.safetensors.index.json" ] && ! ls "${MODEL_DIR}"/model*.safetensors >/dev/null 2>&1; then
  echo "[download][WARN] safetensors shards missing; retrying without --exclude (repo may only have .bin)"
  "${HF_CLI[@]}" llava-hf/llava-v1.6-34b-hf --local-dir "$MODEL_DIR"
fi

model_type="$(python -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("model_type", ""))' "${MODEL_DIR}/config.json")"
if [ "$model_type" != "llava_next" ]; then
  echo "[download][ERROR] ${MODEL_DIR}/config.json has model_type=${model_type}, expected llava_next" >&2
  exit 1
fi
echo "[download] weights OK (model_type=llava_next)"

if [ "$WITH_DATASETS" != "1" ]; then
  echo "[download] skipping dataset checks (set WITH_DATASETS=1 to enable)"
  exit 0
fi

echo
echo "[download] checking Table 3 benchmark data under playground/data/eval ..."
missing=0

check() {
  local label="$1" path="$2" hint="$3"
  if [ -e "$path" ]; then
    echo "[download] OK   ${label}: ${path}"
  else
    echo "[download] MISS ${label}: ${path}"
    echo "           ${hint}"
    missing=1
  fi
}

check "POPE questions" playground/data/eval/pope/llava_pope_test.jsonl \
  "见 docs/Evaluation.md（POPE 小节）"
check "POPE images (COCO val2014)" playground/data/eval/pope/val2014 \
  "wget http://images.cocodataset.org/zips/val2014.zip 解压到 playground/data/eval/pope/val2014"
check "GQA questions" playground/data/eval/gqa/llava_gqa_testdev_balanced.jsonl \
  "见 docs/Evaluation.md（GQA 小节）"
check "GQA images" playground/data/eval/gqa/data/images \
  "官方 https://cs.stanford.edu/people/dorarad/gqa/download.html 下载 images 到 playground/data/eval/gqa/data"
check "TextVQA questions" playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl \
  "见 docs/Evaluation.md（TextVQA 小节）"
check "TextVQA images" playground/data/eval/textvqa/train_images \
  "wget https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip 解压到 playground/data/eval/textvqa"
check "TextVQA annotations" playground/data/eval/textvqa/TextVQA_0.5.1_val.json \
  "wget https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json"
check "SEED questions" playground/data/eval/seed_bench/llava-seed-bench.jsonl \
  "见 docs/Evaluation.md（SEED 小节）"
check "SEED images" playground/data/eval/seed_bench/SEED-Bench-image \
  "官方 https://github.com/AILab-CVC/SEED-Bench/blob/main/DATASET.md"
check "SEED video frames" playground/data/eval/seed_bench/SEED-Bench-video-image \
  "下载视频后用 playground/data/eval/seed_bench/extract_video_frames.py 抽中间帧"

if [ "$missing" -ne 0 ]; then
  echo
  echo "[download][WARN] 有缺失的数据集，请按上面的提示补齐"
  exit 2
fi
echo "[download] all Table 3 benchmark data present"
