#!/usr/bin/env bash
# Standalone GPT-3.5 assisted evaluation for an existing merge.jsonl
# (official Video-ChatGPT protocol; Accuracy + Score).
#
# Usage:
#   OPENAI_API_KEY=sk-... [OPENAI_API_BASE=...] \
#     bash scripts/eval_diff/video/eval_qa.sh <output_dir>
# where <output_dir> contains merge.jsonl (e.g.
# eval/GPT_Zero_Shot_QA/MSVD_Zero_Shot_QA/Video-LLaVA-7B_diff_keep198).
set -e
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source scripts/eval_diff/video/common.sh

if [ -z "${1:-}" ]; then
  echo "Usage: bash scripts/eval_diff/video/eval_qa.sh <output_dir-with-merge.jsonl>" >&2
  exit 1
fi
if [ ! -f "$1/merge.jsonl" ]; then
  echo "[video-suite][ERROR] $1/merge.jsonl not found" >&2
  exit 1
fi
if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "[video-suite][ERROR] OPENAI_API_KEY must be set for GPT-assisted evaluation" >&2
  exit 1
fi

run_gpt_eval "$1"
