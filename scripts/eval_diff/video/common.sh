#!/usr/bin/env bash

# Shared helpers for the Video-LLaVA (SparseVLM+ video setting) FastV+diff eval.
#
# Prune schedules are keyed by the paper-style average retained-token budget
# under the SparseVLM layer-counting convention:
#     avg = (2*2048 + 4*t1 + 9*t2 + 17*t3) / 32
# Layer numbers are 0-indexed; Video-LLaVA's decoder is Vicuna-7B (32 layers),
# so the pruning layers stay at the SparseVLM reference (2, 6, 15).
#
# keep=198 is the SparseVLM+ paper video setting (2048 -> 198, 90.3% reduction).
videollava_prune_schedule() {
  local keep="$1"

  case "${keep}" in
    198)  echo "2:162,6:84,15:49" ;;      # SparseVLM+ paper setting
    228)  echo "2:235,6:121,15:71" ;;     # ~64  * 2048/576 (image-64 equivalent)
    341)  echo "2:875,6:192,15:100" ;;    # ~96  * 2048/576
    455)  echo "2:846,6:384,15:213" ;;    # ~128 * 2048/576
    512)  echo "2:994,6:451,15:250" ;;    # FastV-style 25% budget
    683)  echo "2:1067,6:711,15:420" ;;   # ~192 * 2048/576
    910)  echo "2:1394,6:946,15:644" ;;   # ~256 * 2048/576
    1024) echo "2:1718,6:1145,15:676" ;;  # FastV-style 50% budget
    2048) echo "2:2048,6:2048,15:2048" ;; # no pruning (sanity / upper bound)
    *)
      echo "[video-suite][ERROR] no Video-LLaVA prune schedule for keep=${keep}" >&2
      return 1
      ;;
  esac
}

calc_fastv_r() {
  awk -v keep="$1" -v total="$2" 'BEGIN { printf "%.10f", 1.0 - keep / total }'
}

# run_video_qa_inference <video_dir> <gt_q> <gt_a> <output_dir> <video_name_prefix>
#
# Splits the question file across the GPUs in CUDA_VISIBLE_DEVICES (official
# Video-LLaVA CHUNKS pattern), runs the FastV+diff inference entry per chunk,
# then merges the parts into ${output_dir}/merge.jsonl.
#
# Reads (env): MODEL_PATH CACHE_DIR KEEP_TOKENS FASTV_IMAGE_LEN FASTV_K
#   FASTV_SYS_LEN FASTV_DIFF_LAMBDA_TT FASTV_DIFF_STAGE2_LAYER_OFFSET
#   FASTV_DIFF_STAGE2_DIVERSITY_GAMMA FASTV_ROPE_POSITIONS FASTV_ROPE_TABLE_LEN
#   FASTV_PRUNE_SCHEDULE MAX_NEW_TOKENS NO_FASTV_DIFF
run_video_qa_inference() {
  local video_dir="$1"
  local gt_file_question="$2"
  local gt_file_answers="$3"
  local output_dir="$4"
  local video_name_prefix="${5:-}"

  local keep="${KEEP_TOKENS:-198}"
  local image_len="${FASTV_IMAGE_LEN:-2048}"
  local prune_schedule
  if [ -n "${FASTV_PRUNE_SCHEDULE:-}" ]; then
    prune_schedule="${FASTV_PRUNE_SCHEDULE}"
  else
    # Assign separately from `local` so a missing-schedule error is not
    # swallowed by the declaration's exit status.
    prune_schedule="$(videollava_prune_schedule "$keep")" || return 1
  fi
  local fastv_r
  fastv_r="$(calc_fastv_r "$keep" "$image_len")"

  local extra_args=()
  if [ -n "${NO_FASTV_DIFF:-}" ] && [ "${NO_FASTV_DIFF}" != "0" ]; then
    extra_args+=(--no_fastv_diff)
  fi
  if [ -n "$video_name_prefix" ]; then
    extra_args+=(--video_name_prefix "$video_name_prefix")
  fi

  local gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
  local GPULIST
  IFS=',' read -ra GPULIST <<< "$gpu_list"
  local CHUNKS=${#GPULIST[@]}

  echo "[video-suite] model=${MODEL_PATH} keep=${keep} schedule=${prune_schedule} r=${fastv_r} chunks=${CHUNKS}"
  mkdir -p "$output_dir"

  for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python3 videollava/eval/video/run_inference_video_qa_diff.py \
        --model_path "${MODEL_PATH}" \
        --cache_dir "${CACHE_DIR:-./cache_dir}" \
        --video_dir "${video_dir}" \
        --gt_file_question "${gt_file_question}" \
        --gt_file_answers "${gt_file_answers}" \
        --output_dir "${output_dir}" \
        --output_name "${CHUNKS}_${IDX}" \
        --num_chunks "$CHUNKS" \
        --chunk_idx "$IDX" \
        --max_new_tokens "${MAX_NEW_TOKENS:-1024}" \
        --fastv_k "${FASTV_K:-2}" \
        --fastv_r "${fastv_r}" \
        --fastv_sys_len "${FASTV_SYS_LEN:-35}" \
        --fastv_image_len "${image_len}" \
        --fastv_rope_table_len "${FASTV_ROPE_TABLE_LEN:-4096}" \
        --fastv_rope_positions_after_prune "${FASTV_ROPE_POSITIONS:-absolute}" \
        --fastv_diff_lambda_tt "${FASTV_DIFF_LAMBDA_TT:-1.0}" \
        --fastv_diff_stage2_layer_offset "${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}" \
        --fastv_diff_stage2_diversity_gamma "${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-0.20}" \
        --fastv_prune_schedule "${prune_schedule}" \
        "${extra_args[@]}" &
  done

  wait

  local output_file="${output_dir}/merge.jsonl"

  # Clear out the output file if it exists.
  > "$output_file"

  # Loop through the indices and concatenate each file.
  for IDX in $(seq 0 $((CHUNKS-1))); do
    cat "${output_dir}/${CHUNKS}_${IDX}.json" >> "$output_file"
  done

  echo "[video-suite] merged $(wc -l < "$output_file" | tr -d ' ') predictions -> ${output_file}"
}

# run_gpt_eval <output_dir>
#
# Official Video-ChatGPT GPT-3.5-turbo assisted evaluation (Accuracy + Score).
# Reads OPENAI_API_KEY (required) and OPENAI_API_BASE (optional) from the env.
run_gpt_eval() {
  local output_dir="$1"
  local pred_path="${output_dir}/merge.jsonl"
  local gpt_dir="${output_dir}/gpt3.5"
  local output_json="${output_dir}/results.json"

  if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "[video-suite][WARN] OPENAI_API_KEY is not set; skipping GPT-assisted evaluation."
    echo "[video-suite]        Run later with: OPENAI_API_KEY=sk-... bash scripts/eval_diff/video/eval_qa.sh ${output_dir}"
    return 0
  fi

  # eval_video_qa.py unconditionally sets openai.api_base to the flag value
  # (its argparse default is "" which would break the client), so always pass
  # an explicit endpoint; default to the official OpenAI one.
  local api_base="${OPENAI_API_BASE:-https://api.openai.com/v1}"

  python3 videollava/eval/video/eval_video_qa.py \
      --pred_path "${pred_path}" \
      --output_dir "${gpt_dir}" \
      --output_json "${output_json}" \
      --api_key "${OPENAI_API_KEY}" \
      --api_base "${api_base}" \
      --num_tasks "${NUM_TASKS:-8}"
}
