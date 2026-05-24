#!/bin/bash

# TextVQA：FastV inplace + 双差分视觉 token 打分（见 llava/model/language_model/llama_model_diff.py）
# 与 eval_fastv 平行；不改动 builder.py / model_vqa_loader.py。
#
# 在项目根目录执行：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/eval_diff/textvqa.sh

MODEL_PATH="liuhaotian/llava-v1.5-7b"
# 第一阶段从第几层开始剪枝；对应 FastV 里的 K。
FASTV_K="${FASTV_K:-2}"
# 图像 token 丢弃比例；最终保留数约为 image_len * (1 - FASTV_R)。
FASTV_R="${FASTV_R:-0.5}"
# 图像块前面的系统/文本 token 数；需和实际 prompt 模板匹配。
FASTV_SYS_LEN="${FASTV_SYS_LEN:-35}"
# 视觉 token 总数；LLaVA-1.5 336 分辨率通常为 576。
FASTV_IMAGE_LEN="${FASTV_IMAGE_LEN:-576}"
# 双差分里图像内部项 c 的权重：score = lambda_tt * c + r。
FASTV_DIFF_LAMBDA_TT="${FASTV_DIFF_LAMBDA_TT:-1.0}"
# 第二阶段层偏移；第二阶段实际层号 = FASTV_K + offset。若为 0，则关闭第二阶段，直接单阶段压缩。
FASTV_DIFF_STAGE2_LAYER_OFFSET="${FASTV_DIFF_STAGE2_LAYER_OFFSET:-2}"
# diversity-aware greedy 的去重惩罚强度，当前第一、第二阶段共用，越大越避免重复。
FASTV_DIFF_STAGE2_DIVERSITY_GAMMA="${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA:-1.00}"

export DISABLE_PRUMERGE=1

python -m llava.eval.model_vqa_loader_diff \
    --model-path "${MODEL_PATH}" \
    --question-file ./playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl \
    --image-folder ./playground/data/eval/textvqa/train_images \
    --answers-file ./playground/data/eval/textvqa/answers/llava-v1.5-7b-fastv-diff.jsonl \
    --temperature 0 \
    --conv-mode vicuna_v1 \
    --fastv-k "${FASTV_K}" \
    --fastv-r "${FASTV_R}" \
    --fastv-sys-len "${FASTV_SYS_LEN}" \
    --fastv-image-len "${FASTV_IMAGE_LEN}" \
    --fastv-diff-lambda-tt "${FASTV_DIFF_LAMBDA_TT}" \
    --fastv-diff-stage2-layer-offset "${FASTV_DIFF_STAGE2_LAYER_OFFSET}" \
    --fastv-diff-stage2-diversity-gamma "${FASTV_DIFF_STAGE2_DIVERSITY_GAMMA}"

python -m llava.eval.eval_textvqa \
    --annotation-file ./playground/data/eval/textvqa/TextVQA_0.5.1_val.json \
    --result-file ./playground/data/eval/textvqa/answers/llava-v1.5-7b-fastv-diff.jsonl
