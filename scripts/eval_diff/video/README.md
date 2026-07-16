# Video 实验：Video-LLaVA + FastV/diff（双差分）剪枝

SparseVLM+ 论文的视频设置：backbone 为 **Video-LLaVA-7B**（LanguageBind 视频编码器，
8 帧 × 每帧 256 patch ≈ 2048 视觉 token），在 **MSVD-QA / MSRVTT-QA / TGIF-QA /
ActivityNet-QA** 四个 zero-shot 视频问答基准上，用 **Video-ChatGPT 官方 GPT-3.5
辅助评测协议**（Accuracy + Score）验证；论文预算为 2048 → 平均保留 198 token
（削减 90.3%）。

本目录把本仓库的 FastV+diff（双差分打分 + 多阶段就地剪枝）接到 Video-LLaVA 上：

- `videollava/`（仓库根）：官方 Video-LLaVA 代码（取自 SparseVLMs video 分支，
  含 SparseVLM 稀疏基线文件，未改动官方推理/评测逻辑）。
- `videollava/model/builder_diff.py`：自包含加载（逐行复刻官方 builder 的完整
  权重路径：tokenizer 特殊 token、双 LanguageBind 塔、context_len）+ 用
  `patch_llama_like_model_fastv_diff` 给内层 LLaMA decoder 换上 FastV+diff 前向。
  不经过官方 `builder.py` import——那个文件无条件 import SparseVLM 稀疏基线
  （`modeling_sparse_llama.py`，按 transformers>=4.36 的 API 写），在本环境
  （transformers==4.31.0，与官方 Video-LLaVA 一致）会 ImportError。稀疏基线文件
  保留在包里仅作参考，如需复跑 SparseVLM 基线请用 SparseVLMs 仓库及其环境。
- `videollava/eval/video/run_inference_video_qa_diff.py`：推理入口。提示词、
  会话模板（`llava_v1`）、视频预处理、贪心解码、输出格式与官方
  `run_inference_video_qa.py` 完全一致；仅增加剪枝参数与 `use_cache=False`
  （就地剪枝与 KV cache 不兼容，与图像实验相同）。`--video_name_prefix v_`
  复现官方 ActivityNet 专用入口（文件名带 `v_` 前缀）。
- `videollava/eval/video/eval_video_qa.py`：官方 GPT-3.5 评测脚本，逐字未改。

## 0. 环境

在现有 LLaVA-PruMerge 环境（torch==2.0.1、transformers==4.31.0，与官方
Video-LLaVA 的 pin 一致）上补装视频依赖：

```bash
bash scripts/eval_diff/video/setup_env.sh
```

装好后先跑自检（不需要 GPU 和权重：编译、导入链、剪枝调度数学全部过一遍）：

```bash
bash scripts/eval_diff/video/check_install.sh
```

## 1. 下载模型权重（约 30 GB）

```bash
# 国内可先: export HF_ENDPOINT=https://hf-mirror.com
bash scripts/eval_diff/video/download_weights.sh
```

得到：

| 权重 | 位置 | 说明 |
|---|---|---|
| `LanguageBind/Video-LLaVA-7B` | `checkpoints/Video-LLaVA-7B` | 主模型（Vicuna-7B v1.5 底座） |
| `LanguageBind/LanguageBind_Video_merge` | `./cache_dir`（HF 缓存格式） | 视频塔，config 里 `mm_video_tower` 指向它 |
| `LanguageBind/LanguageBind_Image` | `./cache_dir` | 图像塔（builder 会同时加载两塔） |

塔权重放 `./cache_dir` 是因为官方 tower loader 固定
`from_pretrained(name, cache_dir='./cache_dir')`；预下载后即可离线运行。

## 2. 下载并准备评测数据

Video-LLaVA 官方（TRAIN_AND_VALIDATE.md）发布的已处理数据包（注释已是
Video-ChatGPT 格式）：

```bash
bash scripts/eval_diff/video/prepare_data.sh
```

MSVD / MSRVTT / TGIF 走 Google Drive 自动下载；**ActivityNet 官方只发了百度网盘**，
需手动下载后放到 `downloads/video_qa/Activitynet_Zero_Shot_QA.zip` 再重跑脚本：

| 数据集 | 百度网盘 | Google Drive |
|---|---|---|
| Activitynet_Zero_Shot_QA | `https://pan.baidu.com/s/1d_AVx9Mz_57nA3exhQZGyA?pwd=9amr` | —（官方未发） |
| MSRVTT_Zero_Shot_QA | `https://pan.baidu.com/s/1QHUtwHXm4Vc-Wc12XFCFsA?pwd=1rj8` | `1yXh9lz7flQ5Ui2IRSd6Qi6RqSEeUJwl3` |
| MSVD_Zero_Shot_QA | `https://pan.baidu.com/s/1PJSHkjHG2BPl_ddUnBj9AA?pwd=jj34` | `1_q4eiSdb7i8P3Hmh4lCfgY1uBGyzU_7X` |
| TGIF_Zero_Shot_QA | `https://pan.baidu.com/s/11ubtWbTtubyBmN9UPvAyow?pwd=98yr` | `1so6L9rg_gdC8Segur7rKML-ffd4Ix_I6` |

最终目录（与官方一致，脚本会校验）：

```
eval/GPT_Zero_Shot_QA
├── Activitynet_Zero_Shot_QA/{all_test, test_q.json, test_a.json}   # 视频名带 v_ 前缀
├── MSRVTT_Zero_Shot_QA/{videos/all, test_q.json, test_a.json}
├── MSVD_Zero_Shot_QA/{videos, test_q.json, test_a.json}
└── TGIF_Zero_Shot_QA/{mp4, test_q.json, test_a.json}
```

## 3. 一键运行

```bash
# 论文设置（keep=198），四个数据集顺序跑，多 GPU 自动按 CUDA_VISIBLE_DEVICES 分块
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_diff/video/run_all.sh

# 单个数据集
CUDA_VISIBLE_DEVICES=0 bash scripts/eval_diff/video/run_qa_msvd.sh

# 换 token 预算
KEEP_TOKENS=512 bash scripts/eval_diff/video/run_qa_tgif.sh

# 推理 + GPT 评测一起（不设 OPENAI_API_KEY 则只推理，评测可事后补）
OPENAI_API_KEY=sk-... OPENAI_API_BASE=https://api.openai.com/v1 \
  bash scripts/eval_diff/video/run_all.sh

# 只对已有 merge.jsonl 补 GPT 评测
OPENAI_API_KEY=sk-... bash scripts/eval_diff/video/eval_qa.sh \
  eval/GPT_Zero_Shot_QA/MSVD_Zero_Shot_QA/Video-LLaVA-7B_diff_keep198
```

输出：`eval/GPT_Zero_Shot_QA/<数据集>/<实验名>/merge.jsonl`（预测），
`gpt3.5/`（逐条 GPT 判定），`results.json` + 终端打印 Accuracy / Score。

## 4. 剪枝预算（KEEP_TOKENS）

预算按 SparseVLM 逐层平均口径（层 0–1 全量，之后 `(2,t1) (6,t2) (15,t3)` 剪枝，
`avg = (2·2048 + 4·t1 + 9·t2 + 17·t3)/32`）。调度表见 `common.sh` 与
`llava/model/language_model/videollava_diff.py`：

| KEEP_TOKENS | 调度 (layer:target) | 说明 |
|---|---|---|
| **198** | `2:162,6:84,15:49` | **SparseVLM+ 论文设置（默认）** |
| 228 / 341 / 455 / 683 / 910 | 见 common.sh | 图像 64/96/128/192/256 预算 ×(2048/576) 等效 |
| 512 / 1024 | 见 common.sh | FastV 风格 25% / 50% 预算 |
| 2048 | 不剪枝 | 上界/健全性检查 |

其他可调环境变量（均有默认值）：`FASTV_K`、`FASTV_DIFF_LAMBDA_TT`、
`FASTV_DIFF_STAGE2_LAYER_OFFSET`、`FASTV_DIFF_STAGE2_DIVERSITY_GAMMA`、
`FASTV_ROPE_POSITIONS`（absolute/relative）、`FASTV_ROPE_TABLE_LEN`、
`FASTV_PRUNE_SCHEDULE`（直接给 `layer:target` 串覆盖预算表）、
`NO_FASTV_DIFF=1`（退回纯注意力排序，FastV 消融）、`MAX_NEW_TOKENS`、
`SKIP_GPT_EVAL=1`。

## 5. 与官方实现的已知对齐点

- 提示词 `''.join(['<image>']*8) + '\n' + 问题`、conv `llava_v1`、贪心解码、
  `max_new_tokens=1024`、停止词，均与官方 `run_inference_video_qa.py` 相同。
- 视频预处理走官方 LanguageBind processor（decord 均匀采 8 帧、/255、OpenAI
  归一化、短边 224 + 中心裁剪）。注意官方代码在 eval 时也带
  `RandomHorizontalFlipVideo(p=0.5)`（上游即如此，官方结果就是这么跑的），
  这会带来极小的随机性；为与官方严格一致未做改动。
- LanguageBind 视频塔每帧实际输出 **257** 个特征（含 CLS，官方 `feature_select`
  返回全部），即每条视频 8×257=2056 个视觉 token（论文习惯记作 2048）。
  推理入口会在首个样本上实测并打印 `tokens_per_frame`，剪枝跨度用实测值。
- GPT 评测 `eval_video_qa.py` 为官方文件逐字拷贝（gpt-3.5-turbo、官方 system/user
  提示词、`yes/(yes+no)` Accuracy 与 0–5 Score）。
- 多 GPU 分块时 `test_a.json` 与 `test_q.json` 同步分块（与官方 Video-LLaVA 一致；
  SparseVLMs video 分支把答案分块注释掉了，chunk≥1 的 `answer` 字段会错位——
  本入口已按官方修正）。
