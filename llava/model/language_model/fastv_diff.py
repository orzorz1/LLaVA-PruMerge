# coding=utf-8
"""串行双差分视觉 token 打分，供 FastV 风格剪枝使用。

串行两步评估：
  第一步 r_i — query-to-token：定位问题直接相关的目标 token
  第二步 c_i — query-guided token-to-token：用 r 加权，找与目标紧密关联的区域
  另外支持用"相关性 - 多样性惩罚"的贪心策略挑 token
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

SECOND_STAGE_DIVERSITY_GAMMA = 0.20
PRIORITY_HEADS_K = 14  # SparseVLM+ §4.3: top text→visual heads for pruning scores

# 小实验写死：softmax 权重 + 降低 c 权重（串行 c 信息量低于并行版）
_SOFTMAX_TAU = 1.0   # w=softmax(r/tau)；tau 越大越接近均匀列平均（并行版）
_LAMBDA_TT = 0.3     # s = lambda * c + r；建议 0.2–0.5


def _ate_diff_1d(x: torch.Tensor) -> torch.Tensor:
    """留一差分：score_i = x_i - Avg_{k!=i}(x_k) = (n * x_i - sum(x)) / (n - 1)"""
    n = x.numel()
    if n <= 1:
        return torch.zeros_like(x)
    total = x.sum()
    return (n * x - total) / (n - 1)


def _diverse_greedy_topk_indices(
    scores: torch.Tensor,
    image_hidden: torch.Tensor,
    k: int,
    *,
    gamma: float = SECOND_STAGE_DIVERSITY_GAMMA,
) -> torch.Tensor:
    """MMR-like greedy top-k: relevance 减去与已选 token 的最大相似度惩罚。"""
    n = scores.numel()
    if n == 0:
        return torch.empty(0, device=scores.device, dtype=torch.long)
    if k >= n:
        return torch.arange(n, device=scores.device, dtype=torch.long)

    rel = scores.to(dtype=torch.float32)
    rel = rel / rel.abs().mean().clamp(min=1e-6)

    feats = F.normalize(image_hidden.to(dtype=torch.float32), p=2, dim=-1)
    sim = torch.clamp(feats @ feats.transpose(0, 1), min=0.0)

    available = torch.ones(n, device=scores.device, dtype=torch.bool)
    first = int(torch.argmax(rel).item())
    selected = [first]
    available[first] = False
    max_sim = sim[first].clone()

    while len(selected) < k:
        objective = rel - float(gamma) * max_sim
        objective = objective.masked_fill(~available, float("-inf"))
        nxt = int(torch.argmax(objective).item())
        selected.append(nxt)
        available[nxt] = False
        max_sim = torch.maximum(max_sim, sim[nxt])

    return torch.tensor(selected, device=scores.device, dtype=torch.long)


def fastv_diff_image_scores(
    attn_avg: torch.Tensor,
    sys_len: int,
    n_img: int,
    *,
    lambda_tt: float = 1.0,
    question_row_index: int = -1,
    candidate_local_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    串行双差分打分：先 query-to-token，再 query-guided token-to-token。

    第一步 r_i — 问题→图像：
      取图像块之后的 token（问题/文本）对图像列的注意力列和，做留一差分。
      定位问题直接相关的目标 token。

    第二步 c_i — query-guided token-to-token：
      w = softmax(r / tau)，保留全体 token 投票；tau 大时 w 趋近均匀（并行版 col-mean）。
      用 w 对图像内部对称注意力矩阵按行加权求列和，做留一差分。

    最终  s_i = lambda * c_i + r_i  （lambda 见模块常量 _LAMBDA_TT）
    """
    if attn_avg.dim() != 2 or attn_avg.shape[0] != attn_avg.shape[1]:
        raise ValueError(f"attn_avg must be square 2D, got {tuple(attn_avg.shape)}")
    L = attn_avg.shape[0]
    img_start = int(sys_len)
    img_end = min(img_start + int(n_img), L)
    n_eff = img_end - img_start
    if n_eff <= 0:
        return torch.zeros(0, device=attn_avg.device, dtype=attn_avg.dtype)

    device = attn_avg.device
    dtype = attn_avg.dtype

    if candidate_local_indices is not None:
        candidate_local_indices = candidate_local_indices.to(device=device, dtype=torch.long)
        candidate_local_indices = candidate_local_indices[
            (candidate_local_indices >= 0) & (candidate_local_indices < n_eff)
        ].unique(sorted=True)
        if candidate_local_indices.numel() == 0:
            return torch.zeros(0, device=device, dtype=dtype)
        candidate_global_indices = candidate_local_indices + img_start
    else:
        candidate_global_indices = None

    # ---- 第一步：r_i — 问题→图像，先找问题直接相关的 token ----
    n_q = L - img_end
    if n_q > 0:
        if candidate_global_indices is not None:
            q_to_img = attn_avg[img_end:].index_select(1, candidate_global_indices)
        else:
            q_to_img = attn_avg[img_end:, img_start:img_end]      # [n_q, n_eff]
        q_col_sums = q_to_img.sum(dim=0)
        r = _ate_diff_1d(q_col_sums)
    else:
        score_len = int(candidate_local_indices.numel()) if candidate_global_indices is not None else n_eff
        r = torch.zeros(score_len, device=device, dtype=dtype)

    # ---- 第二步：c_i — 用 r 加权的 token-token，找与目标紧密关联的区域 ----
    if candidate_global_indices is not None:
        m = attn_avg.index_select(0, candidate_global_indices).index_select(1, candidate_global_indices)
    else:
        m = attn_avg[img_start:img_end, img_start:img_end]       # [n_eff, n_eff]
    m_sym = (m + m.transpose(0, 1)) / 2.0                        # [n_eff, n_eff]

    tau = max(float(_SOFTMAX_TAU), 1e-6)
    w = torch.softmax(r / tau, dim=0)

    c_weighted = (m_sym * w.unsqueeze(1)).sum(dim=0)             # [n_eff]
    c = _ate_diff_1d(c_weighted)                                 # [n_eff]

    return float(lambda_tt) * c + r


def fastv_image_topk_indices(
    attn_avg: torch.Tensor,
    sys_len: int,
    n_img: int,
    attention_rank: int,
    *,
    use_diff: bool,
    lambda_tt: float = 1.0,
    question_row_index: int = -1,
) -> torch.Tensor:
    """
    给出图像 token 段中"需要保留的 topk 全局索引"。

    use_diff=True  → 用 fastv_diff_image_scores 做双差分 scores
    use_diff=False → 退回原始 FastV：用 attn_avg[question, img] 作为 scores
    """
    device = attn_avg.device
    l_max = attn_avg.shape[0]
    img_start = int(sys_len)
    img_end = min(img_start + int(n_img), l_max)
    n_eff = max(img_end - img_start, 0)
    k = min(int(attention_rank), n_eff) if n_eff else 0
    k = max(k, 1) if n_eff > 0 else 0

    if n_eff == 0:
        return torch.tensor([], device=device, dtype=torch.long)

    if use_diff:
        scores = fastv_diff_image_scores(
            attn_avg,
            sys_len,
            n_img,
            lambda_tt=lambda_tt,
            question_row_index=question_row_index,
        )
    else:
        qi = question_row_index % l_max
        scores = attn_avg[qi, img_start:img_end]

    top_local = scores.topk(k, dim=-1).indices
    return top_local + img_start


def fastv_image_topk_indices_diverse(
    attn_avg: torch.Tensor,
    image_hidden: torch.Tensor,
    sys_len: int,
    n_img: int,
    attention_rank: int,
    *,
    use_diff: bool,
    lambda_tt: float = 1.0,
    question_row_index: int = -1,
    gamma: float = SECOND_STAGE_DIVERSITY_GAMMA,
    candidate_local_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """使用相关性 + 多样性贪心挑选视觉 token。"""
    device = attn_avg.device
    l_max = attn_avg.shape[0]
    img_start = int(sys_len)
    img_end = min(img_start + int(n_img), l_max)
    n_eff = max(img_end - img_start, 0)
    k = min(int(attention_rank), n_eff) if n_eff else 0
    k = max(k, 1) if n_eff > 0 else 0

    if n_eff == 0:
        return torch.tensor([], device=device, dtype=torch.long)

    if candidate_local_indices is not None:
        candidate_local_indices = candidate_local_indices.to(device=device, dtype=torch.long)
        candidate_local_indices = candidate_local_indices[
            (candidate_local_indices >= 0) & (candidate_local_indices < n_eff)
        ]
        if candidate_local_indices.numel() == 0:
            return torch.tensor([], device=device, dtype=torch.long)
        candidate_local_indices = candidate_local_indices.unique(sorted=True)
        k = min(k, int(candidate_local_indices.numel()))

    if use_diff and candidate_local_indices is not None:
        candidate_scores = fastv_diff_image_scores(
            attn_avg,
            sys_len,
            n_img,
            lambda_tt=lambda_tt,
            question_row_index=question_row_index,
            candidate_local_indices=candidate_local_indices,
        )
        candidate_hidden = image_hidden[:n_eff][candidate_local_indices]
        top_candidate_local = _diverse_greedy_topk_indices(candidate_scores, candidate_hidden, k, gamma=gamma)
        top_local = candidate_local_indices[top_candidate_local]
        return top_local + img_start

    if use_diff:
        scores = fastv_diff_image_scores(
            attn_avg,
            sys_len,
            n_img,
            lambda_tt=lambda_tt,
            question_row_index=question_row_index,
        )
    else:
        qi = question_row_index % l_max
        scores = attn_avg[qi, img_start:img_end]

    if candidate_local_indices is not None:
        candidate_scores = scores[candidate_local_indices]
        candidate_hidden = image_hidden[:n_eff][candidate_local_indices]
        top_candidate_local = _diverse_greedy_topk_indices(candidate_scores, candidate_hidden, k, gamma=gamma)
        top_local = candidate_local_indices[top_candidate_local]
    else:
        top_local = _diverse_greedy_topk_indices(scores, image_hidden[:n_eff], k, gamma=gamma)
    return top_local + img_start
