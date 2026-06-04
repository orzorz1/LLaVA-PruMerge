# Introduction 思路简洁版

## 核心故事

LVLM 的视觉 token 数量大，推理成本高；但问题不只是剪掉低分 token，而是在有限 token budget 下保留与当前问题更相关、上下文更充分且冗余更低的视觉 token。

现有方法主要依赖注意力强度、特征相似性、空间先验、文本-视觉相关性或成对冗余等启发式指标进行排序剪枝。本文关注的问题是：这些指标往往混合了跨模态语义相关性、任务无关视觉显著性和模态内冗余，因此高分 token 不一定就是当前问题真正需要保留的 token。

本文的主线是：

> 视觉 token 剪枝不应仅依赖启发式显著性排序，而应通过反事实背景扣除抑制任务无关响应，并解耦跨模态语义相关性与视觉上下文支持，从而选择更适合当前问题的紧凑视觉 token 子集。

## 六段式逻辑

### 1. LVLM 的视觉 token 成本问题

LVLM 将 LLM 扩展到多模态任务，通过将视觉输入表示成 visual tokens，使语言模型能够处理图像和文本。  
这种范式可以复用预训练 LLM 的语言理解和推理能力，但视觉内容被表示成密集 token 序列后，会增加语言模型需要处理的输入长度。  
在高分辨率图像、多图输入和视频输入中，visual token sequence 会快速增长，显著增加推理成本。  
已有研究表明，长视觉 token 序列并非都同等有用，很多 token 携带重叠信息或对当前推理贡献有限。  
因此，visual token reduction 是提升 LVLM 推理效率的直接方向。

### 2. 现有 pruning 方法的共同范式

现有 visual token pruning 方法通常根据 token-level importance estimates 选择较小的视觉 token 子集。  
代表性方法包括基于早层注意力的 FastV、结合 CLS-to-patch attention 与 token merging 的 LLaVA-PruMerge，以及引入 text-guided progressive sparsification 的 SparseVLM。  
后续方法进一步使用 attention distribution fitting、visual-aware costs、positional-bias analysis 或 duplication-aware selection 改进打分与选择策略。  
这些方法证明 LVLM 可以容忍较大幅度的视觉 token reduction，但剪枝决策仍主要来自启发式指标。

需要在段尾自然转向本文问题：

> 这些指标可以暴露 saliency 或 compactness，但并不显式区分 question-related visual information、task-irrelevant saliency 和 redundant token responses。

### 3. 核心问题：启发式分数混合了相关性、显著性和冗余

这一段是 introduction 的核心问题段，不再展开成三类独立错误，而是收束为一个大问题：

> 现有启发式指标往往将跨模态语义相关性、任务无关视觉显著性和模态内冗余混入同一个 ranking score。

一个 token 得分高，可能是因为它与问题相关，也可能只是因为它视觉上突出、结构上中心、或与许多其他 token 相似。  
一个 token 原始响应不高，也可能属于问题相关区域，或为关键 token 提供局部视觉上下文。  
因此，核心挑战不是简单按 apparent importance 排序，而是在剪枝前区分 question-related information 与 task-irrelevant / redundant responses。

这一段的作用是把现有方法的局限讲清楚，为反事实视角铺垫：

> 单一启发式分数不可靠，因为它无法判断 token 的高响应究竟来自当前问题所需的信息，还是来自无关显著性、结构聚合或冗余响应。

### 4. 本文动机：反事实视角下的 token 选择

这一段先讲动机，再讲方法，不要直接堆模块。

由于原始 token response 会受到任务无关视觉显著性、结构聚合和问题无关背景响应影响，剪枝不应直接信任绝对分数。  
更合理的做法是引入 counterfactual / background-subtracted view：在扣除背景响应后，重新估计 token 对当前问题的相对贡献。  
这样，token score 不再只是“响应强不强”，而更接近“该 token 在当前问题条件下是否仍然贡献有效信息”。

这一段可以落到新的问题定义：

> visual token pruning is formulated as progressive counterfactual selection, where token importance is estimated after suppressing task-irrelevant background responses.

### 5. 方法设计：先语义相关，再上下文支持

这一段讲本文方法，但避免写成 “query-to-token + token-to-token 两个模块堆叠”。重点是解耦两个选择目标。

第一步，query-to-token counterfactual reasoning 用于评估跨模态语义相关性，找出与当前问题语义直接相关的候选视觉 token。  
这一步回答的是：当前问题首先需要关注哪些视觉信息。

第二步，token-to-token interaction 用于寻找能够与这些问题相关 token 共同形成视觉上下文支持的 token。  
它不是简单判断哪些 token 重复，而是识别哪些 token 能与候选 token 一起提供场景、关系、局部结构或辅助上下文。  
在此基础上，再减少候选集合内部的信息重叠，使最终 token subset 既与问题相关，又具备充分上下文，同时冗余更低。

两阶段 coarse-to-fine pruning 用于把粗筛和精筛分开：

1. 第一阶段高召回删除明显无关 token，降低噪声和计算负担。
2. 第二阶段在更干净的候选上下文中重新评估 token 贡献和上下文支持，完成最终选择。

这一段的中心表达可以是：

> The framework first identifies question-related candidate tokens, then expands and refines the subset through token-token context modeling, resulting in a compact token subset with stronger question relevance and lower redundancy.

### 6. 贡献总结

Introduction 末尾建议突出四点贡献：

1. **Problem formulation**  
   将 visual token pruning 从 heuristic saliency ranking 改写为 progressive counterfactual selection。

2. **Counterfactual scoring**  
   通过 differential background subtraction 抑制任务无关视觉显著性、结构聚合和语言先验造成的 spurious token responses。

3. **Decoupled token selection**  
   解耦跨模态语义相关性和视觉上下文支持：先定位问题相关 token，再选择能与其共同形成上下文的视觉 token，并降低冗余。

4. **Empirical validation**  
   在 VQAv2、GQA、TextVQA 等 benchmark 上验证 accuracy-efficiency trade-off，并在相同 token budget 下优于现有 pruning 方法。

## 一句话版本

该方法将视觉 token 剪枝从启发式显著性排序转化为基于反事实的 token 选择：在抑制任务无关背景响应后，先识别与当前问题相关的候选 token，再保留能够与这些候选 token 共同形成视觉上下文支持且冗余更低的视觉 token 子集。
