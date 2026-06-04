# Introduction 思路简洁版

## 核心故事
LVLM 的视觉 token 很多，推理成本高；但问题不只是剪掉低分 token，而是在有限 token budget 下保留能够支撑当前问题回答的视觉证据。

现有方法主要问“哪些 token 看起来重要”，而本文关注“哪些 token 是回答当前问题所需的证据”。

## 六段式逻辑

### 1. LVLM 的 token 成本问题

LVLM 将 LLM 扩展到多模态任务，通过将视觉输入表示成 visual tokens，使语言模型能够处理图像和文本。  
这种范式可以复用预训练 LLM 的语言理解和推理能力，但视觉内容被表示成密集 token 序列后，会增加语言模型需要处理的输入长度。  
在高分辨率图像、多图输入和视频输入中，visual token sequence 会快速增长，显著增加推理成本。  
已有研究表明，长视觉 token 序列并非都同等有用，很多 token 携带重叠信息或对当前推理贡献有限。  
因此，visual token reduction 是提升 LVLM 推理效率的直接方向。

### 2. 现有 pruning 方法的共同范式

现有 visual token pruning 方法通常为每个 token 分配 importance score，然后保留 top-ranked tokens。  
这些 score 可能来自 attention、feature similarity、text-visual relevance、spatial prior 或 redundancy。  
这些方法可以减少 token 数量并提升效率，但大多仍将 pruning 视为 proxy-based ranking。

> 高 proxy score 并不一定意味着该 token 是回答当前问题所需的证据。

### 3. 核心问题：Saliency is not evidence

在多模态推理中，视觉显著性或 proxy score 不等价于证据必要性。

主要问题有三类：

1. **显著但无关**：高响应区域可能只是视觉上突出，但与问题无关。
2. **不显著但有用**：OCR、局部属性、计数对象、空间关系等 token 可能单独分数不高，但组合后对答案有用。
3. **伪重要性**：语言先验、对象共现、背景显著性或结构聚合可能抬高无关 token 的分数。

因此，本文的核心挑战不是找最显著 token，而是构造一个能支撑当前问题回答的紧凑视觉证据子集。

### 4. 本文视角：Evidence subset construction

本文将 visual token pruning 重新表述为：

> question-conditioned evidence subset construction

也就是在给定问题和固定 token budget 下，选择一个紧凑的 visual token subset，使其更好地支持当前问题回答。

方法从两个角度估计 token necessity：

- **Task-level necessity**：通过 query-to-token interaction 衡量 token 与当前问题语义的直接相关性。
- **Structural necessity**：通过 token-to-token interaction 衡量 token 是否能与其他候选证据形成上下文支持。

### 5. 方法设计动机

仅有 token score 还不够，因为 ranking 和 subset selection 不是一回事。

本文设计包括三部分：

1. **Background-subtracted scoring**  
   减少视觉显著性、结构聚合和语言先验造成的伪重要性。

2. **Redundancy-aware selection**  
   避免 token budget 被多个相似 token 占用，保留更互补的证据。

3. **Coarse-to-fine pruning**  
   第一阶段高召回去掉明显无关 token，第二阶段在更干净的上下文中精细选择最终证据子集。

这些模块共同服务于一个目标：

> 保留 compact, low-redundancy, question-conditioned visual evidence，而不是简单保留高分 token。

### 6. 贡献总结

Introduction 末尾建议突出四点贡献：

1. **Problem formulation**  
   将 visual token pruning 从 proxy-based saliency ranking 改写为 question-conditioned evidence subset construction。

2. **Necessity estimation**  
   提出 task-level 和 structural necessity，分别建模问题相关性和视觉证据上下文。

3. **Subset selection mechanism**  
   结合 background-subtracted scoring、redundancy-aware selection 和 coarse-to-fine pruning，构造紧凑证据子集。

4. **Empirical validation**  
   在多个 LVLM benchmark 上评估 accuracy-efficiency trade-off、ablation effects 和 retained-token behavior。
