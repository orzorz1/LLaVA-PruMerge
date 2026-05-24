# Related Work 写作规划

## 总体目标

Related Work 不要写成文献堆砌，也不要写成 Introduction 的重复推导。它的作用是说明三件事：

- 这个问题属于哪条研究线；
- 最接近的方法通常怎么做、有什么共同局限；
- 本文和这些方法的区别在哪里。

本文的 Related Work 建议写成三段，每段一个主题。

---

## 1. Efficient Vision-Language Models and Visual Token Compression

这一段回答：

> 已有工作如何降低 VLM 推理成本？

这一段负责交代大背景：为什么需要压缩视觉 token，以及本文属于哪条高效 VLM 研究线。

要写的内容：

- 大型 VLM 通常将图像编码成大量视觉 token。
- 较长的视觉 token 序列会增加 attention 计算、显存占用和推理延迟。
- 相关工作主要从几个方向提升效率：
  - `visual token pruning`：直接删除部分视觉 token；
  - `token merging / token compression`：合并或压缩相似 token；
  - `dynamic resolution / adaptive token allocation`：根据图像或任务动态分配视觉 token；
  - `lightweight inference / early exiting`：减少模型推理路径或计算层数。
- 这些方法的共同目标是减少视觉 token 带来的计算负担。
- 本文聚焦 inference-time visual token pruning，即在不改模型主体结构、不额外训练模型的情况下，直接在推理时减少视觉 token。

这一段不要重点批评已有方法，只需要把本文放到 efficient VLM / visual token compression 这条线里。

段落落脚点：

> 本文关注的是视觉 token 剪枝问题，即在有限 token budget 下决定哪些视觉信息应该被保留。

可用英文落脚句：

> Different from architecture-level acceleration, our work focuses on inference-time visual token pruning, where the key challenge is to decide which visual tokens should be preserved under a limited budget.

---

## 2. Importance-Based Visual Token Pruning

这一段回答：

> 最直接相关的 pruning 方法有什么共同问题？

这一段是最核心的 Related Work，因为它对应本文最直接的 baseline。

建议标题用：

> Importance-Based Visual Token Pruning

不建议用：

> Visual Token Pruning with Proxy Scores

原因是 `proxy score` 可以作为正文里的批评性表述，但不太像该方向通用的小节标题。更常见、更自然的说法是 `importance score`、`importance criterion`、`attention score`、`saliency-based pruning`。

要写的内容：

- 现有 visual token pruning 方法通常需要为每个 token 估计一个 importance score。
- 常见 scoring 信号包括：
  - `attention magnitude`；
  - `feature norm`；
  - `similarity to text/query`；
  - `token redundancy / pairwise similarity`；
  - `saliency-style heuristic`。
- 代表性工作可以放：
  - `FastV`：基于 attention / text-to-image 相关性做 pruning；
  - `PruMerge`：基于相似性、冗余度进行 pruning 或 merging；
  - 其他 token pruning / token merging baseline。
- 这些方法计算简单，能有效降低 token 数量。
- 但它们的共同假设是：这些 proxy / heuristic importance scores 可以代表 token 的真实重要性。
- 本文要指出的问题是：这些分数往往更接近显著性、高响应或冗余度，不一定等价于当前问题的回答必要性。
- 在高压缩率下，这类方法可能保留视觉上显眼但和答案无关的区域，也可能删除不显眼但属于关键证据的 token。
- 结尾引出本文方法：需要把 visual token pruning 从 saliency ranking 改写成 evidence selection。

这一段的核心作用：

> 把本文的 gap 定义清楚：现有方法的问题不是只在于压缩率，而在于 token selection objective 偏向 saliency ranking，而不是 evidence selection。

段落落脚点：

> 本文将 visual token pruning 重新表述为 evidence selection，而不是单纯的 importance-score ranking。

可用英文落脚句：

> In contrast, we argue that visual token pruning should not be treated as proxy-based saliency ranking, but as selecting a compact subset of answer-supporting evidence.

---

## 3. Evidence Grounding and Causal Debiasing

这一段回答：

> 本文的 evidence / differential 思想和哪些已有研究相关？

这一段负责支撑本文的 evidence-aware 和 differential subtraction 叙事。

要写的内容：

- VQA / VLM 相关研究指出，模型容易依赖语言先验、视觉 shortcut 或表面相关性，而不是真实视觉证据。
- 相关方向包括：
  - `VQA debiasing`；
  - `counterfactual / causal VQA`；
  - `hallucination mitigation in LVLMs`；
  - `visual grounding / evidence grounding`；
  - `scene graph reasoning / scene graph grounding`。
- 这些工作共同强调：
  - raw correlation 不一定可靠；
  - 需要通过 grounding、counterfactual reasoning 或 causal debiasing 找到真正支持答案的证据。
- 本地参考 `SGG_ICML.pdf` 可以作为这一段的重要相关工作：
  - 它使用 node-node 和 query-node differential modeling；
  - 通过 baseline subtraction 扣除结构偏置和语言偏置；
  - 将 raw association 转换为 relative causal / evidential contribution。
- 本文和这些工作的区别：
  - 这些方法多数作用在显式区域、对象、scene graph node 或生成阶段；
  - 本文作用在 dense visual token pruning 上；
  - 本文目标不是生成解释或做图推理，而是在压缩阶段保留更可靠的 evidence token。

这一段不要写成 scene graph reasoning 综述，否则会偏离本文主题。scene graph / causal grounding 只作为 evidence grounding 和 differential debiasing 的相关思想来源。

段落落脚点：

> 不同于已有 evidence grounding 方法主要处理显式 graph node 或 region，本文直接在 dense visual tokens 上进行差分证据选择。

可用英文落脚句：

> Unlike prior evidence grounding methods that operate on explicit regions or graph nodes, our method introduces differential evidence selection directly into dense visual token pruning.

---

## 三段整体逻辑

这三段串起来的逻辑是：

1. 大家都在做高效 VLM，视觉 token 压缩是重要方向。
2. 但现有 visual token pruning 主要靠 importance / proxy score，容易把显著性当成回答必要性。
3. evidence grounding / causal debiasing 提供了更合理的视角，本文把它引入 dense visual token pruning。

---

## 推荐三段标题

最终 Related Work 可以使用以下标题：

1. `Efficient Vision-Language Models and Visual Token Compression`
2. `Importance-Based Visual Token Pruning`
3. `Evidence Grounding and Causal Debiasing`

如果想沿用更直白但略弱的标题，也可以写成：

1. `Efficient Vision-Language Models`
2. `Proxy-Based Visual Token Pruning`
3. `Evidence Grounding and Causal Debiasing`

其中第二个标题里的 `Proxy-Based` 可以用，但正文里要解释为 `importance scores such as attention magnitude, feature norm, and similarity`，不要只写 `proxy score` 而不展开。

如果想标题更短，也可以写成：

1. `Efficient Vision-Language Models`
2. `Visual Token Pruning`
3. `Evidence Grounding and Debiasing`

建议优先使用第一组，因为它们更清楚地对应本文贡献。

---

## 写作注意事项

- 不要把 Related Work 写成“为什么我们的方法合理”的连续推导，那会像 Introduction。
- 每段都应先介绍已有工作，再指出和本文相关的局限或区别。
- 第二段要重点写，因为它直接对应 FastV、PruMerge 等 visual token pruning baseline。
- 第三段要控制篇幅，避免变成 scene graph reasoning 的大综述。
- `proxy score` 可以在正文里使用，但小节标题建议用 `Importance-Based Visual Token Pruning`。
- `SGG_ICML.pdf` 适合作为 differential debiasing 的参考，而不是本文的直接 baseline。
