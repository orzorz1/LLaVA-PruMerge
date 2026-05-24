# Introduction 写作思路

本文 Introduction 最好不要写成“我们提出了一个 token pruning 方法”，而要写成一个更强的故事：

> LVLM 的视觉 token 冗余很严重，但问题的关键不是简单剪掉低分 token，而是在有限 token budget 下保留足以支撑当前问题回答的视觉证据。

因此，Introduction 的主线应是：

> 效率问题 -> 现有剪枝方法 -> 显著性 proxy 的局限 -> 证据必要性视角 -> 方法设计 -> 实验贡献

调研报告 `笔记/paper/ref/introduction调研.pdf` 支持这条主线：现有 visual token pruning 方法大多围绕 attention/importance、similarity/redundancy 或 diversity signals 展开；同时 VQA/LVLM 文献反复指出，模型可能依赖语言先验、对象共现、背景 shortcut 或幻觉式生成，而不是可靠视觉证据。因此，本文最有辨识度的切入点应是 **从 saliency-based pruning 转向 question-conditioned evidence subset construction**。

---

## 1. 总体判断

### 四步讲故事

Introduction 可以先在脑中压成四步：

1. **视觉 token 多，效率低**  
   LVLM 将图像编码成大量 visual tokens，并把它们作为 visual prefix 送入 LLM。这个范式带来强多模态能力，但推理成本会随 visual prefix length 增长。

2. **现有剪枝多数依赖 proxy score**  
   现有方法通常用 attention、feature norm、activation、similarity、redundancy 或 diversity 等指标给 token 排名，再保留 top-k。它们隐含的假设是：高分 token 就是应该被保留的 token。

3. **这个假设在多模态推理中不可靠**  
   VLM 的回答不是只由视觉显著性决定，而是由问题条件下的证据链决定。高分 token 可能显著但无关，低显著 token 可能组合后必要，某些高分还可能来自语言先验、对象共现、结构聚合或背景显著性。

4. **本文重新定义 pruning 目标**  
   本文不是再提出一个更复杂的 scoring function，而是把 pruning 目标从 saliency ranking 改为 question-conditioned evidence subset construction。

这四步可以浓缩成全文主叙事：

> Existing pruning methods mainly ask which visual tokens are salient, while we ask which visual tokens are necessary evidence for answering the question.

进一步连接方法动机：

> This shift is important because saliency-based scores can be inflated by visual prominence, structural aggregation, or language priors, causing pruning methods to preserve misleading tokens and discard subtle but useful evidence.

### 更推荐的叙事版本

相比“提出一种更好的 pruning score”，更强的写法是：

> Visual token pruning should not be treated merely as saliency ranking, but as constructing a compact visual evidence subset that supports answering the given question.

中文理解：

> 视觉 token 剪枝不应该只是“按显著性排序后截断”，而应该是在问题条件下构造一个足以支撑回答的紧凑视觉证据集合。

### 必须降调的地方

这条主线有更高上限，但也需要更谨慎：

1. 不要写成 “we identify the truly necessary evidence”，除非有强 evidence annotation 或 causal evaluation。
2. 更稳的表达是 “answer-supporting evidence”、“evidence-relevant token subset”、“better aligned with answer-relevant evidence”。
3. 不要说 “necessary and sufficient evidence” 太绝对，可以说 “a compact evidence subset that supports the answer”。
4. 对语言先验、显著性偏置、结构聚合的表述用 “may be inflated by” 或 “can be affected by”，避免绝对化。
5. two-stage pruning 不要说“保证避免误删”，而应说 “mitigates premature hard selection”。

---

## 2. 六段式 Introduction 结构

建议写成 6 个自然段。每段承担一个独立功能。

---

### Paragraph 1: LVLM 能力与视觉前缀效率瓶颈

**目标：** 先建立问题重要性，不要一上来讲 pruning。

写作逻辑：

1. LVLMs 通过把视觉编码器提取的 image features 投影到语言模型 embedding space，使语言模型能够处理图像、文本和多模态推理任务。
2. 这种 visual-token-as-prefix 结构简单有效。
3. 但它也使推理成本高度依赖 visual token sequence 的长度。
4. 高分辨率图像、视频、多图输入和长上下文设置会进一步放大 visual prefix 带来的 self-attention、KV cache、memory 和 latency 成本。

这一段的核心作用：

> LVLM 很强，但视觉 token 太多，推理成本高。

可用核心句：

> However, this visual-token-as-prefix paradigm also makes inference cost highly sensitive to the length of the visual token sequence.

写作边界：

- 不要展开 LVLM 架构史。
- 不要一开始就讲“我们剪 token”。
- 不要过度引用基础模型，1-2 个代表即可。

---

### Paragraph 2: 现有 visual token pruning 的基本范式

**目标：** 承认已有 pruning 方法有效，并概括其共同范式。

写作逻辑：

1. 为降低 visual prefix 成本，已有方法开始做 visual token reduction / pruning。
2. 主流范式是：给每个 visual token 打一个 importance score，然后保留 top-ranked tokens。
3. 分数来源包括 attention、activation、CLS-to-patch attention、text-visual similarity、feature similarity、spatial prior、redundancy 或 diversity。
4. FastV、LLaVA-PruMerge、SparseVLM、FitPrune、TopV、VisPruner、DART 等从不同角度改进 pruning signal、挂载阶段、训练需求和去冗余方式。
5. 这些方法确实能减少 token 数量，并提升推理效率。

这一段段尾需要埋下转折：

> Despite their effectiveness, most existing methods still reduce visual tokens by estimating token saliency, relevance, or redundancy, implicitly assuming that highly scored tokens are also the most useful ones for downstream reasoning.

写作边界：

- 不要逐篇展开 Related Work。
- 不要直接贬低前人。
- 这段重点是从“已有方法有效”自然过渡到“但目标仍偏 saliency/proxy”。

---

### Paragraph 3: 核心 gap：Saliency 不等于 Evidence Necessity

**目标：** 这是 Introduction 里最重要的一段，要把论文从普通剪枝提升到 evidence-aware 视角。

核心观点：

> 视觉显著性、注意力强度、相似性或冗余度，不等价于回答当前问题所需的视觉证据。

建议展开三类失败模式：

1. **显著但无关**  
   图像中高响应、大面积、颜色鲜明或被大量 token 关注的区域，可能和当前问题无关。

2. **单独不显著但组合必要**  
   属性、关系、计数、空间位置、OCR 和局部细节往往需要多个 token 共同形成证据链。某个 token 单看分数不高，但和其他 token 组合后可能对答案必要。

3. **语言先验或共现导致虚高**  
   问题词和常见视觉概念存在共现关系，某些 token 可能因为 language prior、dataset bias、object co-occurrence 或 structural aggregation 被赋予虚高分数。

这段可以用一句话定调：

> Saliency is not evidence.

这一段要把问题定义拔高：

> 现有方法多问“哪个 token 看起来重要”，而本文关注“哪个 token 对回答当前问题有证据贡献”。

可用核心句：

> The key challenge is therefore not simply to identify salient visual tokens, but to preserve a compact set of visual evidence that supports answering the given question.

更强但需要谨慎的句子：

> A token should be preserved not merely because it receives a high proxy score, but because it contributes evidence for the current answer.

写作边界：

- 不要说现有方法完全不考虑问题，因为 SparseVLM、HICom 等已有 text guidance。
- 更准确地说：text relevance / attention relevance 仍不等于 evidence necessity。
- 不要写 “sufficient and necessary” 过强；用 “supports answering” 更稳。

---

### Paragraph 4: 重新定义任务：Question-Conditioned Evidence Subset Construction

**目标：** 正式提出本文观点，把 visual token pruning 重新定义为证据子集构造。

建议表述：

> We reformulate visual token pruning as question-conditioned evidence subset construction.

这一定义和普通 pruning 的区别：

- 普通 pruning：rank tokens by saliency or proxy importance and keep top-k。
- 本文视角：construct a compact visual evidence subset conditioned on the question。

然后介绍两个 necessity 视角：

1. **Task-level necessity**  
   对应 query-to-token interaction。  
   它回答：当前问题语义要求模型关注哪些视觉 token？  
   作用：建立 token 与问题之间的直接对齐。
   它可以让传统视觉显著性下低分、但与当前问题高度相关的 token 获得更高的 evidence-oriented score。例如 OCR、小物体、局部属性或空间关系 token 可能不显著，但在特定问题下是关键候选证据。

2. **Structural necessity**  
   对应 token-to-token interaction。  
   它回答：某个 token 是否能和其他候选证据一起形成稳定上下文支持？  
   作用：避免只保留几个最强触发器式 patch，而忽略证据链中的辅助信息。
   它可以保留和核心证据共同形成上下文的 supporting tokens，而不是只保留与问题词直接强相关的 token。

可用核心句：

> We estimate token necessity from two complementary perspectives: task-level necessity, which measures how visual tokens align with the question semantics, and structural necessity, which measures whether they participate in coherent visual context with other evidence tokens.

写作边界：

- 这里介绍方法思想，不写公式。
- 不要把两个分支写成随意堆叠的 trick。
- 要让读者看到：两个分支分别对应第 3 段的失败模式。

---

### Paragraph 5: 方法设计：去偏、去冗余、两阶段

**目标：** 解释为什么还需要 differential scoring、redundancy-aware selection 和 two-stage pruning。

这一段按三个机制写。

#### 1. Differential / background-subtracted scoring

动机：

- 绝对分数容易混入伪重要性。
- 伪重要性可能来自 visual saliency、structural aggregation、language prior 或 co-occurrence。

稳妥表述：

> We use background-subtracted scoring to reduce spurious importance induced by visual saliency, structural aggregation, and language priors.

注意：

- 不要把它写成严格因果识别。
- 更稳的说法是 “causal-effect-inspired” 或 “background-subtracted relative necessity modeling”。
- 它的作用不是让所有低分 token 变高，而是压低由显著性、结构聚合或语言先验造成的伪高分 token，从而释放 token budget 给更有证据贡献的 token。

#### 2. Redundancy-aware selection

动机：

- ranking 和 subset selection 不是一回事。
- 即使每个 token 分数合理，top-k 也可能选出一组高度相似的 token。
- 预算可能浪费在重复证据上。

核心句：

> Even with reliable token scores, selecting tokens independently by top-k ranking does not necessarily produce a compact and non-redundant evidence subset.

更准确的解释：

> Redundancy-aware selection can retain moderately scored but complementary evidence tokens over highly scored redundant ones.

逻辑边界：

- 如果最终只是 `final_score` 后直接 top-k，那么本质仍是 score ranking，只能说“传统 saliency 下低分的 token 在 evidence-aware score 下获得更高排名”。
- 如果确实有 redundancy-aware selection，才可以说“中等分但互补的 token 可以替代冗余高分 token 被保留”。

#### 3. Coarse-to-fine two-stage pruning

动机：

- 早期直接强剪枝容易过早硬承诺。
- 第一阶段应偏高召回，去掉明显无关 token。
- 中间让剩余 token 在若干层中重新上下文化。
- 第二阶段再做高精度证据选择。

核心句：

> A coarse-to-fine pruning strategy mitigates premature hard selection by first removing obvious noise and then refining the evidence subset after token re-contextualization.

段尾可用句：

> These designs allow the model to retain not merely high-response tokens, but a compact, debiased, and less redundant evidence set.

推荐在论文中使用的稳妥表述：

> Conventional saliency scores may assign low importance to subtle yet useful evidence. By combining query-conditioned relevance, structural support, and background-subtracted scoring, our method can promote such low-saliency tokens when they contribute to the answer. Moreover, redundancy-aware selection allows moderately scored but complementary tokens to be retained over redundant high-score tokens.

Introduction 中建议实际写成 1-2 句：

> Even with improved necessity estimation, independent top-k selection may waste the token budget on redundant evidence, and aggressive one-shot pruning may prematurely discard weak but useful cues. We therefore introduce redundancy-aware selection and a coarse-to-fine pruning strategy that first removes obvious noise with high recall and then refines the final evidence subset after token re-contextualization.

写作边界：

- 不要把这一段写成 Method 细节。
- Introduction 里只解释模块存在的必要性。
- 每个模块都要对应一个前文 gap。
- importance re-ranking 图、RankCorr、Jaccard@M 适合放在 Method analysis 或 Experiments analysis 中，用来证明两阶段不是重复计算，而是在粗筛去噪后重新识别证据；不建议放入 Introduction。

---

### Paragraph 6: 实验与贡献

**目标：** 总结贡献，说明验证方式。

如果实验结果已经稳定，可以写：

> Extensive experiments on multiple LVLM benchmarks demonstrate that our method achieves a better accuracy-efficiency trade-off than existing visual token pruning approaches under the same token budget.

如果实验还没完全稳定，建议保守：

> Experiments on multiple LVLM benchmarks are designed to evaluate whether evidence-aware token selection improves the accuracy-efficiency trade-off under fixed token budgets.

建议贡献写 3-4 点：

1. **Problem/Formulation**  
   We reformulate visual token pruning as question-conditioned evidence subset construction rather than saliency-based token ranking.

2. **Necessity Estimation**  
   We introduce task-level and structural necessity estimation to model question-token alignment and token-token evidence context.

3. **Selection Mechanism**  
   We design background-subtracted scoring, redundancy-aware selection, and coarse-to-fine pruning to suppress spurious importance and construct compact evidence subsets.

4. **Empirical Validation**  
   We evaluate the method under fixed token budgets and analyze whether retained tokens better preserve answer-supporting evidence.

写作边界：

- 没有最终实验数字时，不要写具体提升幅度。
- 如果没有 evidence overlap / hallucination / visual dependence 分析，不要过强声称“保留真正证据”。

---

## 3. 与调研报告的对应关系

调研报告支持 Introduction 中的几个关键论点。

### 3.1 现有 pruning 的方法谱系

调研报告把现有方法概括为：

- attention / importance based：FastV、SparseVLM、FitPrune 等；
- similarity / redundancy based：LLaVA-PruMerge、DART、VisPruner 等；
- diversity / subset selection based：CDPruner、D²Pruner、IDPruner 等。

Introduction 中不需要全部引用，但可以用这些工作支撑一句话：

> Existing methods differ in pruning signals and selection mechanisms, but most still rely on proxy importance, redundancy, or diversity criteria.

### 3.2 语言先验、幻觉与 shortcut

调研报告指出：

- VQA/VLM 容易受语言模式诱导，忽视视觉信息；
- LVLM 可能出现看似合理但不忠实于图像的答案；
- 注意力或显著性可能被 trap tokens、背景提示、对象共现影响；
- 可靠推理需要区分答案正确和证据可靠。

这些内容支撑 Paragraph 3 的 gap：

> saliency/relevance does not necessarily imply answer-supporting evidence.

### 3.3 子集选择与去冗余

调研报告指出：

- DPP、MMR、子模选择、最大独立集、聚类合并等都可用于去冗余或多样性选择；
- 单纯 top-k importance 容易产生冗余；
- 单纯 diversity 又可能保留无关噪声。

这些内容支撑 Paragraph 5：

> ranking and subset construction are different objectives.

### 3.4 实验验证

调研报告建议除 accuracy 外，还应考虑：

- fixed token budget 下的 accuracy-retention curve；
- hallucination / bias / visual dependence 测试；
- evidence overlap 或可视化分析；
- FLOPs、latency、memory / KV cache；
- ablation：necessity estimation、background subtraction、redundancy-aware selection、two-stage pruning。

这些内容可用于 Paragraph 6 的实验贡献，但 Introduction 中不要写太细。

---

## 4. 推荐段落骨架

### P1: Efficiency Bottleneck

LVLMs have achieved strong multimodal reasoning by representing images as visual tokens and feeding them into language models. However, long visual prefixes increase inference cost, especially for high-resolution images, videos, and multi-image inputs.

### P2: Existing Pruning

Existing visual token pruning methods reduce this cost by ranking tokens with attention, similarity, relevance, redundancy, or diversity signals. These methods are effective, but they usually treat pruning as proxy-based saliency or compactness ranking.

### P3: Key Gap

Saliency is not evidence necessity. A salient token may be irrelevant, a subtle token may be indispensable in combination with other cues, and token scores may be inflated by visual saliency, structural aggregation, or language priors.

### P4: Reformulation

We reformulate visual token pruning as question-conditioned evidence subset construction. Token necessity is estimated from task-level query-token interaction and structural token-token interaction.

### P5: Method Design

We use background-subtracted scoring to suppress spurious importance, redundancy-aware selection to avoid wasting budget on overlapping evidence, and coarse-to-fine pruning to mitigate premature hard selection.

### P6: Contributions

Experiments evaluate whether the proposed evidence-aware pruning improves the accuracy-efficiency trade-off and better preserves answer-supporting visual evidence under fixed token budgets.

---

## 5. 最核心的一句话

全文 Introduction 应围绕这一句展开：

> Visual token pruning should not be treated merely as saliency ranking, but as constructing a compact visual evidence subset that supports answering the given question.

如果要更保守：

> Visual token pruning should move beyond proxy-based saliency ranking toward question-conditioned evidence subset construction.

---

## 6. 推荐贡献列表

最终 Introduction 末尾建议写 3 点主贡献。

1. **Evidence-oriented formulation**  
   We identify the limitation of proxy-based visual token pruning and reformulate the task as question-conditioned evidence subset construction.

2. **Necessity-aware pruning framework**  
   We propose a dual-path necessity estimation framework that combines task-level query-token relevance and structural token-token support, together with background-subtracted scoring to suppress spurious importance.

3. **Compact evidence subset construction**  
   We introduce redundancy-aware and coarse-to-fine token selection to construct compact visual evidence subsets under fixed token budgets.

4. **Evaluation**  
   We validate the method on multiple LVLM benchmarks and analyze accuracy-efficiency trade-offs, ablation effects, and evidence preservation behavior.

如果版面紧，贡献 2 和 3 可以合并。

---

## 7. 写作风险与修正建议

### 风险 1：Claim 过强

不要写：

> We identify the necessary and sufficient visual evidence.

建议写：

> We select a compact token subset better aligned with answer-supporting evidence.

### 风险 2：把现有方法说得太弱

不要写：

> Existing methods ignore the question.

建议写：

> Existing methods have introduced task-aware or redundancy-aware signals, but these proxy signals do not necessarily measure evidence necessity.

### 风险 3：把 causal 说成严格因果

不要写：

> We estimate the causal effect of each token on the final answer.

建议写：

> We adopt a background-subtracted, causal-effect-inspired view to reduce spurious token importance.

### 风险 4：方法模块像堆 trick

每个模块必须对应前文一个问题：

- query-token：解决 question-conditioned relevance；
- token-token：解决 evidence context / structural support；
- differential：解决 spurious importance；
- redundancy-aware：解决 ranking 不等于 subset selection；
- two-stage：解决 premature hard selection。

---

## 8. 最终要点总结

1. Introduction 的主线采用：效率问题 -> 现有剪枝 -> proxy 局限 -> evidence necessity -> 方法 -> 实验贡献。
2. 核心观点是：视觉 token 剪枝不是简单 saliency ranking，而是 question-conditioned evidence subset construction。
3. 要明确区分 saliency、relevance 和 evidence necessity。
4. 三类失败模式最能支撑 gap：显著但无关、弱但组合必要、语言先验/共现导致虚高。
5. 方法设计要围绕 necessity estimation、background subtraction、redundancy-aware selection 和 coarse-to-fine pruning 展开。
6. 贡献列表建议聚焦 formulation、method、subset construction、evaluation。
7. 若实验还没完全支持 evidence preservation，Introduction 中要用保守措辞，避免 “necessary and sufficient evidence” 这类过强 claim。
