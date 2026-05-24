# Diff 方法故事线推敲版

这份笔记不直接写论文正文，只整理当前我对你方法的理解、可直接复用的叙事，以及我认为需要更谨慎表述的地方。

## 1. 当前最稳的核心问题定义

你想解决的不是“attention 不够好”这么简单，而是：

- 现有视觉 token 压缩方法大多依赖单一评分视角，例如 attention 强度、特征范数，或某一条跨模态注意力启发式。
- 这类分数更像是 **proxy saliency**，并不等价于某个 token 对最终答案的 **causal necessity**。
- 因此，方法容易保留“显眼但不必要”的 token，也容易遗漏“单独不显眼、但在证据链中不可缺”的 token。

更稳的说法是：

> Existing token pruning methods typically rely on a single-view proxy score for token importance. However, proxy saliency is not necessarily equivalent to answer-relevant causal necessity.

这里我建议把“单一视觉模态”改成“单一评分视角”或“单一重要性代理信号”。

原因是有些 baseline 并不完全是纯视觉模态，例如 FastV 本身就带有 query-conditioned attention。若直接写“只基于单一视觉模态”，容易被人反驳。

## 2. 你的方法真正做了什么

你的方法本质上不是在做“更聪明的 top-k”，而是在做：

> question-conditioned minimal evidence set construction

也就是在固定 token 预算下，构造一组既能回答问题、又尽量不冗余的最小证据集。

它包含三层逻辑：

### 2.1 任务性必要性

`query-to-token` 项回答：

> 当前问题到底要求我先看谁？

这部分负责捕捉和问题语义直接相关的视觉证据。

### 2.2 结构性必要性

`token-to-token` 项回答：

> 这些被问题激活的 token，是否只是表面相关，还是能与其他关键 token 共同构成稳定证据链？

这部分不是为了再找“显眼 token”，而是为了避免模型只盯住几个关键词触发的局部热点。

你的一个非常好的中文表达是：

> token-query 决定“该看谁”，token-token 决定“别看偏了”。

我建议翻成更论文一点的英文时，可写成：

> Query-token interaction localizes candidate evidence, while token-token interaction regularizes the evidence structure to prevent shortcut selection.

### 2.3 背景偏置扣除

`diff` 的关键不是“做差”本身，而是：

- 不直接把高分 token 当重要
- 而是看它相对其他 token 是否真正“超出背景”

你这里要扣掉的背景偏置至少可以讲成三类：

- structural bias：高频连接、上下文结构带来的虚高
- saliency bias：显著区域或高响应 patch 带来的虚高
- linguistic prior：问题词与常见视觉概念共现造成的虚高

所以 `diff` 的作用不是简单增强对比，而是：

> subtracting interventional background expectations to suppress spurious importance induced by structural frequency, visual saliency, and linguistic priors.

## 3. 更高级的故事主线

如果想比“问题相关的 token 压缩”再高级一点，我建议主线不要停在 saliency 上，而是上升到：

> We are not pruning by saliency; we are selecting evidence.

或者更完整一点：

> The goal of visual token compression is not to preserve the most attention-grabbing tokens, but to preserve the minimal set of visual evidence sufficient for faithful answer generation.

这句话能把你的方法和普通 heuristic pruning 拉开。

再进一步，可以把整篇文章讲成：

> Existing pruning methods rank tokens by apparent importance, whereas our method estimates token necessity from two complementary causal views and turns token pruning into evidence set construction.

这个版本比“我们又提出一个更好的分数”高级得多。

## 4. 你现在这套方法最像什么

基于当前代码实现，你的方法可以被概括成：

1. 用 `query-to-token` 差分估计任务性必要性
2. 用 `token-to-token` 差分估计结构性必要性
3. 用背景均值扣除抑制伪重要性
4. 用 diversity-aware greedy selection 把排序问题变成子集构造问题
5. 在两阶段 FastV 框架里完成高压缩率下的稳定剪枝

所以你方法的真正对象不是“token ranking”，而是：

> necessity-aware and redundancy-aware evidence subset selection

## 5. 关于“因果”这个词，我建议怎么讲

你这里的 `causal` 是有来源的，确实借鉴了 [SGG_ICML.pdf](/Users/lhx/Documents/file/project/token压缩/LLaVA-PruMerge/笔记/paper/ref/SGG_ICML.pdf) 里的 dual differential causal attention 叙事。那篇文章的核心套路很清楚：

- node-node differential：扣除结构背景
- query-node differential：扣除语言背景
- 用 baseline subtraction 近似 backdoor adjustment

这个迁移到 token 空间是合理的。

但我建议你在论文里保持一个边界感：

- 可以说 `causality-inspired`
- 可以说 `causal contribution perspective`
- 可以说 `interventional baseline subtraction`
- 也可以说 `causal debiasing view of token importance`

但最好不要轻易把它写成“严格估计 token 对最终答案的真实因果效应”。

更稳的表述是：

> We do not claim to identify exact causal effects on the final answer. Instead, we approximate token necessity through interventional baseline subtraction under a causal contribution perspective.

这样更抗质疑。

## 6. 关于去重，最好别写成“这不是显然的吗”

你直觉上说“token 压缩本来就是要去冗余，所以保留不相似的很显然”，这个方向没错，但在论文里最好换一种说法。

更强的写法是：

> Ranking and subset selection are fundamentally different objectives. Even with a better importance score, naive top-k still tends to allocate budget to mutually redundant tokens. Therefore, redundancy suppression is not an optional heuristic, but the operational step that converts token ranking into compact evidence set construction.

这会显得更完整：

- 双差分解决“谁重要”
- 去重解决“哪些重要 token 值得同时留下”

## 7. 关于两阶段剪枝和为什么隔两层

你说得对，两阶段更像一个 trick，但可以讲出方法上的合理性。

我建议用下面这套理由：

### 7.1 为什么两阶段

第一阶段的目标不是“一步选准”，而是：

- 尽早去掉明显无关 token，先回收一部分计算预算
- 但不在浅层就过度承诺最终证据集合

第二阶段的目标是：

- 在经过若干层上下文交互后
- 再对剩余 token 做一次更可靠的精筛

所以可以写成：

> The first pruning stage is recall-oriented and removes obvious noise early, while the second stage is precision-oriented and refines the evidence subset using more contextualized representations.

### 7.2 为什么不是紧挨着，而是隔两层

这是一个很值得写清楚的点。

我建议你的理由是：

- 第一次剪枝后，剩余 token 的表示和注意力分布会发生重组
- 如果立刻在下一层再次剪枝，第二次评分看到的还是“刚被截断后的瞬时扰动”
- 适当间隔几层，可以让模型在较小 token 集上重新分配上下文依赖，第二次评分更稳定

一句话版：

> The layer gap allows the model to re-contextualize the retained tokens after coarse pruning before a second, more decisive selection is applied.

为什么是两层而不是一层或三层，现在可以先作为经验设计讲，后面最好补一个 ablation。

最稳的态度是：

> We choose a small layer offset as a practical trade-off between representation stabilization and early computational saving.

## 8. 你现在已有的实验现象，怎么讲更有力

你说有些地方超过了不压缩，这个观察非常重要。

这个现象不要只讲成“运气好”，而应该上升为：

> Removing redundant or misleading visual tokens can improve not only efficiency but also reasoning fidelity by reducing interference from superfluous context.

这能把你的工作从“压缩不怎么掉点”提升到：

> compression can act as denoising

如果数据支持，这会是文章里很强的一点：

- 不是被动少算一点
- 而是主动去掉会干扰推理的伪证据

## 9. 我建议你在论文里优先坚持的几句话

下面这些句子我觉得已经比较接近你这篇文章的“骨架”。

### 9.1 最核心的一句话

> We argue that visual token pruning should preserve necessary evidence rather than merely salient tokens.

### 9.2 方法概括

> Our method estimates token necessity from two complementary perspectives: task-conditioned relevance and context-conditioned structural support.

### 9.3 `diff` 的作用

> The differential operation removes background expectation, allowing the model to highlight tokens whose importance exceeds structural and linguistic priors.

### 9.4 token-token 的意义

> Query-token interaction tells the model where to look, while token-token interaction prevents it from looking too narrowly or too superficially.

### 9.5 去重的意义

> Redundancy suppression turns importance ranking into compact evidence subset selection.

## 10. 我认为还需要谨慎的两个点

### 10.1 “单一视觉模态”这句话

建议改掉，改成：

- single-view scoring criterion
- single-source proxy score
- heuristic importance proxy

### 10.2 “因果贡献”这句话

如果没有额外的 intervention-to-output 论证，不建议直接写成：

> token 对最终答案的真实因果贡献

建议写成：

- causal contribution perspective
- causally motivated necessity estimation
- interventional debiasing for token importance

## 11. 一句更高级的故事版本

如果你想把第 8 点再拔高一点，我现在最推荐这一版：

> We recast visual token pruning as minimal evidence construction: a token should be preserved not because it is merely salient, but because it is necessary for forming a faithful, non-redundant evidence chain for answering the question.

中文可以对应成：

> 我们不是把视觉 token 压缩当作显著性筛选问题，而是把它重写为最小证据构造问题：一个 token 应被保留，不是因为它显眼，而是因为它对形成一条忠实、非冗余、可回答当前问题的证据链是必要的。

这句话我认为已经足够“高级”，而且和你当前方法是对得上的。

## 12. 两阶段剪枝的推荐讲法

当前最稳的讲法不是“这是个 trick”，而是把它解释成：

- 第一阶段是 recall-oriented coarse filtering
- 第二阶段是 precision-oriented evidence refinement

也就是：

1. 第一阶段尽早删除明显无关 token，先释放一部分计算预算
2. 但浅层表示还不够稳定，所以不在第一阶段就直接做最终决策
3. 在粗筛之后，剩余 token 会在后续几层里重新分配注意力和上下文依赖
4. 第二阶段再基于更稳定、更上下文化的表示做最终证据子集选择

可以直接写成：

> The first pruning stage is recall-oriented: it removes evidently irrelevant tokens early to reduce computation while preserving a relatively broad candidate evidence set. The second pruning stage is precision-oriented: after several layers of re-contextualization over the reduced token set, the model performs a more reliable final evidence selection.

### 12.1 为什么要“隔两层”

推荐理由如下：

- 如果第一次剪枝之后立刻在下一层再次剪枝，第二次评分很可能仍然受第一次 token 截断带来的瞬时扰动影响
- 适当间隔几层，可以让保留下来的 token 在更小的集合上重新建立上下文关系
- 这样第二阶段看到的 attention / hidden state 更接近“稳定重组后”的证据结构，而不是“刚被裁剪后的过渡态”

一句话版：

> A small layer gap allows the retained tokens to re-contextualize after coarse pruning, so that the second-stage scores reflect a stabilized evidence structure rather than an immediate post-pruning perturbation.

### 12.2 为什么是两层，不是一层或更多层

目前最稳的表述是经验性 trade-off：

- 一层通常太近，稳定化不够
- 更大的间隔会推迟最终压缩时机，削弱早期节省计算的收益
- 因此选一个小的固定 offset 作为表示稳定性与效率之间的折中

可写成：

> We use a small fixed stage gap as a practical trade-off between representation stabilization and early computational saving.

## 13. `causal` 建议用多重

我的建议是：

- 方法部分可以保留 `causal` 叙事
- 标题和摘要里不要把 `causal` 压得过重
- 最稳的组合是：标题偏 `question-responsive / dual-differential / evidence-aware`，方法内部再解释这是一个 `causal contribution perspective` 或 `interventional debiasing view`

原因是：

- 你的方法确实借鉴了 causal differential / baseline subtraction 的思想
- 但如果标题直接把 `causal` 作为最强主卖点，审稿人容易追问“你是否真正识别了对最终答案的因果效应”
- 而你当前方法更准确的定位是：用 interventional-style background subtraction 来逼近 token necessity，而不是做严格的 output-level causal identification

### 13.1 当前最推荐的落点

如果要稳，我建议：

- 标题少强调 `causal`
- 摘要里可以写 `causality-inspired` 或 `interventional debiasing`
- 方法章节里再明确写 dual differential 的 causal motivation

### 13.2 一个比较稳的表述模板

> We adopt a causal contribution perspective to estimate token necessity. Concretely, we use differential subtraction against interventional background expectations to suppress spurious importance induced by structural and linguistic priors.

### 13.3 如果你仍想在标题里保留 `causal`

也不是不能用，但建议它不要成为唯一支柱。更好的方式是：

- `Question-Responsive Dual-Differential Visual Token Pruning for Efficient Vision-Language Models`
- 然后在摘要或方法第一段里补一句：
  `Our method is motivated by a causal contribution perspective and implemented through interventional debiasing.`

这样既保留了你最初的思想来源，也降低了被“强因果”表述攻击的风险。
