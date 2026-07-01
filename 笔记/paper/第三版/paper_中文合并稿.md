# 面向高效视觉语言模型的证据覆盖式 Token 剪枝

## 摘要

大型视觉语言模型会把视觉输入处理成稠密的 token 序列，这会在高分辨率图像或多图输入时显著增加推理开销。
近期的视觉 token 剪枝方法通常通过启发式重要性分数来降低这类开销，例如注意力强度、文本-视觉相关性、特征相似度或冗余度量。
然而，把 token 独立排序，容易把“视觉上显著但任务无关”的区域误当成当前问题真正需要的紧凑证据集合。
我们认为，视觉 token 剪枝更适合被看作“条件化于问题的证据子集构造”，而不是单纯的显著性排序。
基于这一视角，我们提出一个证据覆盖式 token 剪枝框架，它把直接的 query-token 相关性与 query 引导的 token-token 结构支持结合起来。
由此得到的精确覆盖目标，会奖励那些要么直接对齐问题、要么为问题相关证据提供互补视觉上下文的 token，同时对冗余选择赋予递减收益。
我们进一步使用背景归一化响应来校准 query 导出的相关性和 query 引导的覆盖权重，并通过一种粗到细的高效剪枝策略近似该覆盖目标。
理论上，我们证明了精确证据覆盖目标是单调次模的，因此精确贪心选择在固定 token 预算下具有标准近似保证；同时我们明确区分了这一局部覆盖保证、MMR 风格的高效 surrogate，以及任何端到端 hard-pruning 损失保证。
实验设计将用于检验准确率-效率折中、模块消融以及证据保留行为，并评估证据覆盖是否比基于显著性的 token 排序更适合作为剪枝准则。

## 引言

大型视觉语言模型（VLM）通过把视觉输入转换成 token 序列，使得多模态任务能够被大型语言模型处理。
这种“visual-token-as-prefix”的范式简单而有效，但也使推理成本对视觉 token 数量极其敏感。
对于高分辨率图像、多图输入和类视频设置，视觉前缀可能主导 prefill 计算、注意力开销和显存占用。
与此同时，近期研究表明，对于一个具体的多模态查询，长视觉 token 序列并不总是均匀有用：许多 token 具有重叠视觉内容，或者可以在几乎不损失性能的情况下被移除~\cite{chen2024fastv,shang2024llavaprumerge,zhang2025sparsevlm,kim2025dart}。
这为效率优化提供了清晰机会：VLM 不应该总是对所有视觉 token 进行推理，尤其当当前问题只需要一个紧凑子集时。

现有视觉 token 剪枝方法通常采用基于分数的排序来压缩视觉前缀。
FastV~\cite{chen2024fastv} 根据早期语言模型层中的注意力强度来剪枝图像 token。
LLaVA-PruMerge~\cite{shang2024llavaprumerge} 结合稀疏 CLS-to-patch 注意力与 token merging，SparseVLM~\cite{zhang2025sparsevlm} 则引入文本引导的渐进式稀疏化。
其他方法进一步通过注意力分布拟合、视觉感知代价、位置偏置分析或去重式选择来改进分数~\cite{li2025fitprune,zhang2025topv,chen2025vispruner,kim2025dart}。
这些方法都说明视觉 token 冗余确实很大，但它们大多仍然在回答一个独立排序问题：哪些 token 拿到更高的重要性分数？
问题在于，高分并不必然意味着“能支持当前答案的证据”。
一个 token 可能因为视觉上很显著、结构上居中，或者与常见语言先验有关而分数很高，但它对当前问题却可能并不真正相关。
相反，一个局部上很细微的 token，例如小物体、OCR 区域、属性线索、计数线索或空间上下文 patch，可能只有与其他视觉证据结合时才重要。

本文从证据子集的角度重新审视视觉 token 剪枝。
我们不再仅凭独立显著性分数来选 token，而是把剪枝表述为“问题条件化的证据覆盖”：在剪枝层，保留集合应该最大化一个代理覆盖目标，该目标同时结合问题对齐的证据和互补视觉支持，并避免对同一区域或同一结构的重复覆盖。
这一视角改变了设计目标。
模型不仅要保留直接对齐问题的 token，还要保留那些为这些证据提供局部上下文、关系支持或互补视觉结构的 token。
因此，核心问题不再只是估计一个更好的 token 分数，而是在固定预算下构造一个紧凑的视觉证据子集。

基于这一视角，我们提出一个证据覆盖式 token 剪枝框架。
在某个剪枝层上，我们先估计 query-token 相关性，找出与当前问题直接对齐的视觉 token。
然后我们利用这些相关性来引导 token-token 结构支持，使得围绕问题相关证据的 token 即便直接 query 响应一般，也仍然能够贡献到保留集合中。
这会导出一个层级化的证据覆盖目标，它把直接相关性与 query 引导的结构覆盖结合起来。
覆盖项对保留集合使用最大值操作，因此重复选择相似 token 的收益会递减；结果是，该目标更偏好互补证据，而不是冗余的高响应 patch。

这一形式化也澄清了本文理论到底说明了什么、没有说明什么。
我们不试图证明 hard visual token deletion 的平滑端到端损失界，因为物理剪枝会改变序列长度、位置行为、注意力归一化以及后续隐藏状态。
相反，我们在剪枝层定义一个离散代理目标，并分析其优化性质。
精确证据覆盖目标是单调次模的，而精确贪心选择在 token 预算约束下具有标准近似保证。
为了高效推理，我们实现了一个轻量近似，它使用初始 evidence score 和 MMR 风格的冗余惩罚；这个高效规则被视为经验 surrogate，它的价值需要通过消融验证，而不能被说成天然继承了精确贪心的保证。

本文贡献总结如下：
\begin{enumerate}
    \item 我们把视觉 token 剪枝形式化为“问题条件化的证据子集构造”，把目标从独立显著性排序转向低冗余的证据覆盖。
    \item 我们提出一个证据覆盖式剪枝框架，把 query-token 相关性、query 引导的 token-token 结构支持、背景归一化打分与粗到细选择结合起来。
    \item 我们给出离散优化分析，证明精确证据覆盖目标是单调次模的，并且精确贪心选择具有标准近似保证，同时明确指出这一局部保证的适用范围。
    \item 我们定义了一个评估协议，用于考察准确率-效率折中、模块消融以及跨标准视觉语言基准的证据保留行为。
\end{enumerate}

## 相关工作

### 高效视觉语言模型

LVLM 推理的计算开销促使了大量效率优化研究。
现有方法通常从模型侧或视觉输入侧降低推理成本。
在模型侧，MobileVLM~\cite{chu2023mobilevlm} 和 MobileVLM V2~\cite{chu2024mobilevlmv2} 通过紧凑语言骨干、轻量多模态投影器和更优训练配方来开发移动端友好的 LVLM。
TinyGPT-V~\cite{yuan2023tinygptv} 采用类似的紧凑模型路线，结合小型语言骨干和预训练视觉模块。
低比特计算与推理分析，例如 GPT3.int8()~\cite{dettmers2022gpt3int8} 和 LLM-Viewer~\cite{yuan2024llmviewer}，进一步改进或刻画了大型语言骨干的部署效率。

在视觉输入侧，另一类工作会在语言模型推理前或推理过程中构造更紧凑的视觉表示。
BLIP-2 使用带可学习 query 的 Q-Former，把冻结的视觉特征压缩成紧凑的视觉语言嵌入。
LLaVA-UHD 通过可学习 query 压缩高分辨率图像切片，减少稠密切片 token，再按空间结构组织起来。
LLaMA-VID 用少量紧凑 token 表示每一帧，编码全局上下文和帧级视觉信息。
与这些基于重采样的设计不同，FastVLM~\cite{vasu2025fastvlm} 直接改进视觉编码器本身，使其输出更少但更有信息量的视觉 token，以便高效 LVLM 推理。
这些方法通过架构、表示或部署方式提升效率。
视觉 token 剪枝则是互补的：它在推理时从已有视觉前缀中移除冗余图像 token，同时尽量保留多模态理解能力。

### 视觉 Token 剪枝

视觉 token 剪枝旨在通过在语言模型推理前或推理中移除冗余图像 token 来缩短视觉前缀。
一种常见范式是给每个视觉 token 分配重要性分数，并保留排名靠前的 token。
FastV~\cite{chen2024fastv} 根据早期层得到的 attention 来剪枝图像 token。
LLaVA-PruMerge~\cite{shang2024llavaprumerge} 使用稀疏 CLS-to-patch attention 找出重要 token，然后按 key 相似度合并剩余 token。
SparseVLM~\cite{zhang2025sparsevlm} 将这一方向扩展为文本引导的渐进式稀疏化，通过选择与视觉相关的文本 token，并在多层中利用 self-attention 给视觉 token 打分。
这些方法高效，而且常常是训练自由或轻量级的，但它们仍主要把剪枝看作一种基于分数的排序问题。

近期工作进一步改进了打分准则，不再只依赖单一 attention 值。
FitPrune~\cite{li2025fitprune} 把剪枝形式化为注意力分布拟合问题，TopV~\cite{zhang2025topv} 把特征相似度和空间先验组合成视觉感知代价，VisPruner~\cite{chen2025vispruner} 则分析了位置偏置和分散的 text-visual attention。
DART~\cite{kim2025dart} 进一步质疑“高重要性”是否真是最好的剪枝信号，并指出 token 之间的重复性同样重要。
这些努力都说明剪枝应该考虑比原始 attention magnitude 更多的信息。
不过，很多方法仍然把“打分”和“子集构造”分离开：它们先估计 token 重要性，再选 top-ranked token，或者再加一个启发式去重步骤。
我们的工作则定义了一个问题条件化的证据覆盖目标，其中直接相关性和结构覆盖共同决定保留子集，冗余则通过覆盖收益递减来处理。

### 证据选择与 grounded 多模态推理

“模型应依赖任务相关视觉证据”这一思想在视觉问答和多模态推理中由来已久。
问题引导的 attention 机制会定位与问题相关的图像区域，而 grounding 和解释导向方法则用人工注意力、目标区域或对比视觉线索来提升模型推理与视觉证据之间的一致性。
在 LVLM 中，幻觉研究进一步表明，生成可靠性取决于语言模型是否获得了有效的视觉上下文，而不仅仅是大量视觉 token。
视觉对比解码和指令对比解码等方法则通过替代视觉或文本条件来降低先验驱动的幻觉。

我们的工作与这种 evidence-centered 视角有关，但解决的是不同问题。
我们不是去改 decoding 或训练目标，而是问：在后续语言模型推理之前，应该保留哪些视觉 token？
这需要平衡两个需求：既要保留与当前问题直接对齐的 token，也要保留支撑这些 token 的局部视觉上下文。
我们提出的证据覆盖形式化把这种 evidence-selection 视角带入视觉 token 剪枝中，为构造紧凑且低冗余的视觉证据子集提供一个离散目标。
与 counterfactual decoding 或因果归因方法不同，我们的方法不做反事实干预，也不声称 token 对最终答案具有 token-level 因果效应；它只是借助 evidence-centered 的动机来定义一个层级化覆盖目标，用于 token 选择。

## 方法

### 总览

我们提出一个用于高效视觉语言推理的证据覆盖式剪枝框架。
这个方法围绕一个原则展开：在固定 token 预算下，保留下来的视觉 token 应该构成一个紧凑的、面向当前问题的证据子集，而不是一组彼此独立的显著 patch。
给定某个剪枝层上的隐藏视觉 token，框架先估计 query-token 的直接相关性，再利用这些相关性引导 token-token 的结构覆盖，最后通过粗到细的剪枝过程选出低冗余子集。

本节结构如下。
第 \ref{sec:evidence-objective} 节把视觉 token 剪枝形式化为问题条件化的证据覆盖。
第 \ref{sec:coverage-greedy} 节给出精确贪心优化器及其离散优化性质。
第 \ref{sec:efficient-implementation} 节描述实践中的高效打分与冗余感知选择。
第 \ref{sec:background-normalization} 节介绍背景归一化证据分数。
第 \ref{sec:coarse-to-fine} 节描述粗到细的层级剪枝策略。
第 \ref{sec:complexity} 节总结复杂度、实现变体与理论适用范围。

### 视觉 Token 剪枝作为证据覆盖

考虑一个在层 $\ell$ 进行视觉 token 剪枝的 VLM。
设剪枝前的视觉 token 表示为

$$
H_\ell=\{h_i\}_{i=1}^{n},\qquad h_i\in\mathbb{R}^d,
$$

其中 $n$ 是视觉 token 的数量。
给定预算 $K\ll n$，剪枝需要选择一个子集

$$
S\subseteq \{1,\ldots,n\},\qquad |S|\le K.
$$

大多数现有剪枝方法都会把这个问题简化为独立 token 排序：

$$
S=\operatorname{TopK}_{i}(s_i),
$$

其中 $s_i$ 是由 attention、特征范数、相似度或其他 proxy 得到的重要性分数。
这种排序视角高效，但没有显式回答“所选集合是否覆盖了当前问题所需的证据”。
它可能把预算花在多个相似的高响应 patch 上，却漏掉那些支持 OCR、关系、计数或局部属性的低响应上下文 token。

我们改为定义一个问题条件化的证据覆盖目标，并显式要求这些 utility 是非负的。
设 $A_\ell$ 表示剪枝层上的 head-averaged attention matrix，$\mathcal{I}$ 表示视觉 token 位置，$\mathcal{T}_Q$ 表示剪枝前可用的问题/文本位置。
对于第 $i$ 个视觉 token，默认的 query-conditioned 原始响应为

$$
a_i=\frac{1}{|\mathcal{T}_Q|}
\sum_{q\in\mathcal{T}_Q} A_\ell(q,i).
$$

如果某个实现只暴露一条 query row，那么 $\mathcal{T}_Q$ 就是那一行。
为了减少共享的图像级显著性和尺度效应，我们计算 leave-one 背景归一化响应

$$
r_i
=
a_i-\frac{1}{n-1}\sum_{u\ne i}a_u.
$$

有符号量 $r_i$ 表示 token $i$ 相对于同一图像中其他视觉 token 的突出程度。
由于单调覆盖目标要求直接相关性是非负的，默认实现会把这个有符号响应映射为一个单调且非负的校准值：

$$
\rho_i=\phi(r_i),
\qquad
\phi(r)=\operatorname{softplus}(r/\eta),
$$

其中 $\eta$ 是 $\{r_i\}_{i=1}^{n}$ 的平均绝对值再加一个很小的数值稳定项。
这个选择既保留了 $r_i$ 的排序，又避免把低于平均水平的 token 直接硬截断为零。

设

$$
M_{ji}\ge 0
$$

表示 token $h_i$ 对 token $h_j$ 提供的结构支持。
默认情况下，$M$ 是 $A_\ell$ 的视觉-视觉块：

$$
M_{ji}=A_\ell(j,i),\qquad j,i\in\mathcal{I},
$$

它天然非负。
我们把这个 attention 块当作一个非负结构代理，而不是因果的、对称的或真实的空间关系；在实现里，自身对角线会从去冗余计算中排除，而 causal mask 的影响则通过 pruning layer 上实际可用的 attention 项来处理。
如果某个变体使用 cosine similarity，它必须先做非负化，例如 $\max(\operatorname{cos}(h_j,h_i),0)$ 或 $(\operatorname{cos}(h_j,h_i)+1)/2$；否则单调次模分析不成立。

为了让结构支持也与当前问题相关，我们依据背景归一化响应给每个视觉 token 加权：

$$
w_j=\frac{\exp(r_j/\tau)}
{\sum_{u=1}^{n}\exp(r_u/\tau)},
$$

其中 $\tau>0$ 是温度，若没有特别说明默认取 $\tau=1$。
$w_j$ 越大，表示 token $h_j$ 越可能是当前问题的候选证据，因此它周围的视觉支持在子集构造中应获得更高权重。

在此基础上，我们定义层级化证据覆盖目标：

$$
F_\ell(S)
=
\sum_{i\in S}\rho_i
+
\lambda
\sum_{j=1}^{n} w_j \max_{i\in S} M_{ji},
$$

其中 $\lambda\ge 0$ 控制直接相关性和结构覆盖之间的权重，且当 $S=\varnothing$ 时约定 $\max_{i\in S}M_{ji}=0$。
第一项保留与问题直接对齐的 token。
第二项鼓励保留集合覆盖问题相关 token 的注意力导向支持。
最大值操作很关键：一旦某个 support pattern 已经被保留集合中的一个 token 覆盖，再选另一个相似 token 对精确目标的额外贡献就很小。
因此，精确目标被设计成抑制冗余选择，并偏向互补的视觉证据。

理想的证据感知选择问题是

$$
S^\star
=
\operatorname*{arg\,max}_{S\subseteq\{1,\ldots,n\},\, |S|\le K}
F_\ell(S).
$$

这个目标是一个定义在剪枝层上的局部 proxy。
它并不声称与完整 VLM 的最终 hard-pruning 损失完全等价。
它的作用是提供一个原则性强且可计算的选择准则，用来刻画本文的核心设计目标：在 token 预算下保留问题条件化的证据覆盖。

### 精确贪心证据覆盖

证据覆盖目标具有很好的离散优化结构。
在 $\rho_i\ge0$、$M_{ji}\ge0$、$w_j\ge0$ 和 $\lambda\ge0$ 的非负条件下，$F_\ell(S)$ 是单调且次模的。
单调性来自于：添加 token 不会降低直接相关性，也不会降低非负覆盖。
次模性来自于收益递减：当前集合已经覆盖的视觉结构越多，新 token 能贡献的额外覆盖就越少。

精确贪心优化器会选择边际收益最大的 token：

$$
i_t
=
\operatorname*{arg\,max}_{i\notin S_{t-1}}
\Delta(i\mid S_{t-1}),
$$

其中

$$
\Delta(i\mid S)
=
F_\ell(S\cup\{i\})-F_\ell(S).
$$

展开 $F_\ell$ 后，边际收益可以写成闭式形式：

$$
\Delta(i\mid S)
=
\rho_i
+
\lambda
\sum_{j=1}^{n}w_j
\left[
M_{ji}-\max_{u\in S}M_{ju}
\right]_+,
$$

其中 $[x]_+=\max(x,0)$。
这个公式把证据覆盖行为显式化了。
一个新 token 会通过 $\rho_i$ 获得直接相关性的奖励，但它的结构收益只来自那些当前集合尚未覆盖的支持。
如果某个 token 与已选证据相似，那么它的结构边际收益会下降。
如果某个 token 直接相关性一般，但能覆盖问题相关 token 周围尚未覆盖的视觉上下文，它仍然可以获得正的边际收益。

**算法 1：精确证据贪心。**
精确优化器先初始化 $S_0=\varnothing$，并令所有视觉 token 的 $m_j(S_0)=0$。
在第 $t$ 步，它对每个未选 token 计算 $\Delta(i\mid S_{t-1})$，选择边际收益最大的 token $i_t$，然后更新 $S_t=S_{t-1}\cup\{i_t\}$，并通过 $m_j(S_t)=\max\{m_j(S_{t-1}),M_{ji_t}\}$ 刷新每个覆盖状态。
经过 $K$ 步后，返回 $S_g=S_K$。
这正是下方次模保证所分析的算法。

令 $S_g$ 为上述精确贪心得到的集合。
由单调次模最大化在基数约束下的标准结果可得

$$
F_\ell(S_g)\ge (1-1/e)F_\ell(S^\star).
$$

这个保证是刻意局部化的：它只适用于剪枝层上的证据覆盖目标和精确贪心边际选择。
它不应被理解为最终 VQA 准确率或 hard-pruning 损失的端到端保证。
这些量需要通过实验来评估。

### 高效打分与冗余感知选择

每一步都计算精确贪心边际收益，需要维护所有视觉 token 的覆盖状态。
为了高效推理，我们使用一个轻量近似，把初始证据打分和冗余感知选择分离开。
当 $S=\varnothing$ 时，精确边际收益退化为

$$
\Delta(i\mid \varnothing)
=
\rho_i
+
\lambda
\sum_{j=1}^{n}w_jM_{ji}.
$$

因此我们定义单 token 的证据分数

$$
s_i=\rho_i+\lambda c_i,
\qquad
c_i=\sum_{j=1}^{n}w_jM_{ji}.
$$

这个分数近似了 token $i$ 的初始边际价值。
$\rho_i$ 表示直接 query-token 相关性，$c_i$ 表示 query 引导的 token-token 结构支持。
这个分解也解释了为什么该方法能够保留那些直接高响应并不强的 token：如果某个 token 能通过 $M_{ji}$ 强力支持高权重的问题相关 token，那么即使它的 $\rho_i$ 较小，它仍然可能很有价值。

为了在不显式更新所有覆盖状态的情况下近似覆盖目标的收益递减效应，我们在选择时加入 MMR 风格的冗余惩罚：

$$
i_t
=
\operatorname*{arg\,max}_{i\notin S_{t-1}}
\left[
s_i
-
\gamma
\max_{u\in S_{t-1}}\operatorname{sim}(h_i,h_u)
\right],
$$

其中 $\gamma\ge0$ 控制冗余抑制。
这个相似度惩罚是覆盖项的经验 surrogate：

$$
\sum_{j=1}^{n}w_j
\left[
M_{ji}-\max_{u\in S_{t-1}}M_{ju}
\right]_+.
$$

它可以降低重复选择视觉上相似 token 的概率，但这个 surrogate 规则不在精确贪心近似定理的覆盖范围内。
在默认实现中，$\operatorname{sim}(h_i,h_u)$ 取截断 cosine similarity，即 $\max(\operatorname{cos}(h_i,h_u),0)$。
如果实现使用精确边际收益，它就直接享有上面的次模贪心保证。
如果使用高效 MMR 风格规则，那么理论保证就变成依赖 surrogate 近似误差的条件性结论；本文并没有证明这个误差一定很小。
因此，评估协议会比较精确贪心、MMR 风格选择和普通 top-$K$ 选择，以检验这个高效规则的实际价值。

**算法 2：高效证据 surrogate。**
高效规则先为所有视觉 token 计算 $r_i$、$\rho_i$、$w_i$ 和 $c_i$，再形成 $s_i=\rho_i+\lambda c_i$。
它从 $S_0=\varnothing$ 开始。
在第 $t$ 步，它选择使 $s_i-\gamma\max_{u\in S_{t-1}}\operatorname{sim}(h_i,h_u)$ 最大的未选 token；若 $S_{t-1}$ 为空，则冗余项记为 0。
经过 $K$ 步后返回所选集合。
这个规则是实际部署中的低成本 surrogate；它的作用是在推理约束下近似证据覆盖原则，而不是替代精确贪心定理。

### 背景归一化证据响应

原始的 query-derived 响应可能含有来自视觉显著性、结构聚合或层间尺度变化的共享背景效应。
我们在构造 $\rho_i$ 和 query-guided 权重 $w_j$ 之前使用背景归一化来校准分数。
对于原始 query 响应 $a_i$，定义图像内均值

$$
\bar a=\frac{1}{n}\sum_{j=1}^{n}a_j.
$$

中心化响应为

$$
r_i=a_i-\bar a.
$$

leave-one 版本为

$$
r_i^{\mathrm{loo}}
=
a_i-\frac{1}{n-1}\sum_{j\ne i}a_j
=
\frac{n}{n-1}(a_i-\bar a).
$$

因此，leave-one 背景扣除只是均值中心化的正比例缩放，不会改变单个分支内的排序。
它的作用不是证明 token 对最终答案有因果效应。
它只是移除共享的加性偏移，并在结合 query 相关性与结构支持之前稳定响应尺度。

为了满足覆盖目标所需的非负性，我们把归一化响应映射为非负 relevance score：

$$
\rho_i=\phi(r_i),
$$

其中默认校准函数是 $\phi(r)=\operatorname{softplus}(r/\eta)$。
这个默认选择会让低于背景的 token 保持小但非零的直接相关性，而不是把它们破坏性地截断掉。
ReLU、min-shift normalization 或天然非负 attention 响应都可以作为实现变体。
如果某个变体得到 $\rho_i=0$，它也不会被永久排除：只要它能为高权重的问题相关 token 提供足够强的支持，它仍然可以通过结构覆盖项被选中。
同样，结构矩阵 $M$ 被构造成非负支持矩阵，可以使用 attention 权重或非负化的相似度变换。
这使得次模分析所用的假设与实现保持一致。

### 粗到细的层级剪枝

覆盖形式化是局部于某个剪枝层的，但视觉 token 的重要性可能会跨层演化。
为了减少过早做出硬决策，我们采用粗到细的剪枝方式。
在较早的剪枝层 $\ell_1$，方法会保留一个相对较大的候选集合，以移除显然无关的视觉 token，同时尽量维持对潜在证据的高召回。
这些保留下来的 token 会继续流经后续 transformer 层，并在更干净的视觉上下文中重新被上下文化。
在更晚的层 $\ell_2>\ell_1$，方法重新估计证据分数，并在最终 token 预算下进行更细粒度的选择。
除非另有说明，第二阶段会放在第一阶段之后两层。
对于原始视觉 token 长度 $n$ 和最终预算 $K$，第一阶段候选预算为

$$
K_1=\left\lceil \sqrt{nK}\right\rceil,
$$

第二阶段预算为 $K_2=K$。
这个两阶段设计并不是跨层最优性的理论证明。
它只是一个工程机制，用来缓解层级选择的短视性。
第一阶段在不急于把集合压得过小的前提下降低计算量，第二阶段则允许在最终剪枝之前更新 token-token 关系。
评估协议会比较单阶段剪枝、两阶段剪枝、不同剪枝层以及不同 stage gap。

总体上，本文的方法可以看作证据覆盖原则的一种实用实现。
理论部分证明了局部离散目标和精确贪心优化器；而高效打分、MMR 风格去冗余、背景归一化和粗到细调度则是为了在真实推理约束下近似这一目标的实现选择。

### 复杂度、变体与适用范围

精确贪心优化器与证据覆盖目标的对应最干净，但它要求在每次选择时都更新所有候选 token 的覆盖状态。
对于一个含有 $n$ 个视觉 token、预算为 $K$ 的图像，精确边际选择需要维护

$$
\max_{u\in S}M_{ju},\qquad j=1,\ldots,n,
$$

并对剩余 token 逐个计算候选增益。
如果预先计算好了支持矩阵 $M$，一个直接实现的复杂度大约是 $O(Kn^2)$，因为 $K$ 个步骤中每一步都要对最多 $n$ 个候选和 $n$ 个被覆盖对象进行计算。
显式维护当前覆盖向量 $m_j(S)=\max_{u\in S}M_{ju}$ 可以减少重复构造状态的开销，但精确贪心仍然比一次普通排序更重。
这对分析和消融是可行的，但在部署时会增加开销。
因此，高效实现采用初始证据分数 $s_i=\rho_i+\lambda c_i$ 和 MMR 风格的冗余惩罚，从而避免每一步显式更新所有覆盖值。
这样做可以保持方法训练自由，并兼容现有 LVLM 推理代码。

评估会区分三种变体。
精确贪心版本用于检验所提出的证据覆盖目标本身是否有效。
高效 MMR 风格版本用于检验该目标是否能在可接受的运行开销下被近似。
普通 top-$K$ 版本用于检验收益究竟来自证据打分本身，还是来自冗余感知的子集构造。
这些变体很重要，因为理论近似保证只适用于在 $F_\ell(S)$ 上运行的精确贪心，而部署中的 MMR 风格规则只是经验 surrogate。

本节理论有意限定了适用范围。
它不假设 hard pruning 对连续 mask 可微，也不给出最终交叉熵损失、答案 logit margin 或 VQA 准确率的界。
它也不建模剪枝后 token 表示在后续层中的完整跨层演化。
相反，它在剪枝层上形式化一个局部决策原则：保留一个紧凑、问题条件化、低冗余的证据子集。
这个局部原则与端到端性能之间的联系，需要通过准确率-效率曲线、模块消融、保留 token 可视化以及证据对齐分析来检验。

### 附录路线图

附录给出了单调性、次模性、精确贪心近似保证以及条件性近似贪心保证的完整证明。
附录还陈述了理论边界：它不假设 hard pruning 可微，不要求视觉 token 独立，不声称对最终 logits 存在真实因果效应，也不直接保证最终准确率。
这些边界是有意为之，因为本文用理论来定义和分析一个局部证据选择原则，再用实验协议来测试它的端到端效果。

## 附录：证据覆盖证明

本附录给出方法部分所用层级化证据覆盖目标的证明细节。
这里的目标是分析剪枝层上的局部子集选择问题，而不是证明全 VLM 的端到端 hard-pruning 损失界。

### 假设与定义

在剪枝层 $\ell$，令视觉 token 索引集合为

$$
\mathcal{N}=\{1,\ldots,n\}.
$$

证据覆盖目标为

$$
F_\ell(S)
=
\sum_{i\in S}\rho_i
+
\lambda
\sum_{j=1}^{n}w_j\max_{i\in S}M_{ji},
\qquad
S\subseteq\mathcal{N}.
$$

我们假设：

1. 对所有 $i\in\mathcal{N}$，$\rho_i\ge 0$；
2. 对所有 $j,i\in\mathcal{N}$，$M_{ji}\ge 0$；
3. $w_j\ge 0$ 且 $\sum_{j=1}^{n}w_j=1$；
4. $\lambda\ge 0$；
5. $\max_{i\in\varnothing}M_{ji}=0$。

这些假设只关心局部选择效用。
它们不要求 hard pruning 可微，不假设视觉 token 独立，也不对后续 transformer 层施加概率模型。
方法中的默认构造满足这些假设：$a_i$ 是从问题/文本位置到视觉 token $i$ 的 head-averaged attention，$r_i$ 是 leave-one 背景归一化的 query response，$\rho_i=\operatorname{softplus}(r_i/\eta)$，$w_j=\exp(r_j/\tau)/\sum_u\exp(r_u/\tau)$，而 $M_{ji}$ 是 token $j$ 到 token $i$ 的视觉-视觉 attention。
因此 $\rho_i\ge0$、$w_j\ge0$、$\sum_jw_j=1$ 和 $M_{ji}\ge0$ 都是由构造直接保证的。
如果某个变体从 signed similarity 构造 $M$，那么在单调性和次模性结果适用前必须先做非负化。

### 单调性

**命题 1.**
在上面的假设下，$F_\ell(S)$ 是单调的：对任意

$$
A\subseteq B\subseteq\mathcal{N},
$$

都有

$$
F_\ell(A)\le F_\ell(B).
$$

**证明。**
因为 $A\subseteq B$ 且 $\rho_i\ge0$，

$$
\sum_{i\in A}\rho_i\le \sum_{i\in B}\rho_i.
$$

对任意固定的 $j$，把最大化集合从 $A$ 扩大到 $B$ 不会减小最大值：

$$
\max_{i\in A}M_{ji}\le \max_{i\in B}M_{ji}.
$$

再乘上 $w_j\ge0$ 和 $\lambda\ge0$，对 $j$ 求和并加上 relevance 项，就得到

$$
F_\ell(A)\le F_\ell(B).
$$

### 次模性

**命题 2.**
在上面的假设下，$F_\ell(S)$ 是次模的：对任意

$$
A\subseteq B\subseteq\mathcal{N},
\qquad
x\in\mathcal{N}\setminus B,
$$

都有

$$
F_\ell(A\cup\{x\})-F_\ell(A)
\ge
F_\ell(B\cup\{x\})-F_\ell(B).
$$

**证明。**
记

$$
\Delta(x\mid S)=F_\ell(S\cup\{x\})-F_\ell(S)
$$

为边际收益。
直接相关性项始终贡献 $\rho_x$。
对于覆盖项，定义

$$
m_j(S)=\max_{i\in S}M_{ji}.
$$

加入 $x$ 后的增量覆盖为

$$
m_j(S\cup\{x\})-m_j(S)
=
\left[M_{jx}-m_j(S)\right]_+.
$$

由于 $A\subseteq B$，有 $m_j(A)\le m_j(B)$。
对任意固定 $u$，函数 $z\mapsto [u-z]_+$ 关于 $z$ 是单调不增的，因此

$$
\left[M_{jx}-m_j(A)\right]_+
\ge
\left[M_{jx}-m_j(B)\right]_+.
$$

乘上 $w_j\ge0$ 后对 $j$ 求和，再乘 $\lambda\ge0$，并加上同样的 relevance 增量 $\rho_x$，可得

$$
\Delta(x\mid A)\ge \Delta(x\mid B).
$$

因此 $F_\ell$ 是次模的。

### 精确贪心近似

**定理 1.**
设

$$
S^\star=\operatorname*{arg\,max}_{|S|\le K}F_\ell(S)
$$

为最优证据覆盖集合。
设 $S_g$ 是运行 $K$ 步精确贪心边际选择得到的集合。
则

$$
F_\ell(S_g)\ge (1-1/e)F_\ell(S^\star).
$$

**证明。**
设第 $t$ 步后的贪心集合为 $S_t$，并令

$$
\mathrm{OPT}=F_\ell(S^\star).
$$

由单调性，

$$
F_\ell(S^\star)\le F_\ell(S_t\cup S^\star).
$$

由次模性，把 $S^\star\setminus S_t$ 中的元素逐个加到 $S_t$ 上时，总增益不超过这些元素在 $S_t$ 处边际收益之和：

$$
F_\ell(S_t\cup S^\star)-F_\ell(S_t)
\le
\sum_{x\in S^\star\setminus S_t}\Delta(x\mid S_t).
$$

因此，

$$
\mathrm{OPT}-F_\ell(S_t)
\le
\sum_{x\in S^\star\setminus S_t}\Delta(x\mid S_t).
$$

由于 $|S^\star|\le K$，至少存在一个候选 token 的边际收益不小于

$$
\frac{\mathrm{OPT}-F_\ell(S_t)}{K}.
$$

精确贪心步骤会选择边际收益最大的 token，因此

$$
F_\ell(S_{t+1})-F_\ell(S_t)
\ge
\frac{\mathrm{OPT}-F_\ell(S_t)}{K}.
$$

令

$$
G_t=\mathrm{OPT}-F_\ell(S_t).
$$

则

$$
G_{t+1}\le \left(1-\frac{1}{K}\right)G_t.
$$

经过 $K$ 步后，

$$
G_K\le \left(1-\frac{1}{K}\right)^K\mathrm{OPT}\le e^{-1}\mathrm{OPT}.
$$

因此

$$
F_\ell(S_g)=F_\ell(S_K)\ge (1-1/e)\mathrm{OPT}.
$$

### 条件性近似贪心界

设某个近似选择规则在第 $t$ 步选择 $\hat i_t$ 时满足

$$
\Delta(\hat i_t\mid S_{t-1})
\ge
\max_{i\notin S_{t-1}}\Delta(i\mid S_{t-1})
-
\varepsilon_t.
$$

那么相同的递推可以得到

$$
F_\ell(\hat S_K)
\ge
(1-1/e)F_\ell(S^\star)
-
\sum_{t=1}^{K}\varepsilon_t.
$$

这个结果只是条件性的。
它并没有证明某个具体的 MMR 风格规则具有很小的 $\varepsilon_t$。
因此，精确贪心规则拥有正式的近似保证，而高效的 MMR 风格实现需要通过消融实验来检验。

### 边界

上述分析不声称：

1. 对 hard token deletion 的可微松弛；
2. 对最终 logit loss、交叉熵或 VQA 准确率的上界；
3. token 对最终答案的反事实干预或真实因果效应；
4. 对 MMR 风格 surrogate 的保证，除非它的近似误差有界；
5. 对剪枝后 token 表示跨层演化的完整建模。

理论支持的是一个局部选择原则：精确贪心选择对于问题条件化的证据覆盖目标是有原则的。
这个局部目标对端到端 LVLM 行为的影响，必须由评估协议通过实验来回答。

