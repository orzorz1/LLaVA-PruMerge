# 视觉 Token 剪枝文稿解读：基于证据覆盖的数学推导与方法分析

> 本文档面向论文写作、组会汇报或答辩讲解，围绕“证据覆盖子集选择”文稿展开系统解读，重点说明其中的数学推导，并结合方法总结中的“反事实背景扣除、语义相关性与上下文支持解耦、Coarse-to-Fine 两阶段选择”进行深入分析。

[TOC]

---

## 1. 整体问题：为什么视觉 Token 剪枝不能只是 Top-K 排序

大视觉语言模型（LVLMs）通常将图像编码为大量视觉 token，并与文本 token 一起输入语言模型。随着图像分辨率、多图输入和视频输入规模增加，视觉 token 数量显著增长，从而带来更高的注意力计算成本、KV-cache 占用和预填充延迟。

视觉 token 中确实存在大量冗余信息：一部分 token 彼此覆盖相似视觉区域，一部分 token 对当前问题没有直接贡献，还有一部分 token 可能只反映图像显著性而非问题相关性。因此，视觉 token 剪枝的关键并不是简单减少 token 数量，而是在有限预算下保留真正支持当前问题回答的视觉信息。

传统方法通常将剪枝写成一个 token ranking 问题：

$$
S=\operatorname{TopK}_{i}(s_i),
$$

即先为每个视觉 token 计算独立重要性分数 $s_i$，再保留排名最高的 $K$ 个 token。这种方法简单高效，但存在一个根本局限：它默认每个 token 的价值可以独立评估，而忽略了 token 之间的上下文互补关系。

在多模态推理中，真正重要的往往不是若干个单点响应最高的 token，而是一个能够共同支撑回答的视觉证据集合。例如：

- 一个 token 可能直接对应问题中的目标对象；
- 另一个 token 本身响应不高，但提供空间关系、OCR 邻域或局部结构；
- 若只保留原始响应最高的 token，可能会保留多个相似区域，却误删关键上下文。

因此，文稿将视觉 token 剪枝从 **independent ranking** 重新表述为 **question-conditioned evidence subset construction**，即：在当前问题条件下，从全量视觉 token 中构造一个紧凑、相关、上下文充分且低冗余的证据子集。

---

## 2. 剪枝层上的基本定义

设在视觉语言模型第 $\ell$ 层执行剪枝之前，视觉 token 表示为：

$$
H_\ell=\{h_i\}_{i=1}^{n},\qquad h_i\in\mathbb{R}^d.
$$

其中：

- $n$ 表示原始视觉 token 数量；
- $h_i$ 表示第 $i$ 个视觉 token 的隐藏表示；
- $d$ 表示隐藏维度。

剪枝目标是在预算 $K\ll n$ 下选择保留集合：

$$
S\subseteq\{1,\ldots,n\},\qquad |S|\le K.
$$

传统 Top-K 方法关注的是单个 token 的分数 $s_i$，而本文稿关注的是集合 $S$ 的整体证据价值。因此，需要定义一个集合函数 $F_\ell(S)$，用于衡量集合 $S$ 在当前问题条件下的证据覆盖质量。

---

## 3. 背景归一化：从原始响应到相对证据贡献

### 3.1 原始响应的问题

设从剪枝层的 question-to-visual attention 或 query-conditioned response 中得到每个 token 的原始响应：

$$
a_i.
$$

直观上，$a_i$ 可以表示 token $h_i$ 对当前问题的响应强度。但直接使用 $a_i$ 作为重要性分数并不稳健，因为原始响应可能混合了多种因素：

1. **问题相关的真实语义响应**；
2. **任务无关的视觉显著性**；
3. **图像结构中心区域带来的聚合效应**；
4. **语言先验或常见视觉概念共现带来的虚高响应**。

因此，方法总结中强调：剪枝不应直接依赖原始响应强度，而应在抑制背景响应后重新估计 token 的相对贡献。

### 3.2 Leave-One 背景扣除

文稿采用如下背景归一化响应：

$$
r_i=a_i-\frac{1}{n-1}\sum_{u\ne i}a_u.
$$

该公式表示：第 $i$ 个 token 的校准响应等于它自身的原始响应，减去除自身以外所有 token 的平均响应。

其直观含义是：

> 我们不直接问“这个 token 响应有多强”，而是问“在扣除同图像内背景响应之后，这个 token 是否仍然相对突出”。

这与方法总结中的“反事实 token 选择”思想一致。背景扣除可以看作一种轻量的反事实校准：如果一个 token 的高响应只是因为整张图像或某类区域整体显著，那么这种共享背景会被削弱；如果一个 token 在扣除背景后仍然突出，则更可能与当前问题相关。

### 3.3 与均值中心化的关系

设全局均值为：

$$
\bar a=\frac{1}{n}\sum_{j=1}^{n}a_j.
$$

普通中心化响应为：

$$
\tilde a_i=a_i-\bar a.
$$

leave-one 背景扣除为：

$$
\tilde a_i^{\mathrm{loo}}
=
a_i-\frac{1}{n-1}\sum_{j\ne i}a_j.
$$

由于：

$$
\sum_{j\ne i}a_j
=
\sum_{j=1}^{n}a_j-a_i
=
n\bar a-a_i,
$$

因此：

$$
\tilde a_i^{\mathrm{loo}}
=
a_i-\frac{n\bar a-a_i}{n-1}
=
\frac{n}{n-1}(a_i-\bar a).
$$

这说明 leave-one 背景扣除与均值中心化只差一个正常数因子 $\frac{n}{n-1}$。因此，在单一分支内部，它不会改变 token 排序，但可以消除共享加性背景，使响应尺度在多分支融合时更加稳定。

### 3.4 非负校准：从 $r_i$ 到 $\rho_i$

证据覆盖目标需要 relevance 项非负，因此文稿不直接使用可能为负的 $r_i$，而是定义：

$$
\rho_i=\phi(r_i),
\qquad
\phi(r)=\operatorname{softplus}(r/\eta).
$$

其中 $\eta>0$ 是尺度参数。

softplus 的作用包括：

1. 将有符号响应 $r_i$ 映射为非负证据强度；
2. 保留 $r_i$ 的单调顺序；
3. 避免 ReLU 将低于背景的 token 直接截断为严格零；
4. 允许低直接响应 token 仍然通过结构覆盖项被选中。

因此，$\rho_i$ 不应被解释为严格的因果效应，而应被理解为经过背景校准后的直接问题相关性强度。

---

## 4. 结构支持矩阵：建模视觉上下文支持

除了直接问题相关性，文稿还定义结构支持矩阵：

$$
M_{ji}\ge 0.
$$

其中 $M_{ji}$ 表示 token $h_i$ 对 token $h_j$ 的视觉结构支持强度。

可以这样理解：

- $h_j$ 是被支持或被覆盖的候选证据 token；
- $h_i$ 是可能提供视觉上下文、局部结构、空间关系或 OCR 邻域支持的 token；
- $M_{ji}$ 越大，说明 $h_i$ 对 $h_j$ 的结构支持越强。

默认情况下，$M_{ji}$ 可以取剪枝层 visual-to-visual attention 的多头平均。由于 attention 权重天然非负，因此满足：

$$
M_{ji}\ge 0.
$$

如果使用 cosine similarity，则必须进行非负化，例如：

$$
M_{ji}=\max(\operatorname{cos}(h_j,h_i),0),
$$

或：

$$
M_{ji}=\frac{\operatorname{cos}(h_j,h_i)+1}{2}.
$$

这一点非常关键。$M_{ji}\ge 0$ 不是一个可有可无的实现细节，而是后续证明目标函数单调性和次模性的必要条件。如果 $M_{ji}$ 可以为负，那么加入一个 token 可能降低 coverage 项，从而破坏单调性。

---

## 5. 问题条件化权重 $w_j$

为了让结构支持受到当前问题引导，文稿根据背景归一化响应定义：

$$
w_j=\frac{\exp(r_j/\tau)}{\sum_{u=1}^{n}\exp(r_u/\tau)},
$$

其中 $\tau>0$ 是温度系数。

该权重满足：

$$
w_j\ge 0,
\qquad
\sum_{j=1}^{n}w_j=1.
$$

$w_j$ 越大，表示 token $h_j$ 越可能是当前问题相关的候选证据。这样，coverage 项并不是无条件覆盖所有视觉 token，而是优先覆盖与问题相关的视觉区域。

这里可以看到方法设计中的解耦关系：

| 数学量 | 来源 | 方法含义 |
|---|---|---|
| $\rho_i$ | query-to-token response | 直接语义相关性 |
| $M_{ji}$ | token-to-token interaction | 视觉结构支持 |
| $w_j$ | 背景归一化后的问题响应 | 问题条件化覆盖权重 |

这对应方法总结中的核心思想：先通过 query-to-token 交互识别问题相关候选，再通过 token-to-token 交互补充视觉上下文支持。

---

## 6. 证据覆盖目标函数

文稿定义剪枝层上的证据覆盖目标为：

$$
F_\ell(S)
=
\sum_{i\in S}\rho_i
+
\lambda
\sum_{j=1}^{n} w_j \max_{i\in S} M_{ji},
$$

其中 $\lambda\ge 0$ 控制结构覆盖项的权重。当 $S=\varnothing$ 时，约定：

$$
\max_{i\in S}M_{ji}=0.
$$

该目标由两部分组成。

### 6.1 直接证据相关性项

第一项为：

$$
\sum_{i\in S}\rho_i.
$$

它鼓励模型保留与当前问题直接相关的视觉 token。如果目标函数只有这一项，则最优选择会退化为按照 $\rho_i$ 排序的 Top-K。

### 6.2 结构覆盖项

第二项为：

$$
\lambda
\sum_{j=1}^{n}w_j\max_{i\in S}M_{ji}.
$$

它鼓励保留集合 $S$ 覆盖问题相关 token 周围的视觉上下文。

这里使用 $\max$ 而不是简单求和，是整个目标函数的关键。对于每个被覆盖对象 $j$，目标函数只记录当前集合中最强的支持关系：

$$
\max_{i\in S}M_{ji}.
$$

这意味着，如果多个被选 token 覆盖同一个视觉区域或同一类结构支持，目标函数不会重复奖励它们。于是，该目标天然倾向于选择互补证据，而不是把预算集中在相似 token 上。

### 6.3 理想选择问题

在预算约束下，理想证据子集选择可写为：

$$
S^\star
=
\operatorname*{arg\,max}_{S\subseteq\{1,\ldots,n\},\, |S|\le K}
F_\ell(S).
$$

该目标并不声称直接等价于最终 VQA 准确率，也不声称严格上界物理删除 token 后的最终 logit 损失。它是一个剪枝层上的可计算代理目标，用来刻画：

> 在当前问题条件下，哪些 token 构成紧凑、相关、上下文充分且低冗余的视觉证据子集。

---

## 7. 单调性证明

### 7.1 命题

在以下条件下：

1. $\rho_i\ge 0$；
2. $M_{ji}\ge 0$；
3. $w_j\ge 0$ 且 $\sum_jw_j=1$；
4. $\lambda\ge 0$；

目标函数 $F_\ell(S)$ 是单调集合函数，即对任意：

$$
A\subseteq B\subseteq\mathcal{N},
$$

有：

$$
F_\ell(A)\le F_\ell(B).
$$

### 7.2 证明过程

由于 $A\subseteq B$，且 $\rho_i\ge 0$，所以：

$$
\sum_{i\in A}\rho_i
\le
\sum_{i\in B}\rho_i.
$$

对于 coverage 项，固定任意 $j$。因为 $A\subseteq B$，最大化范围从 $A$ 扩大到 $B$，所以：

$$
\max_{i\in A}M_{ji}
\le
\max_{i\in B}M_{ji}.
$$

又因为 $w_j\ge 0$ 且 $\lambda\ge 0$，所以：

$$
\lambda\sum_{j=1}^{n}w_j\max_{i\in A}M_{ji}
\le
\lambda\sum_{j=1}^{n}w_j\max_{i\in B}M_{ji}.
$$

将 relevance 项与 coverage 项相加，得到：

$$
F_\ell(A)\le F_\ell(B).
$$

### 7.3 含义

单调性说明：在该目标函数下，加入更多 token 至少不会降低证据覆盖值。换言之，只要还有预算，新增 token 的边际收益不会为负。因此，在 $|S|\le K$ 的预算约束下，最优解通常会倾向于使用完整预算。

---

## 8. 次模性证明

### 8.1 命题

目标函数 $F_\ell(S)$ 是次模集合函数，即对任意：

$$
A\subseteq B\subseteq\mathcal{N},
\qquad
x\in\mathcal{N}\setminus B,
$$

有：

$$
F_\ell(A\cup\{x\})-F_\ell(A)
\ge
F_\ell(B\cup\{x\})-F_\ell(B).
$$

这表示边际收益递减：当前集合越大，再加入同一个 token 的新增价值越小。

### 8.2 Relevance 项的边际收益

定义边际收益：

$$
\Delta(x\mid S)=F_\ell(S\cup\{x\})-F_\ell(S).
$$

对于 relevance 项：

$$
\sum_{i\in S}\rho_i,
$$

无论当前集合 $S$ 是什么，加入 $x$ 的边际收益都是：

$$
\rho_x.
$$

因此 relevance 项是 modular 的，也自然满足次模性。

### 8.3 Coverage 项的边际收益

固定任意 $j$，定义：

$$
m_j(S)=\max_{i\in S}M_{ji}.
$$

加入 $x$ 后，第 $j$ 个对象的新增覆盖为：

$$
m_j(S\cup\{x\})-m_j(S)
=
\max\{m_j(S),M_{jx}\}-m_j(S)
=
[M_{jx}-m_j(S)]_+,
$$

其中：

$$
[z]_+=\max(z,0).
$$

因为 $A\subseteq B$，所以：

$$
m_j(A)\le m_j(B).
$$

而函数：

$$
z\mapsto [u-z]_+
$$

关于 $z$ 单调不增。因此：

$$
[M_{jx}-m_j(A)]_+
\ge
[M_{jx}-m_j(B)]_+.
$$

乘以非负权重 $w_j$ 并对 $j$ 求和，再乘以 $\lambda\ge 0$，可得 coverage 项的边际收益递减。

加上相同的 relevance 边际收益 $\rho_x$，得到：

$$
\Delta(x\mid A)\ge \Delta(x\mid B).
$$

因此，$F_\ell(S)$ 是次模函数。

### 8.4 含义

次模性是该方法“去冗余”的数学基础。它说明：

- 如果某个视觉区域尚未被覆盖，加入相关 token 会有较高收益；
- 如果该区域已经被已有 token 覆盖，再加入相似 token 的收益会下降；
- 因此，目标函数天然鼓励选择互补证据，而不是重复选择冗余 token。

---

## 9. 完整边际收益公式

完整贪心算法在每一步选择真实边际收益最大的 token：

$$
i_t
=
\operatorname*{arg\,max}_{i\notin S_{t-1}}
\Delta(i\mid S_{t-1}),
$$

其中：

$$
\Delta(i\mid S)=F_\ell(S\cup\{i\})-F_\ell(S).
$$

由目标函数定义可得：

$$
\Delta(i\mid S)
=
\rho_i
+
\lambda
\sum_{j=1}^{n}w_j
\left[
M_{ji}-\max_{u\in S}M_{ju}
\right]_+.
$$

### 9.1 推导过程

relevance 项变化为：

$$
\sum_{u\in S\cup\{i\}}\rho_u-
\sum_{u\in S}\rho_u
=
\rho_i.
$$

coverage 项变化为：

$$
\lambda
\sum_{j=1}^{n}w_j
\left(
\max_{u\in S\cup\{i\}}M_{ju}
-
\max_{u\in S}M_{ju}
\right).
$$

注意：

$$
\max_{u\in S\cup\{i\}}M_{ju}
=
\max\left\{\max_{u\in S}M_{ju},M_{ji}\right\}.
$$

因此：

$$
\max_{u\in S\cup\{i\}}M_{ju}
-
\max_{u\in S}M_{ju}
=
\left[
M_{ji}-\max_{u\in S}M_{ju}
\right]_+.
$$

代回即可得到完整边际收益公式。

### 9.2 公式解释

该公式说明，一个 token 的价值由两部分组成：

1. **直接问题相关性**：$\rho_i$；
2. **新增结构覆盖价值**：

$$
\lambda
\sum_{j=1}^{n}w_j
\left[
M_{ji}-\max_{u\in S}M_{ju}
\right]_+.
$$

如果 token $i$ 能够为当前尚未覆盖的问题相关区域提供强支持，则第二项较大；如果它只是在重复已有 token 的覆盖区域，则第二项较小。

这正好解释了为什么该方法能够保留一些原始响应不高、但具有上下文支持价值的 token。

---

## 10. 贪心近似保证

### 10.1 定理

令：

$$
S^\star=\operatorname*{arg\,max}_{|S|\le K}F_\ell(S)
$$

为最优集合，令 $S_g$ 为每一步选择最大边际收益的贪心算法所得集合，且 $|S_g|=K$。由于 $F_\ell(S)$ 是单调次模函数，有经典近似保证：

$$
F_\ell(S_g)\ge (1-1/e)F_\ell(S^\star).
$$

### 10.2 证明过程

记第 $t$ 步后的贪心集合为 $S_t$，其中 $S_0=\varnothing$，$|S_t|=t$。令：

$$
\mathrm{OPT}=F_\ell(S^\star).
$$

由于 $F_\ell$ 单调，有：

$$
F_\ell(S^\star)
\le
F_\ell(S_t\cup S^\star).
$$

由次模性，依次加入 $S^\star\setminus S_t$ 中元素的总收益，不超过这些元素在当前集合 $S_t$ 处的边际收益之和：

$$
F_\ell(S_t\cup S^\star)-F_\ell(S_t)
\le
\sum_{x\in S^\star\setminus S_t}\Delta(x\mid S_t).
$$

因此：

$$
\mathrm{OPT}-F_\ell(S_t)
\le
\sum_{x\in S^\star\setminus S_t}\Delta(x\mid S_t).
$$

因为 $|S^\star|\le K$，右侧至多包含 $K$ 个元素。令：

$$
\Delta_{\max}(S_t)=\max_{i\notin S_t}\Delta(i\mid S_t),
$$

则：

$$
\mathrm{OPT}-F_\ell(S_t)
\le
K\Delta_{\max}(S_t).
$$

因此：

$$
\Delta_{\max}(S_t)
\ge
\frac{\mathrm{OPT}-F_\ell(S_t)}{K}.
$$

贪心算法第 $t+1$ 步选择最大边际收益元素，因此：

$$
F_\ell(S_{t+1})-F_\ell(S_t)
\ge
\frac{\mathrm{OPT}-F_\ell(S_t)}{K}.
$$

定义剩余差距：

$$
G_t=\mathrm{OPT}-F_\ell(S_t).
$$

则：

$$
G_{t+1}
\le
\left(1-\frac{1}{K}\right)G_t.
$$

递推 $K$ 步得到：

$$
G_K
\le
\left(1-\frac{1}{K}\right)^K\mathrm{OPT}
\le
e^{-1}\mathrm{OPT}.
$$

因此：

$$
F_\ell(S_K)
=
\mathrm{OPT}-G_K
\ge
(1-1/e)\mathrm{OPT}.
$$

由于 $S_K=S_g$，定理得证。

### 10.3 含义

该定理说明：如果我们确实执行完整边际收益贪心算法，那么它不是一般启发式，而是在证据覆盖目标下具有严格近似最优保证的选择方法。

需要注意的是，该保证只针对剪枝层代理目标 $F_\ell(S)$，并不直接保证最终 VQA 准确率，也不直接保证物理删除 token 后的最终 logit 损失。

---

## 11. Efficient MMR-style 实现与理论目标的关系

完整边际收益贪心每一步都需要计算：

$$
\sum_{j=1}^{n}w_j
\left[
M_{ji}-\max_{u\in S}M_{ju}
\right]_+,
$$

这需要维护所有 $j$ 上的当前最大覆盖值，计算开销较高。

为了降低推理成本，文稿提出一个轻量近似。

当 $S=\varnothing$ 时：

$$
\Delta(i\mid \varnothing)
=
\rho_i
+
\lambda\sum_{j=1}^{n}w_jM_{ji}.
$$

因此可以定义单 token evidence score：

$$
s_i=\rho_i+\lambda c_i,
\qquad
c_i=\sum_{j=1}^{n}w_jM_{ji}.
$$

其中：

- $\rho_i$ 表示 query-to-token evidence relevance；
- $c_i$ 表示 query-guided token-to-token structural support；
- $s_i$ 是完整 evidence coverage 目标在空集合处的初始边际收益。

为了进一步近似边际递减，可加入 MMR-style 冗余惩罚：

$$
i_t
=
\operatorname*{arg\,max}_{i\notin S_{t-1}}
\left[
s_i
-
\gamma
\max_{u\in S_{t-1}}\operatorname{sim}(h_i,h_u)
\right].
$$

其中 $\gamma\ge 0$ 控制冗余惩罚强度。

该公式的解释是：

- $s_i$ 估计 token 的初始证据价值；
- $\max_{u\in S_{t-1}}\operatorname{sim}(h_i,h_u)$ 估计该 token 与已选集合的重复程度；
- $\gamma$ 控制去冗余力度。

当 $\gamma=0$ 时，方法退化为按照 $s_i$ 的 Top-K 排序；当 $\gamma$ 较大时，方法更倾向于选择与已有 token 不相似的互补 token。

---

## 12. Approximate Greedy 的条件性保证

文稿进一步给出一个条件性结论。若近似选择在第 $t$ 步满足：

$$
\Delta(\hat i_t\mid S_{t-1})
\ge
\max_{i\notin S_{t-1}}\Delta(i\mid S_{t-1})
-
\varepsilon_t,
$$

其中 $\varepsilon_t\ge 0$ 表示第 $t$ 步的边际近似误差，则近似贪心得到的集合 $\hat S_K$ 满足：

$$
F_\ell(\hat S_K)
\ge
(1-1/e)F_\ell(S^\star)
-
\sum_{t=1}^{K}\varepsilon_t.
$$

该结论说明：如果某个近似规则每一步都足够接近真实边际收益最大值，则最终目标值只会损失一个累计误差项。

但是，这一结论并不自动证明 MMR-style 公式一定具有较小的 $\varepsilon_t$。因此，论文中必须谨慎表述：

> Exact evidence greedy 具有 $(1-1/e)$ 理论保证；MMR-style 选择是其高效经验近似，需要通过消融实验验证。

合理的消融实验包括：

1. Exact marginal greedy；
2. MMR-style surrogate；
3. 无去冗余的 evidence Top-K；
4. 不同 $\gamma$ 设置；
5. 不同 $\lambda$ 设置；
6. single-stage 与 two-stage pruning 对比。

---

## 13. 与 Coarse-to-Fine 两阶段选择的结合

方法总结中强调，整体流程采用 coarse-to-fine 两阶段选择策略。

第一阶段以较高召回率筛选候选 token，解决：

> 当前问题首先应该关注哪些视觉信息？

第二阶段在候选集合内部建模上下文支持并压缩冗余，解决：

> 哪些 token 值得与问题相关候选一起被最终保留？

在数学文稿中，这一过程可以理解为 layer-wise evidence coverage 目标的工程实现。

第一阶段可以使用较大的候选预算：

$$
K_1=\left\lceil \sqrt{nK}\right\rceil,
$$

第二阶段使用最终预算：

$$
K_2=K.
$$

其中 $K_1>K_2$，第一阶段强调高召回，第二阶段强调精筛。

该设计的作用包括：

1. 避免早期层表示不稳定导致关键 token 被过早删除；
2. 让候选 token 经过后续层重新上下文化；
3. 在更稳定的表示上重新计算 evidence score；
4. 通过第二阶段完成更可靠的上下文支持建模和冗余压缩。

需要注意的是，two-stage pruning 并不构成跨层全局最优性的理论证明。它是一种降低单层短视风险的工程设计，需要通过剪枝层位置、stage gap、single-stage vs. two-stage 等消融实验验证。

---

## 14. 理论边界与非声明

文稿的一个重要优点是清楚限定了理论边界。

它证明的是：

$$
\text{exact greedy is principled for a question-conditioned evidence coverage objective.}
$$

而不是：

$$
\text{our selection rule exactly minimizes the hard-pruning loss of the full model.}
$$

具体来说，该理论不声称：

1. 物理删除 token 后最终 logit loss 一定被 $F_\ell(S)$ 严格控制；
2. $F_\ell(S)$ 与最终任务准确率严格等价；
3. $(1-1/e)$ 保证直接适用于 VQA accuracy；
4. 背景归一化响应是 token 对最终答案的真实因果效应；
5. MMR-style 实现无条件继承 exact greedy 的理论保证；
6. 单层目标可以完整刻画后续所有 Transformer 层中的动态变化。

这种理论边界是合理且必要的。因为 hard pruning 会改变序列长度、位置编码、attention softmax 范围和后续层表示，若直接对最终 logit loss 做强连续化证明，往往需要很强且难以验证的模型假设。

因此，本文稿选择更稳健的路线：

1. 在固定剪枝层定义可计算的离散代理目标；
2. 证明该目标具有单调性和次模性；
3. 证明 exact greedy 对该目标具有近似最优保证；
4. 将 MMR-style 实现表述为高效经验代理；
5. 通过实验验证代理目标是否带来端到端性能收益。

---

## 15. 与方法总结的统一解释

结合方法总结，可以将整个方法概括为以下链条：

### 15.1 反事实背景扣除

通过：

$$
r_i=a_i-\frac{1}{n-1}\sum_{u\ne i}a_u,
$$

方法抑制任务无关背景响应，使 token 分数更接近“超出背景期望后的问题相关贡献”。

### 15.2 语义相关性与上下文支持解耦

通过：

$$
\rho_i=\operatorname{softplus}(r_i/\eta),
$$

建模 token 的直接问题相关性；通过：

$$
M_{ji},
$$

建模 token-to-token 的视觉上下文支持；通过：

$$
w_j=\frac{\exp(r_j/\tau)}{\sum_{u=1}^{n}\exp(r_u/\tau)},
$$

让结构支持受到当前问题引导。

### 15.3 证据覆盖子集选择

通过目标函数：

$$
F_\ell(S)
=
\sum_{i\in S}\rho_i
+
\lambda
\sum_{j=1}^{n} w_j \max_{i\in S} M_{ji},
$$

方法从“选择高分 token”转向“构造证据覆盖子集”。

### 15.4 去冗余选择

通过 $\max$ coverage 结构和 MMR-style penalty：

$$
s_i
-
\gamma
\max_{u\in S_{t-1}}\operatorname{sim}(h_i,h_u),
$$

方法减少重复视觉信息，鼓励选择互补 token。

### 15.5 Coarse-to-Fine 实现

通过两阶段剪枝，方法先高召回定位候选 token，再在重新上下文化后的表示上完成最终精筛，从而缓解早期硬剪枝的误删风险。

---

## 16. 可用于论文中的概括表述

可以将该方法的核心叙事概括为：

> 本方法将视觉 token 剪枝从启发式显著性排序转化为问题条件化的证据覆盖子集选择。具体而言，我们首先通过背景归一化抑制任务无关响应，得到校准后的直接证据相关性；随后利用 token-to-token 结构支持建模视觉上下文，并通过 coverage 目标鼓励保留能够覆盖问题相关区域的互补 token。该目标是单调次模函数，因此完整边际贪心算法具有经典的 $(1-1/e)$ 近似保证。为降低推理开销，实际实现采用 MMR-style 去冗余代理近似完整边际收益，并通过 coarse-to-fine 两阶段剪枝在效率和证据保留之间取得平衡。

---

## 17. 最终总结

这份文稿的核心价值在于，它没有试图对整个 Transformer 的 hard pruning 行为做过强、难以验证的连续化证明，而是在剪枝层上构造了一个明确、离散、可分析的 evidence coverage 目标。

该目标：

$$
F_\ell(S)
=
\sum_{i\in S}\rho_i
+
\lambda
\sum_{j=1}^{n} w_j \max_{i\in S} M_{ji},
$$

同时刻画了三类需求：

1. 保留与当前问题直接相关的视觉 token；
2. 保留能够提供上下文支持的视觉 token；
3. 避免重复选择冗余 token。

由于该目标具有单调性和次模性，完整边际贪心算法能够获得：

$$
F_\ell(S_g)\ge (1-1/e)F_\ell(S^\star).
$$

结合方法总结来看，该理论框架为“反事实背景扣除、语义相关性与上下文支持解耦、Coarse-to-Fine 两阶段剪枝”提供了统一解释。它说明视觉 token 剪枝不应只是删除低分 token，而应是在有限预算下构造一个更适合当前问题推理的紧凑视觉证据集合。

---

## 参考来源

本文档根据以下材料整理与扩展：

1. 《证据覆盖子集选择：正文叙述与附录证明》
2. 《方法总结》

