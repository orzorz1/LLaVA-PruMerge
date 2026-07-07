# 反事实视觉 Token 剪枝的理论分析

## 1. 问题定义

给定问题 $Q$、视觉 token 序列

$$
V=\{v_i\}_{i=1}^n
$$

并记 token 索引集合为

$$
\mathcal{N}=\{1,\ldots,n\}
$$

在当前解码步，设目标答案 token 为 $a^\star$，模型对候选答案 token $a$ 的输出 logit 为

$$
z_\theta(a\mid Q,V)
$$

本文将目标答案证据分数定义为 logit margin：

$$
F(Q,V)
=
z_\theta(a^\star\mid Q,V)
-
\log
\sum_{a\neq a^\star}
\exp z_\theta(a\mid Q,V)
$$

该分数刻画视觉输入 $V$ 对目标答案 token $a^\star$ 的支持强度。对于多 token 答案，上述分析可以逐解码步应用。若答案序列为 $a_{1:T}^\star$，可定义序列级证据分数为

$$
F_{\mathrm{seq}}(Q,V)
=
\sum_{t=1}^T F_t(Q,V)
$$

其中 $F_t$ 是第 $t$ 个解码步的 logit margin。本文默认在当前解码步计算 token 分数；对于多 token 答案，可逐步重复该过程，或使用首个答案 token 作为近似。

本文直接分析实际物理删除剪枝损失。对保留索引集合 $A\subseteq\mathcal{N}$，令

$$
V_A=(v_i)_{i\in A}^{\mathrm{ord}}
$$

表示按照原始视觉 token 顺序保留索引集合 $A$ 中 tokens 得到的子序列，定义真实物理剪枝损失为

$$
\mathcal{L}_{\mathrm{prune}}(A)
=
\mathcal{L}_{\mathrm{hard}}(A)
=
F(Q,V)-F(Q,V_A)
$$

该定义对应真实物理删除剪枝：不在 $A$ 中的 tokens 被直接删除，因此 Transformer 的序列长度和 attention softmax 范围都会改变。

---

## 2. Token 级响应依赖图拆解

对第 $i$ 个视觉 token $v_i$，固定其余视觉 tokens

$$
V_{-i}=\{v_j:j\in\mathcal{N},j \neq i\}
$$

本文将目标 token 的贡献拆成 question-token 分支和 token-token 分支：

$$
\Delta_i
=
\Delta_i^q
+
\lambda\Delta_i^v
$$

其中 $\Delta_i^q$ 表示目标 token 与问题 $Q$ 之间的问题相关贡献，$\Delta_i^v$ 表示目标 token 相对于其余视觉 tokens $V_{-i}$ 的结构支持贡献，$\lambda\geq 0$ 控制结构分支权重。

整体 token 级响应依赖图如下：

```mermaid
flowchart LR
    Q["Q<br/>问题"] --> Vi["v_i<br/>目标视觉 token"]
    Vm["V_-i<br/>其余视觉 tokens"] --> Vi

    Q --> S["S_i<br/>问题相关响应"]
    Vi --> S

    Vm --> C["C_i<br/>结构相关响应"]
    Vi --> C

    S --> Dq["Delta_i^q"]
    C --> Dv["Delta_i^v"]
    Dq --> D["Delta_i = Delta_i^q + lambda Delta_i^v"]
    Dv --> D
```

图中边 $Q \longrightarrow v_i$ 和 $V_{-i} \longrightarrow v_i$ 表示问题和其余视觉 tokens 对目标 token 的影响。上半部分是 question-token 分支，刻画问题 $Q$ 与目标视觉 token $v_i$ 对问题相关响应 $S_i$ 的共同影响；下半部分是 token-token 分支，刻画其余视觉 tokens $V_{-i}$ 与目标 token $v_i$ 对结构相关响应 $C_i$ 的共同影响。两个分支的理论形式相同，因此后续先展开 question-token 分支，再将同一逻辑推广到融合分数。

---

## 3. 反事实参考背景与差分分数

对目标 token $v_i$，固定问题和其余视觉 tokens，记上下文为

$$
X_i=(Q,V_{-i})
$$

令 $S_i(X_i,t)$ 表示在固定上下文 $X_i$ 下，将目标位置设为 token $t$ 后得到的问题相关响应。事实响应为

$$
S_i=S_i(X_i,v_i)
$$

从反事实角度看，目标位置的干预可写为

$$
do(T_i=t)
$$

该干预不改变问题 $Q$ 和其余视觉 tokens $V_{-i}$，只改变目标位置的 token 状态。因此，它刻画的是同一上下文中不同 token 取值带来的响应差异。

为了定义背景响应，先引入理论上的视觉数据流形 $\mathcal{M}$ 及其参考测度 $\mu$。理想反事实背景响应定义为

$$
S_i^{\mathrm{cf},\star}
=
\mathbb{E}_{v\sim\mu}
\big[
S_i(X_i,v)
\big]
=
\int_{\mathcal{M}} S_i(X_i,v)d\mu(v)
$$

该定义表示：在固定当前上下文 $X_i$ 后，用来自视觉数据流形的参考 token 替换目标位置，并计算平均问题相关响应。由于高维视觉流形上的积分在实际推理中不可计算，本文使用当前图像内除目标 token 外的所有视觉 tokens 构成经验参考集合：

$$
\mathcal{R}_i=\mathcal{N}\setminus\{i\}
$$

于是经验反事实背景响应为

$$
S_i^{\mathrm{cf}}
=
\dfrac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
S_i(X_i,v_j)
$$

这里不是额外随机采样，而是对当前图像中可用参考 tokens 的完整经验平均。若把当前图像的视觉 tokens 看作来自局部视觉分布的经验样本，则上式是对 $S_i^{\mathrm{cf},\star}$ 的经验近似。

question-token 分支的差分贡献定义为

$$
\Delta_i^q
=
S_i(X_i,v_i)
-
S_i^{\mathrm{cf}}
$$

token-token 分支采用相同定义。令 $C_i(X_i,t)$ 表示固定上下文下的视觉结构响应，则

$$
\Delta_i^v
=
C_i(X_i,v_i)
-
\dfrac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
C_i(X_i,v_j)
$$

最终综合差分分数为

$$
\Delta_i
=
\Delta_i^q
+
\lambda\Delta_i^v
$$

为了说明差分为什么能够削弱背景响应，考虑任一分支 $m\in\{q,v\}$ 的潜在响应分解：

$$
Y_i^m(t)
=
B_i^m(X_i)
+
G_i^m(X_i,t)
+
r_i^m(X_i,t)
$$

其中 $B_i^m(X_i)$ 是仅由固定上下文决定的共享背景项，$G_i^m(X_i,t)$ 是目标位置取值为 $t$ 时带来的 token 特异性增量，$r_i^m(X_i,t)$ 是未被前两项解释的残余项。对应的差分响应为

$$
D_i^m
=
Y_i^m(v_i)
-
\dfrac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
Y_i^m(v_j)
$$

代入上式得到

$$
D_i^m
=
\phi_i^m
+
e_i^m
$$

其中

$$
\phi_i^m
=
G_i^m(X_i,v_i)
-
\dfrac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
G_i^m(X_i,v_j)
$$

以及

$$
e_i^m
=
r_i^m(X_i,v_i)
-
\dfrac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
r_i^m(X_i,v_j)
$$

因此，共享背景项 $B_i^m(X_i)$ 在事实响应与参考响应中相同，会在差分中被抵消。差分分数保留的是目标 token 相对参考背景的增量响应，而不是原始响应中的上下文共享强度。

---

## 4. 物理剪枝的概率松弛

为了分析多个视觉 tokens 同时被物理删除时的联合影响，本文引入概率松弛视角。令 $m\in[0,1]^n$ 为保留概率向量，其中 $m_i$ 表示第 $i$ 个 token 被保留的概率。令 $z_i$ 为 0/1 保留随机变量，$z_i=1$ 表示保留，$z_i=0$ 表示删除，并满足

$$
z_i\sim\mathrm{Bernoulli}(m_i)
$$

定义在概率向量 $m$ 下的期望证据函数为

$$
g(m)
=
\mathbb{E}_{z\sim m}
\big[
F(Q,z\odot V)
\big]
$$

其中 $z\odot V$ 表示根据布尔掩码 $z$ 对视觉输入序列进行物理截断。当不剪枝时，对应全 $1$ 向量 $\mathbb{1}$，并有

$$
g(\mathbb{1})
=
F(Q,V)
$$

对任意保留集合 $A$，令 $m_A\in\{0,1\}^n$ 为其指示向量，即 $i\in A$ 时 $(m_A)_i=1$，$i\notin A$ 时 $(m_A)_i=0$。此时物理剪枝损失可写为

$$
\mathcal{L}_{\mathrm{prune}}(A)
=
g(\mathbb{1})
-
g(m_A)
$$

本文将概率松弛空间中的一阶独立贡献定义为

$$
\psi_i
=
\partial_i g(\mathbb{1})
$$

它表示在全保留状态附近提高第 $i$ 个 token 保留概率对目标答案证据分数的边际增益。若使用单点物理删除得到 Leave-One-Out 贡献

$$
\psi_i^{\mathrm{LOO}}
=
g(\mathbb{1})
-
g(\mathbb{1}_{\setminus i})
$$

则 $\psi_i^{\mathrm{LOO}}$ 是 $\psi_i$ 的有限差分观测。二者在光滑条件下相差一个受二阶项控制的局部误差。后续理论以 $\psi_i$ 作为一阶贡献锚点，实验中可用 $\psi_i^{\mathrm{LOO}}$ 作为可测近似。

---

## 5. 光滑性假设与非线性残差上界

原始物理删除剪枝的困难在于：多个 tokens 同时删除时，Transformer 的 attention softmax 范围、序列长度和中间特征都会共同改变。因此，多 token 剪枝损失通常不等于单 token 贡献的线性相加。本文不直接假设该残差有界，而是从期望证据函数 $g(m)$ 的光滑性推出残差上界。

### 假设 1. 概率松弛空间中的二阶光滑性

假设 $g(m)$ 在 $[0,1]^n$ 上二阶连续可微，并且存在常数 $B>0$，使得任意 $m\in[0,1]^n$ 满足

$$
\|\nabla^2 g(m)\|_2
\leq
B
$$

这里 $B$ 是光滑常数，对应常见优化理论中的 Hessian 谱范数上界。它刻画了联合改变多个 token 保留概率时，目标答案证据分数的二阶非线性强度。

令被删除集合为

$$
S_A=\mathcal{N}\setminus A
$$

并记

$$
d_A=m_A-\mathbb{1}
$$

则 $d_{A,i}=-1$ 当 $i\in S_A$，否则 $d_{A,i}=0$。因此

$$
\|d_A\|_2^2
=
|S_A|
=
n-k
$$

由二阶 Taylor 展开，存在位于 $\mathbb{1}$ 与 $m_A$ 之间的点 $m_A^\circ$，使得

$$
g(m_A)
=
g(\mathbb{1})
+
\nabla g(\mathbb{1})^{\mathsf{T}} d_A
+
\dfrac{1}{2}
d_A^{\mathsf{T}}
\nabla^2 g(m_A^\circ)
d_A
$$

因此剪枝损失为

$$
\mathcal{L}_{\mathrm{prune}}(A)
=
g(\mathbb{1})
-
g(m_A)
=
-
\nabla g(\mathbb{1})^{\mathsf{T}} d_A
-
\dfrac{1}{2}
d_A^{\mathsf{T}}
\nabla^2 g(m_A^\circ)
d_A
$$

由于 $d_{A,i}=-1$ 仅在 $i\in S_A$ 时成立，一阶项可化为

$$
-
\nabla g(\mathbb{1})^{\mathsf{T}} d_A
=
\sum_{i\in S_A}
\partial_i g(\mathbb{1})
=
\sum_{i\notin A}
\psi_i
$$

由此定义非线性残差

$$
R_{\mathrm{gap}}(A)
=
\mathcal{L}_{\mathrm{prune}}(A)
-
\sum_{i\notin A}
\psi_i
$$

则

$$
R_{\mathrm{gap}}(A)
=
-
\dfrac{1}{2}
d_A^{\mathsf{T}}
\nabla^2 g(m_A^\circ)
d_A
$$

利用假设 1 可得

$$
|R_{\mathrm{gap}}(A)|
\leq
\dfrac{1}{2}
\|\nabla^2 g(m_A^\circ)\|_2
\|d_A\|_2^2
\leq
\dfrac{B}{2}(n-k)
$$

这一结论将原先不可解释的残差界替换为由光滑性推出的二阶上界。它说明联合剪枝误差与被剪 tokens 数量 $n-k$ 成正比，并由模型在概率松弛空间中的二阶曲率 $B$ 控制。

---

## 6. 从排序差异到真实剪枝损失界

定义一阶贡献意义下的理想 top-$k$ 保留集合为

$$
A^\star
=
\operatorname*{arg\,max}_{|A|=k}
\sum_{i\in A}
\psi_i
$$

给定任意评分函数 $s_i$，由该分数选出的 top-$k$ 集合为

$$
A_s
=
\operatorname*{arg\,max}_{|A|=k}
\sum_{i\in A}
s_i
$$

定义实际保留集合相对于一阶贡献 oracle 的保留贡献排序差为

$$
\mathcal{D}_{\mathrm{rank}}(s)
=
\sum_{i\in A^\star}
\psi_i
-
\sum_{i\in A_s}
\psi_i
$$

由于 $A^\star$ 最大化一阶贡献总和，因此 $\mathcal{D}_{\mathrm{rank}}(s)\geq 0$。

### 定理 1. 光滑条件下的真实剪枝损失界

若假设 1 成立，则任意评分函数 $s_i$ 诱导的 top-$k$ 保留集合 $A_s$ 满足

$$
\mathcal{L}_{\mathrm{prune}}(A_s)
\leq
\mathcal{L}_{\mathrm{prune}}(A^\star)
+
\mathcal{D}_{\mathrm{rank}}(s)
+
B(n-k)
$$

进一步，令真实物理剪枝空间中的最优保留集合为

$$
A_{\mathrm{hard}}^\star
=
\operatorname*{arg\,min}_{|A|=k}
\mathcal{L}_{\mathrm{prune}}(A)
$$

则有

$$
\mathcal{L}_{\mathrm{prune}}(A_s)
\leq
\mathcal{L}_{\mathrm{prune}}(A_{\mathrm{hard}}^\star)
+
\mathcal{D}_{\mathrm{rank}}(s)
+
B(n-k)
$$

### 证明

由第 5 节的二阶残差界，对任意 $|A|=k$ 的集合有

$$
\mathcal{L}_{\mathrm{prune}}(A)
\leq
\sum_{i\notin A}
\psi_i
+
\dfrac{B}{2}(n-k)
$$

以及

$$
\mathcal{L}_{\mathrm{prune}}(A)
\geq
\sum_{i\notin A}
\psi_i
-
\dfrac{B}{2}(n-k)
$$

将上界用于 $A_s$，下界用于 $A^\star$，得到

$$
\mathcal{L}_{\mathrm{prune}}(A_s)
-
\mathcal{L}_{\mathrm{prune}}(A^\star)
\leq
\sum_{i\notin A_s}
\psi_i
-
\sum_{i\notin A^\star}
\psi_i
+
B(n-k)
$$

由于全集贡献总和固定，有

$$
\sum_{i\notin A_s}
\psi_i
-
\sum_{i\notin A^\star}
\psi_i
=
\sum_{i\in A^\star}
\psi_i
-
\sum_{i\in A_s}
\psi_i
=
\mathcal{D}_{\mathrm{rank}}(s)
$$

从而得到第一部分结论。

下面证明相对于 $A_{\mathrm{hard}}^\star$ 的界。由 $A^\star$ 的定义可知

$$
\sum_{i\notin A^\star}
\psi_i
\leq
\sum_{i\notin A_{\mathrm{hard}}^\star}
\psi_i
$$

又由排序差定义可得

$$
\sum_{i\notin A_s}
\psi_i
=
\sum_{i\notin A^\star}
\psi_i
+
\mathcal{D}_{\mathrm{rank}}(s)
\leq
\sum_{i\notin A_{\mathrm{hard}}^\star}
\psi_i
+
\mathcal{D}_{\mathrm{rank}}(s)
$$

将上界用于 $A_s$，下界用于 $A_{\mathrm{hard}}^\star$，得到

$$
\mathcal{L}_{\mathrm{prune}}(A_s)
\leq
\sum_{i\notin A_s}
\psi_i
+
\dfrac{B}{2}(n-k)
\leq
\sum_{i\notin A_{\mathrm{hard}}^\star}
\psi_i
+
\mathcal{D}_{\mathrm{rank}}(s)
+
\dfrac{B}{2}(n-k)
\leq
\mathcal{L}_{\mathrm{prune}}(A_{\mathrm{hard}}^\star)
+
\mathcal{D}_{\mathrm{rank}}(s)
+
B(n-k)
$$

证毕。

该定理的核心含义是：评分函数不需要精确回归复杂的真实物理剪枝损失。只要它选出的 top-$k$ 集合在一阶贡献总和上接近 $A^\star$，真实物理剪枝损失就由排序差和二阶光滑残差共同控制。

> **💡 理论深度解析：前人方法的隐式一阶陷阱**
>
> 前人方法，例如基于 Attention 权重、特征范数或局部显著性的视觉 token 剪枝，通常不会显式声明自己在做一阶近似。然而，从数学本质上看，它们普遍遵循同一种工程范式：先给每个 token 独立打分，再按照该分数排序，并一次性执行联合删除。这一范式等价于用独立一阶贡献来指导多变量联合干预。也就是说，无论具体分数来自 Attention、范数还是梯度启发式，只要最终执行的是“独立打分 + top-$k$ 保留 + 联合物理删除”，它就必然受到本文推导出的非线性残差界 $\mathcal{O}(L\Lambda^L(n-k))$ 的约束。所有启发式剪枝方法都处在同一片非线性乌云下；区别只在于谁能把本定理中的排序差 $\mathcal{D}_{\mathrm{rank}}(s)$ 压得更小。因此，压缩 $\mathcal{D}_{\mathrm{rank}}(s)$ 不是附加优化目标，而是在该非线性残差不可避免时真正能够改善剪枝性能的核心破局之道。

---

## 7. Transformer 深度相关的光滑常数解释

第 5 节中的 $B$ 不是任意引入的残差常数，而是期望证据函数 $g(m)$ 关于保留概率的 Hessian 谱范数上界。为了把该常数与 Transformer 结构联系起来，考虑一个 $L$ 层视觉语言 Transformer。令每层 attention 与 MLP 复合映射的局部 Jacobian 范数上界为 $\Lambda$，令权重矩阵和投影算子的局部 Lipschitz 常数吸收到常数 $C$ 中。若每层二阶曲率可由输入 token 范数与 softmax Jacobian 控制，则存在结构常数 $C>0$，使得

$$
B
=
\sup_m
\|\nabla^2 g(m)\|_2
\leq
C
L
\Lambda^L
\|V\|_{\infty}
$$

因此第 5 节的非线性残差进一步满足

$$
|R_{\mathrm{gap}}(A)|
\leq
\dfrac{B}{2}(n-k)
\leq
\mathcal{O}
\big(
(n-k)
L
\Lambda^L
\|V\|_{\infty}
\big)
$$

将该结果代入定理 1，可得结构化剪枝损失界：

$$
\mathcal{L}_{\mathrm{prune}}(A_s)
\leq
\mathcal{L}_{\mathrm{prune}}(A_{\mathrm{hard}}^\star)
+
\mathcal{D}_{\mathrm{rank}}(s)
+
\mathcal{O}
\big(
(n-k)
L
\Lambda^L
\|V\|_{\infty}
\big)
$$

这一界给出明确的物理解释：剪枝误差随被删除 token 数量 $n-k$ 增大而增大；同时，深层模型的误差可能随深度 $L$ 和层间放大因子 $\Lambda$ 快速累积。因此，在深层 Transformer 中进行激进联合剪枝时，单纯依赖独立贡献加和会更容易失效，而更准确的排序分数对控制 $\mathcal{D}_{\mathrm{rank}}(s)$ 更关键。

> **💡 理论深度解析：发散的灾难性上界**
>
> 一个自然的理论质疑是：界 $\mathcal{O}((n-k)L\Lambda^L\|V\|_{\infty})$ 会随着深度 $L$ 呈指数级放大，因此看起来是发散的。这里的发散并不是推导缺陷，而是对深层 Transformer 内部非线性耦合物理极限的诚实刻画。它从数学上解释了一个经验共识：在深层大模型中进行高比例、一次性联合剪枝时，attention 重归一化、残差传播和层间非线性耦合会共同放大删除扰动，最终可能导致灾难性崩溃。正因为整体环境天然具有发散趋势，本文方法的关键价值不在于消除该结构性上界，而在于通过反事实差分尽可能压缩 $\mathcal{D}_{\mathrm{rank}}(s)$，使被保留下来的 tokens 更接近一阶贡献意义下的核心骨架。当排序差被压到极低时，即使处在恶劣的发散区间，模型仍能优先保留最关键视觉证据，从而实现更稳定的优雅降级。
>
> **💡 理论深度解析：渐进式剪枝的工程指导**
>
> 本文理论对实际部署的直接启示是：如果单次剪枝的非线性惩罚随 $n-k$ 线性增长，并且在大深度 $L$ 下可能被 $\Lambda^L$ 放大，那么一次性大比例联合剪枝天然容易触发残差爆发。要突破这一物理限制，更合理的工程策略是采用渐进式或分层剪枝（Progressive Pruning）：将一次性大比例删除拆分为多次小比例干预，严格控制每一步的 $n-k$，使每一步的二阶残差保持在可控范围内；同时，在每一步中使用本文的反事实差分分数，使 $\mathcal{D}_{\mathrm{rank}}$ 尽可能接近 $0$。这样，每次剪枝都只承担小规模的非线性扰动，并尽量保留当前阶段的一阶核心 tokens。多步累积后，可以在不触发单次灾难性残差的前提下实现高比例压缩。因此，本理论不仅解释了为什么激进的一次性剪枝容易失败，也为渐进式剪枝提供了明确的数学依据。

---

## 8. 差分分数的噪声模型与 top-k 恢复概率

前文已经说明，只要评分函数选出的集合具有小的排序差，真实剪枝损失就可控。接下来分析差分分数为什么更可能选中理想 top-$k$ 集合。

本文不假设差分分数与一阶贡献完美对齐，而将差分分数建模为一阶贡献的含噪观测：

$$
\Delta_i
=
\psi_i
+
\xi_i
$$

其中 $\xi_i$ 汇集了参考背景经验近似误差、残余高阶交互误差以及分支响应到目标答案证据分数之间的局部近似误差。差分操作的作用是扣除共享背景响应，从而降低 $\xi_i$ 的方差，而不是直接假设 $\xi_i=0$。

### 假设 2. 差分噪声的次高斯性

给定输入 $(Q,V)$，假设 $\xi_i$ 为零均值次高斯噪声，并存在方差代理参数 $\sigma^2$，使得任意实数 $u$ 满足

$$
\mathbb{E}
\big[
\exp(u\xi_i)
\big]
\leq
\exp
(
\dfrac{\sigma^2u^2}{2}
)
$$

进一步，假设不同 token 的噪声在条件于输入后近似独立，或至少满足下面成对差分的集中界：

$$
\mathbb{P}
(
\xi_j-\xi_i
\geq
t
)
\leq
2\exp
(
-
\dfrac{t^2}{8\sigma^2}
)
$$

令 $A^\star$ 为一阶贡献意义下的理想 top-$k$ 集合，$B^\star=\mathcal{N}\setminus A^\star$。定义 top-$k$ 信号间隔为

$$
\gamma
=
\min_{i\in A^\star,\ j\in B^\star}
(
\psi_i-\psi_j
)
>
0
$$

### 定理 2. 含噪差分分数的 top-k 恢复概率

在假设 2 下，由差分分数 $\Delta_i$ 选出的 top-$k$ 集合 $A_\Delta$ 满足

$$
\mathbb{P}
(
A_\Delta=A^\star
)
\geq
1
-
2k(n-k)
\exp
(
-
\dfrac{\gamma^2}{8\sigma^2}
)
$$

### 证明

若 $A_\Delta\neq A^\star$，则至少存在一对 $i\in A^\star$ 和 $j\in B^\star$，使得非理想 token $j$ 的差分分数不低于理想 token $i$：

$$
\Delta_j
\geq
\Delta_i
$$

由 $\Delta_i=\psi_i+\xi_i$ 可得

$$
\xi_j-\xi_i
\geq
\psi_i-\psi_j
\geq
\gamma
$$

因此，利用成对集中界和并合界，有

$$
\mathbb{P}
(
A_\Delta\neq A^\star
)
\leq
\sum_{i\in A^\star}
\sum_{j\in B^\star}
\mathbb{P}
(
\xi_j-\xi_i
\geq
\gamma
)
\leq
2k(n-k)
\exp
(
-
\dfrac{\gamma^2}{8\sigma^2}
)
$$

取补事件即得结论。证毕。

将定理 2 与定理 1 结合可得：以至少

$$
1
-
2k(n-k)
\exp
(
-
\dfrac{\gamma^2}{8\sigma^2}
)
$$

的概率，有

$$
\mathcal{L}_{\mathrm{prune}}(A_\Delta)
\leq
\mathcal{L}_{\mathrm{prune}}(A_{\mathrm{hard}}^\star)
+
B(n-k)
$$

再结合第 7 节的结构化光滑性界，得到

$$
\mathcal{L}_{\mathrm{prune}}(A_\Delta)
\leq
\mathcal{L}_{\mathrm{prune}}(A_{\mathrm{hard}}^\star)
+
\mathcal{O}
\big(
(n-k)
L
\Lambda^L
\|V\|_{\infty}
\big)
$$

该结论的意义是：差分分数的优势不来自直接假设它等于真实贡献，而来自它降低噪声尺度 $\sigma$。当目标贡献间隔 $\gamma$ 较大，且差分操作有效压低背景噪声时，恢复理想 top-$k$ 的概率会指数级提高。

---

## 9. 实验验证方案

理论分析给出了四个需要实证检验的关键环节：一是一阶贡献是否能够解释真实物理剪枝损失；二是二阶残差是否随剪枝率和模型深度呈现可控增长；三是差分分数是否降低相对于一阶贡献的噪声；四是这种排序优势是否转化为真实剪枝性能。

### 9.1 一阶贡献对齐实验

对每个样本和每个视觉 token，计算可测的 LOO 贡献：

$$
\psi_i^{\mathrm{LOO}}
=
g(\mathbb{1})
-
g(\mathbb{1}_{\setminus i})
=
F(Q,V)
-
F(Q,V_{\mathcal{N}\setminus\{i\}})
$$

该指标作为一阶贡献 $\psi_i$ 的有限差分近似。比较随机分数、注意力权重、原始响应分数 $\Omega_i$、梯度分数、question-token 分支差分分数 $\Delta_i^q$、token-token 分支差分分数 $\Delta_i^v$ 和双分支融合分数 $\Delta_i$ 与 $\psi_i^{\mathrm{LOO}}$ 的排序一致性。评价指标包括 Spearman 相关系数、Kendall 秩相关系数、top-$k$ 重合率、成对排序错误率和保留贡献排序差 $\mathcal{D}_{\mathrm{rank}}$。

### 9.2 反事实背景近似实验

该实验验证经验参考平均是否能够稳定近似理想反事实背景。对每个目标 token，比较原始响应 $\Omega_i$、经验背景响应 $R_i^{\mathrm{ref}}$ 和差分响应 $\Delta_i$ 与 $\psi_i^{\mathrm{LOO}}$ 的相关性：

$$
R_i^{\mathrm{ref}}
=
\dfrac{1}{n-1}
\sum_{j\neq i}
Z_j
$$

若原始响应包含较强共享背景，则 $\Omega_i$ 与 $R_i^{\mathrm{ref}}$ 的相关性较高；若差分有效，则 $\Delta_i$ 与 $\psi_i^{\mathrm{LOO}}$ 的排序相关性应高于 $\Omega_i$。

### 9.3 二阶残差与光滑性实验

随机采样多个保留集合 $A$，计算真实物理剪枝损失和一阶加和之间的残差：

$$
R_{\mathrm{gap}}(A)
=
\mathcal{L}_{\mathrm{prune}}(A)
-
\sum_{i\notin A}
\psi_i^{\mathrm{LOO}}
$$

在不同保留比例 $90\%,75\%,50\%,25\%,10\%$ 下报告 $|R_{\mathrm{gap}}(A)|$ 的均值、中位数和 95% 分位数，并检验其是否随 $n-k$ 增大而增长。若条件允许，可在不同层数或不同规模模型上重复该实验，以验证第 7 节关于深度 $L$ 的结构化解释。

### 9.4 噪声尺度与 top-k 恢复实验

令经验噪声为

$$
\widehat{\xi}_i
=
\Delta_i
-
\psi_i^{\mathrm{LOO}}
$$

统计 $\widehat{\xi}_i$ 的方差、尾部分布和次高斯拟合程度，并估计 top-$k$ 间隔 $\gamma$。随后比较理论概率项

$$
2k(n-k)
\exp
(
-
\dfrac{\gamma^2}{8\sigma^2}
)
$$

与实际 top-$k$ 恢复率之间的关系。若差分操作有效，应观察到 $\sigma$ 相比原始响应分数的噪声尺度明显降低。

### 9.5 Top-k 剪枝损失差实验

根据 $\psi_i^{\mathrm{LOO}}$ 构造近似 oracle 集合

$$
A^\star_{\mathrm{LOO}}
=
\operatorname*{arg\,max}_{|A|=k}
\sum_{i\in A}
\psi_i^{\mathrm{LOO}}
$$

然后用不同评分函数得到实际集合 $A_s$，对每个集合执行真实前向传播，计算

$$
\mathrm{Gap}_{\mathrm{prune}}(A_s)
=
\mathcal{L}_{\mathrm{prune}}(A_s)
-
\mathcal{L}_{\mathrm{prune}}(A^\star_{\mathrm{LOO}})
$$

报告平均损失差、中位数损失差、95% 分位数、差分分数胜率和 top-$k$ 重合率。

### 9.6 真实剪枝性能实验

在 VQAv2、GQA、TextVQA、ScienceQA、POPE、MME 或 MMBench 等数据集上验证端到端效果。模型可包括 LLaVA 系列、InstructBLIP、Qwen-VL 和 InternVL 等。主要指标包括准确率、答案一致性、幻觉率、FLOPs、延迟、显存占用和吞吐量。

---

## 10. 理论与实验的对应关系

本文的理论链条为：反事实差分降低背景噪声，噪声降低提升 top-$k$ 恢复概率，top-$k$ 恢复概率提升降低排序差，排序差降低进一步控制真实剪枝损失。

其中，第 5 节将多 token 联合删除的非线性误差从经验假设改写为由二阶光滑性推出的 Taylor 残差界；第 6 节证明排序差如何进入真实物理剪枝损失上界；第 7 节将光滑常数与 Transformer 深度和层间放大因子联系起来；第 8 节将差分分数建模为含噪贡献观测，并给出 top-$k$ 精确恢复的概率保证。

实验部分与上述理论一一对应：一阶贡献对齐实验检验 $\psi_i^{\mathrm{LOO}}$ 是否能作为 $\psi_i$ 的经验锚点；二阶残差实验检验 $B(n-k)$ 型增长趋势；噪声尺度实验检验差分操作是否降低 $\sigma$；top-$k$ 剪枝损失差实验检验 $\mathcal{D}_{\mathrm{rank}}$ 是否真实反映物理剪枝损失；端到端实验验证理论收益是否转化为实际性能。

---

## 11. 论文表述摘要

本文将视觉 token 剪枝表述为物理删除 tokens 后目标答案证据分数下降的控制问题。首先，本文根据 token 级响应依赖关系，将视觉 token 贡献拆解为 question-token 分支和 token-token 分支，并以反事实替换 $do(T_i=t)$ 形式化目标位置 token 的响应变化。为了构造背景响应，本文先在视觉数据流形上定义理想反事实期望，再用当前图像内其余 tokens 的完整经验平均进行可计算近似。

其次，本文引入概率松弛空间，将离散保留集合表示为保留概率向量，并在该空间中分析期望证据函数 $g(m)$。在 $B$-smooth 条件下，多 token 联合删除的非线性残差由二阶 Taylor 项控制，满足 $|R_{\mathrm{gap}}(A)|\leq B(n-k)/2$。因此，真实物理剪枝损失可由一阶贡献排序差和光滑残差共同上界，而不再依赖一个未解释的强残差假设。

进一步地，本文将差分分数视为一阶贡献的含噪观测 $\Delta_i=\psi_i+\xi_i$，并在次高斯噪声条件下证明其精确恢复理想 top-$k$ 集合的概率下界。该结果说明，反事实差分的理论作用不是直接假设分数等于真实贡献，而是通过扣除共享背景项降低噪声尺度 $\sigma$，从而提高 top-$k$ 恢复概率。最后，本文将光滑常数 $B$ 与 Transformer 深度 $L$、层间放大因子 $\Lambda$ 和视觉 token 范数联系起来，得到结构化误差解释：联合剪枝误差随被删除 token 数量增加，并可能随模型深度累积。这为深层视觉语言模型中的反事实视觉 token 剪枝提供了更严格的理论支撑。
