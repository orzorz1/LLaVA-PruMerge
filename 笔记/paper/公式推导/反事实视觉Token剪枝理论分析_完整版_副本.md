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

本文将目标答案证据分数定义为 logit margin（目标答案分数 − 其他答案总体分数）：

$$
F(Q,V)
=
z_\theta(a^\star\mid Q,V)
-
\log
\sum_{a\neq a^\star}
\exp z_\theta(a\mid Q,V)
$$

该分数刻画视觉输入 $V$ 对目标答案 token $a^\star$ 的支持强度。

对于多 token 答案，上述分析可以逐解码步应用。若答案序列为 $a_{1:T}^\star$，可定义序列级证据分数为各步证据分数之和：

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

表示按照原始视觉 token 顺序保留索引集合 $A$ 中 tokens 得到的子序列，定义真实物理剪枝损失为：

$$
\mathcal{L}_{\mathrm{prune}}(A)
=
\mathcal{L}_{\mathrm{hard}}(A)
=
F(Q,V)-F(Q,V_A)
$$

该定义对应真实物理删除剪枝：不在 $A$ 中的 tokens 被直接删除，因此 Transformer 的序列长度和 attention softmax 范围都会改变。

为了构造一个能够准确排序出对目标答案更重要的视觉 tokens 的评分函数，同时避免纯离散空间中由于多 token 联合物理删除所带来的极其复杂的非线性重归一化与耦合干扰，本文引入概率松弛视角，在平滑的期望空间中建立完整的剪枝理论界限。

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

其中 $\Delta_i^q$ 表示目标 token 与问题 $Q$ 之间的问题相关贡献，$\Delta_i^v$ 表示目标 token 相对于其余视觉 tokens $V_{-i}$ 的结构支持贡献，$\lambda\geq 0$ 控制结构分支权重，为超参数。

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

图中边 $Q \to v_i$和 $V_{-i} \to v_i$表示问题和其余视觉 tokens 对目标 token 的影响。

图中上半部分是 question-token 分支，刻画问题 $Q$ 与目标视觉 token $v_i$ 对问题相关响应 $S_i$ 的共同影响；下半部分是 token-token 分支，刻画其余视觉 tokens $V_{-i}$ 与目标 token $v_i$ 对结构相关响应 $C_i$ 的共同影响。两个分支形式相同，因此理论推导只需展开 question-token 分支；token-token 分支可由相同方式得到。

---

## 3. Question-Token 分支的反事实定义

question-token 子图为

```mermaid
flowchart LR
    Q["Q<br/>问题"] --> Vi["v_i<br/>目标视觉 token"]
    Q --> S["S_i<br/>问题相关响应"]
    Vi --> S
    S --> Dq["Delta_i^q = S_i - S_i^cf"]
```

对目标 token $v_i$，固定问题和其余视觉 tokens，记为上下文：

$$
X_i=(Q,V_{-i})
$$

令 $S_i(X_i,t)$ 表示在固定上下文 $X_i$ 下，将目标位置设为 token $t$ 后得到的问题相关响应：

$$
S_i=S_i(X_i,v_i)
$$

为构造参考背景，本文使用除目标 token 外的所有视觉 tokens 构成有限参考集合：

$$
\mathcal{R}_i=\mathcal{N}\setminus\{i\}
$$

question-token 分支的参考背景响应定义为该有限集合上的精确平均：

$$
S_i^{\mathrm{cf}}
=
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
S_i(X_i,v_j)
$$

question-token 分支的差分贡献定义为：

$$
\Delta_i^q=S_i-S_i^{\mathrm{cf}}
$$

为解释该差分为何能够削弱共享背景响应，我们采用如下加性分解假设。具体而言，问题相关响应可以分解为三部分：上下文共享背景、token 特异性贡献以及残差项：

$$
S_i(X_i,t)=B_i^q(X_i)+G_i^q(X_i,t)+r_i^q(X_i,t)
$$

其中，$B_i^q(X_i)$ 表示只由固定上下文 $X_i$ 决定的共享背景响应，它与目标位置被替换成哪个 token 无关；$G_i^q(X_i,t)$ 表示 token $t$ 在当前上下文下带来的问题相关增量贡献；$r_i^q(X_i,t)$ 表示未被前两项解释的残差项，包括高阶交互、噪声或近似误差。

将该分解代入差分公式，可以得到：

$$
\Delta_i^q
=
G_i^q(X_i,v_i)
-
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
G_i^q(X_i,v_j)
+
\rho_i^q
$$

其中，残差差分项为：

$$
\rho_i^q
=
r_i^q(X_i,v_i)
-
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
r_i^q(X_i,v_j)
$$

可以看到，由于 $B_i^q(X_i)$ 只依赖固定上下文，而不依赖具体 token，因此它在事实响应和参考背景响应中相同，并会在差分过程中被抵消。于是，$\Delta_i^q$ 主要刻画目标 token $v_i$ 相对于参考背景的额外问题相关响应。

token-token 分支采用相同思想。将问题相关响应替换为视觉结构响应 $C_i$，得到结构差分贡献：

$$
\Delta_i^v
=
C_i(X_i,v_i)
-
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
C_i(X_i,v_j)
$$

最终，第 $i$ 个视觉 token 的综合差分贡献分数为：

$$
\Delta_i=\Delta_i^q+\lambda\Delta_i^v
$$

---

## 4. Token 贡献的干预式建模

为刻画目标 token 在固定上下文中的增量作用，我们从干预视角对其贡献进行形式化建模。对目标位置 $i$，令 $T_i$ 表示该位置的 token 取值，并固定问题 $Q$ 与其余视觉 tokens $V_{-i}$，记为上下文：

$$
X_i=(Q,V_{-i})
$$

令 $Y_i^m(t)$ 表示在固定上下文 $X_i$ 下，将目标位置设为 token $t$ 时，第 $m$ 个分支得到的潜在响应，其中 $m\in\{q,v\}$。这里 $m=q$ 对应 question-token 分支，$m=v$ 对应 token-token 分支。该干预可记为：

$$
do(T_i=t)
$$

需要注意的是，这里的干预并不改变问题和其余视觉 tokens，而只改变目标位置的 token 状态。因此，它刻画的是同一上下文下不同 token 取值所引起的响应差异。

在固定上下文下，分支响应可写为：

$$
Y_i^m(t)=B_i^m(X_i)+G_i^m(X_i,t)+r_i^m(X_i,t)
$$

其中，$B_i^m(X_i)$ 表示仅由固定上下文决定的共享背景响应，因而在事实状态和参考状态中保持一致；$G_i^m(X_i,t)$ 表示目标位置取值为 $t$ 时带来的 token 特异性增量响应；$r_i^m(X_i,t)$ 表示未被前两项解释的残余响应，包括高阶交互、噪声或近似误差。

理想情况下，第 $m$ 个分支的背景扣除贡献可以定义为目标 token 的特异性增量响应与参考集合平均增量响应之间的差异：

$$
\phi_i^m
=
G_i^m(X_i,v_i)
-
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
G_i^m(X_i,v_j)
$$

对应的分支差分响应定义为：

$$
D_i^m
=
Y_i^m(v_i)
-
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
Y_i^m(v_j)
$$

将响应分解代入上式可得：

$$
D_i^m=\phi_i^m+
\rho_i^m
$$

其中，残余项为：

$$
\rho_i^m
=
r_i^m(X_i,v_i)
-
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
r_i^m(X_i,v_j)
$$

上述关系说明，差分响应会抵消只依赖固定上下文的共享背景项 $B_i^m(X_i)$，从而突出目标 token 相对于参考状态的增量贡献；未能被该分解解释的部分则体现为残余误差 $\rho_i^m$。

在实际实现中，为避免对每个 token 显式执行干预并重复前向计算，我们使用其余视觉 tokens 的平均响应作为参考基线，对上述干预式差分进行低成本近似。

---

## 5. 物理剪枝的概率松弛与独立期望贡献

为了分析多个视觉 tokens 同时被物理删除时的联合影响，并规避纯离散空间中由于联合耦合效应导致的严重非线性突变，本文引入概率松弛（Probabilistic Relaxation）视角，将确定性的离散保留集合转化为独立的 0/1 保留随机变量。

设视觉 token 的索引集合为 $\mathcal{N}=\{1,\ldots,n\}$。引入保留概率向量 $m \in [0, 1]^n$，其中 $m_i$ 表示第 $i$ 个 token 被保留的概率。在推理阶段，第 $i$ 个 token 的实际物理保留状态可建模为随机变量 $z_i$，其中 $z_i=1$ 表示保留，$z_i=0$ 表示删除，并满足 $z_i \sim \mathrm{Bernoulli}(m_i)$，即以概率 $m_i$ 取 $1$。由此，定义在概率向量 $m$ 下的**期望证据函数（Expected Evidence Function）**为：

$$
g(m) = \mathbb{E}_{z \sim m}[F(Q, z \odot V)]
$$

其中 $z \odot V$ 表示基于采样的布尔掩码 $z$ 对视觉输入序列进行物理截断。当不进行任何剪枝时，对应全 $1$ 概率向量 $\mathbf{1} \in \mathbb{R}^n$（即所有 token 的保留概率均为 $1$），其确定的证据分数为 $g(\mathbf{1}) = F(Q, V)$。

对于任意指定的确定性保留预算为 $k$ 的集合 $A \subseteq \mathcal{N}$，其物理剪枝等价于将概率向量退化为确定的指示向量 $m_A \in \{0,1\}^n$。此时，真实的物理剪枝损失定义为：

$$
\mathcal{L}_{\mathrm{prune}}(A) = g(\mathbf{1}) - g(m_A)
$$

在完全理想的假设下，若各个 token 对网络输出的贡献是绝对独立的（即不存在非线性联合特征耦合），那么联合删除多 token 的期望损失应当等于它们各自被删除时损失的线性叠加。为此，本文定义第 $i$ 个 token 的**独立期望贡献（Independent Expected Contribution）**为：

$$
\psi_i^{\mathrm{ind}} = g(\mathbf{1}) - g(\mathbf{1}_{\setminus i})
$$

其中 $\mathbf{1}_{\setminus i}$ 表示仅将第 $i$ 个 token 的保留概率设为 $0$。在形式上，由于单独将一个位置的保留概率设为 $0$ 在确定性执行时完全等同于单点物理删除，因此 $\psi_i^{\mathrm{ind}}$ 在数值上精确对应于 Leave-One-Out (LOO) 单点物理删除效应。

基于此独立性假设，多 token 联合剪枝损失可近似为被剪除 token 的独立期望贡献之和：

$$
\mathcal{L}_{\mathrm{prune}}(A) \approx \sum_{i\notin A} \psi_i^{\mathrm{ind}}
$$

然而，在深层多模态 Transformer 等高度非线性的模型中，由于注意力机制的动态重归一化以及前馈网络的非线性激活，使得“非线性函数的期望通常不等于期望的函数”（即存在 Jensen 偏差），且 tokens 在数据流形上具有复杂的协同或冗余关系。因此，独立概率事件的线性加和无法完美等价于真实的非线性联合删除。为此，定义概率独立性残差（期望非线性偏差）为：

$$
R_{\mathrm{gap}}(A)
=
\mathcal{L}_{\mathrm{prune}}(A)
-
\sum_{i\notin A} \psi_i^{\mathrm{ind}}
$$

### 假设 1. 期望贡献的非线性偏差界

我们假设多模态模型在给定的视觉上下文中，尽管存在特征层面的重叠与耦合，但其在输出端的非线性期望偏差是受限的。因此，对于所有预算为 $k$ 的离散保留集合 $A$，存在一个由模型网络结构与局部注意力稀疏度决定的常数界限 $\varepsilon_{\mathrm{gap}}$，使得独立性残差满足：

$$
\left| R_{\mathrm{gap}}(A) \right| \leq \varepsilon_{\mathrm{gap}}
$$

等价地，有：

$$
\left|
\mathcal{L}_{\mathrm{prune}}(A)
-
\sum_{i\notin A} \psi_i^{\mathrm{ind}}
\right|
\leq
\varepsilon_{\mathrm{gap}}
$$

该假设将物理删除中复杂的强结构交互解释为了概率空间中的非线性期望偏差。在此框架下，若某轻量级评分函数能够较好地拟合并排序独立期望贡献 $\psi_i^{\mathrm{ind}}$，那么由该分数执行离散 top-$k$ 截断选出的保留集合，其真实的联合剪枝损失将受到上述概率偏差界的保护。

---

## 6. 从排序差异到剪枝损失差界

基于概率松弛视角，本节进一步分析：当实际使用的双分支差分分数 $s_i$（即 $\Delta_i$）与独立期望贡献 $\psi_i^{\mathrm{ind}}$ 的排序不完全一致时，由该分数执行 top-$k$ 截断所得到的实际物理保留集合，会带来多大的剪枝损失惩罚。

首先，定义在独立期望贡献意义下，理论最优的离散保留集合：

$$
A^\star = \arg\max_{|A|=k} \sum_{i \in A} \psi_i^{\mathrm{ind}}
$$

$A^\star$ 表示在假设 token 相互独立的前提下，最应被保留的集合。给定任意实际的 token 评分函数 $s_i$，定义由该分数截断选出的实际 top-$k$ 集合为：

$$
A_s = \arg\max_{|A|=k} \sum_{i \in A} s_i
$$

定义实际分数 $s_i$ 相对于独立期望目标的**保留贡献排序差（Rank Difference）**为：

$$
\mathcal{D}_{\mathrm{rank}}(s)
=
\sum_{i \in A^\star} \psi_i^{\mathrm{ind}}
-
\sum_{i \in A_s} \psi_i^{\mathrm{ind}}
$$

由于 $A^\star$ 是最大化独立期望贡献总和的最优集合，因此必定有 $\mathcal{D}_{\mathrm{rank}}(s) \geq 0$。

### 定理 1. Top-k 排序差到真实剪枝损失差界

若独立期望贡献的非线性偏差满足假设 1，则对任意评分函数 $s_i$，其离散截断后的真实物理剪枝损失满足：

$$
\mathcal{L}_{\mathrm{prune}}(A_s)
\leq
\mathcal{L}_{\mathrm{prune}}(A^\star)
+
\mathcal{D}_{\mathrm{rank}}(s)
+
2\varepsilon_{\mathrm{gap}}
$$

进一步，令真实非线性物理剪枝空间中绝对最优的离散保留集合为：

$$
A_{\mathrm{hard}}^\star
=
\arg\min_{|A|=k}
\mathcal{L}_{\mathrm{prune}}(A)
$$

则有：

$$
\mathcal{L}_{\mathrm{prune}}(A_s)
\leq
\mathcal{L}_{\mathrm{prune}}(A_{\mathrm{hard}}^\star)
+
\mathcal{D}_{\mathrm{rank}}(s)
+
2\varepsilon_{\mathrm{gap}}
$$

该定理表明，实际评分函数无需在数值上绝对拟合期望贡献或复杂的非线性物理下降值，只需其选出的 top-$k$ 集合在独立期望贡献累加值上逼近 $A^\star$，即排序差 $\mathcal{D}_{\mathrm{rank}}(s)$ 足够小，真实的联合物理剪枝损失就能逼近理论全局最优。Tokens 之间的耦合与非线性代偿代价，被稳妥地隔离在常数惩罚项 $2\varepsilon_{\mathrm{gap}}$ 中。

### 证明过程

由假设 1 的非线性偏差界，对任意离散保留集合 $A$ 有其损失上界：

$$
\mathcal{L}_{\mathrm{prune}}(A)
\leq
\sum_{i\notin A} \psi_i^{\mathrm{ind}}
+
\varepsilon_{\mathrm{gap}}
$$

以及其损失下界：

$$
\mathcal{L}_{\mathrm{prune}}(A)
\geq
\sum_{i\notin A} \psi_i^{\mathrm{ind}}
-
\varepsilon_{\mathrm{gap}}
$$

将上述上界应用于实际截断集合 $A_s$，将下界应用于独立期望最优集合 $A^\star$，两式相减得到：

$$
\mathcal{L}_{\mathrm{prune}}(A_s)
-
\mathcal{L}_{\mathrm{prune}}(A^\star)
\leq
\sum_{i\notin A_s} \psi_i^{\mathrm{ind}}
-
\sum_{i\notin A^\star} \psi_i^{\mathrm{ind}}
+
2\varepsilon_{\mathrm{gap}}
$$

由于在给定输入下，所有 $n$ 个视觉 tokens 的独立期望贡献总和是一个固定的全集常数，因此补集贡献之差严格等于原集贡献之差的相反数：

$$
\sum_{i\notin A_s} \psi_i^{\mathrm{ind}}
-
\sum_{i\notin A^\star} \psi_i^{\mathrm{ind}}
=
\sum_{i\in A^\star} \psi_i^{\mathrm{ind}}
-
\sum_{i\in A_s} \psi_i^{\mathrm{ind}}
=
\mathcal{D}_{\mathrm{rank}}(s)
$$

将此关系代入上式即得第一部分结论：

$$
\mathcal{L}_{\mathrm{prune}}(A_s)
\leq
\mathcal{L}_{\mathrm{prune}}(A^\star)
+
\mathcal{D}_{\mathrm{rank}}(s)
+
2\varepsilon_{\mathrm{gap}}
$$

下面证明相对于真实物理最优集合 $A_{\mathrm{hard}}^\star$ 的界。由 $A^\star$ 的定义可知，它是使得未保留 tokens 的独立贡献总和最小化的集合。因此，对于真实物理空间中的绝对最优集合 $A_{\mathrm{hard}}^\star$，必有：

$$
\sum_{i\notin A^\star} \psi_i^{\mathrm{ind}}
\leq
\sum_{i\notin A_{\mathrm{hard}}^\star} \psi_i^{\mathrm{ind}}
$$

由排序差的定义和补集恒等式可得：

$$
\sum_{i\notin A_s} \psi_i^{\mathrm{ind}}
=
\sum_{i\notin A^\star} \psi_i^{\mathrm{ind}}
+
\mathcal{D}_{\mathrm{rank}}(s)
\leq
\sum_{i\notin A_{\mathrm{hard}}^\star} \psi_i^{\mathrm{ind}}
+
\mathcal{D}_{\mathrm{rank}}(s)
$$

将假设 1 的上界应用于 $A_s$，并将假设 1 的下界应用于 $A_{\mathrm{hard}}^\star$，得到：

$$
\mathcal{L}_{\mathrm{prune}}(A_s)
\leq
\sum_{i\notin A_s} \psi_i^{\mathrm{ind}}
+
\varepsilon_{\mathrm{gap}}
\leq
\sum_{i\notin A_{\mathrm{hard}}^\star} \psi_i^{\mathrm{ind}}
+
\mathcal{D}_{\mathrm{rank}}(s)
+
\varepsilon_{\mathrm{gap}}
\leq
\mathcal{L}_{\mathrm{prune}}(A_{\mathrm{hard}}^\star)
+
\mathcal{D}_{\mathrm{rank}}(s)
+
2\varepsilon_{\mathrm{gap}}
$$

证明完毕。 $\blacksquare$

---

## 7. 分支响应对齐与背景偏差消除

为了将前面定义的双分支差分分数 $\Delta_i$ 与剪枝损失差界连接起来，本文进一步分析分支响应分数与理想独立期望贡献之间的关系。这里的核心并不是要求 $\Delta_i$ 在数值上等于 $\psi_i^{\mathrm{ind}}$，而是要求 $\Delta_i$ 在排序上能够更稳定地保留独立期望贡献较大的 tokens。

首先，定义聚合分支响应：

$$
Z_i(t)=S_i(X_i,t)+\lambda C_i(X_i,t)
$$

其中，$S_i(X_i,t)$ 表示 question-token 分支响应，$C_i(X_i,t)$ 表示 token-token 分支响应，$\lambda$ 用于平衡两个分支的重要性。对应的原始聚合响应分数定义为：

$$
\Omega_i=Z_i(v_i)
$$

对于目标 token $v_i$，使用除目标 token 外的所有视觉 tokens 构造有限参考集合：

$$
\mathcal{R}_i=\mathcal{N}\setminus\{i\}
$$

聚合分支的参考响应定义为：

$$
R_i^{\mathrm{ref}}
=
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
Z_i(v_j)
$$

由于参考集合有限，本文直接对所有参考 tokens 进行精确平均。聚合分支的差分分数定义为：

$$
\Delta_i
=
\Omega_i
-
R_i^{\mathrm{ref}}
$$

为解释差分分数为何能够削弱共享背景偏差，假设聚合分支响应满足如下加性分解：

$$
Z_i(t)=B_i(X_i)+G_i(X_i,t)+r_i(X_i,t)
$$

其中，$B_i(X_i)$ 表示仅由固定上下文 $X_i$ 决定的共享背景响应，它与目标位置具体取值无关；$G_i(X_i,t)$ 表示 token $t$ 在当前上下文下带来的特异性增量响应；$r_i(X_i,t)$ 表示未被前两项解释的残余响应，包括高阶交互、噪声或近似误差。

定义理想背景扣除增量：

$$
\phi_i
=
G_i(X_i,v_i)
-
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
G_i(X_i,v_j)
$$

定义差分后的残余项：

$$
\rho_i
=
r_i(X_i,v_i)
-
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
r_i(X_i,v_j)
$$

同时，定义原始响应中未被扣除的背景扰动项：

$$
\eta_i
=
B_i(X_i)
+
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
G_i(X_i,v_j)
+
r_i(X_i,v_i)
$$

### 假设 2. 分支响应与独立期望贡献的排序对齐性

令 $\psi_i^{\mathrm{ind}}$ 表示概率松弛场景下第 $i$ 个视觉 token 的理想独立期望贡献，令 $\phi_i$ 表示聚合分支响应中的理想背景扣除增量。本文不要求 $\phi_i$ 与 $\psi_i^{\mathrm{ind}}$ 在数值上一致，而是假设二者在排序上具有有界偏差：存在常数 $c>0$ 和 $\varepsilon_{\mathrm{align}}\geq 0$，使得对任意两个视觉 tokens $i,j$，有：

$$
\phi_i-\phi_j
\geq
c\left(
\psi_i^{\mathrm{ind}}
-
\psi_j^{\mathrm{ind}}\right)
-
\varepsilon_{\mathrm{align}}
$$

该假设表示：若 token $i$ 的独立期望贡献显著大于 token $j$，则其理想背景扣除增量 $\phi_i$ 也应相应大于 $\phi_j$，允许存在不超过 $\varepsilon_{\mathrm{align}}$ 的排序扰动。

### 定理 2. 差分分数消除共享背景扰动

在上述分解下，差分分数与原始响应分数分别满足：

$$
\Delta_i=\phi_i+\rho_i
$$

以及：

$$
\Omega_i=\phi_i+\eta_i
$$

进一步，在假设 2 下，对任意两个视觉 tokens $i,j$，有：

$$
\Delta_i-\Delta_j
\geq
c\left(
\psi_i^{\mathrm{ind}}
-
\psi_j^{\mathrm{ind}}\right)
-
\varepsilon_{\mathrm{align}}
-
\left|
\rho_i-\rho_j\right|
$$

而原始响应分数满足：

$$
\Omega_i-\Omega_j
\geq
c\left(
\psi_i^{\mathrm{ind}}
-
\psi_j^{\mathrm{ind}}\right)
-
\varepsilon_{\mathrm{align}}
-
\left|
\eta_i-\eta_j\right|
$$

因此，差分分数的排序扰动由残余差分项 $\rho_i$ 控制；原始响应分数的排序扰动则由未扣除背景扰动 $\eta_i$ 控制。差分操作的作用是把原始响应中的共享背景项 $B_i(X_i)$ 及参考平均响应项从排序信号中扣除。

### 证明

将加性分解代入差分分数：

$$
\Delta_i
=
B_i(X_i)
+
G_i(X_i,v_i)
+
r_i(X_i,v_i)
-
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
\left[
B_i(X_i)
+
G_i(X_i,v_j)
+
r_i(X_i,v_j)

\right]
$$

由于 $B_i(X_i)$ 只依赖固定上下文，在事实响应和参考响应中相同，因此差分后相消。于是：

$$
\Delta_i
=
G_i(X_i,v_i)
-
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
G_i(X_i,v_j)
+
\rho_i
=
\phi_i+\rho_i
$$

另一方面，原始响应分数为：

$$
\Omega_i
=
B_i(X_i)
+
G_i(X_i,v_i)
+
r_i(X_i,v_i)
$$

由 $\phi_i$ 的定义可得：

$$
G_i(X_i,v_i)
=
\phi_i
+
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
G_i(X_i,v_j)
$$

代入 $\Omega_i$，得到：

$$
\Omega_i
=
\phi_i
+
B_i(X_i)
+
\frac{1}{|\mathcal{R}_i|}
\sum_{j\in\mathcal{R}_i}
G_i(X_i,v_j)
+
r_i(X_i,v_i)
=
\phi_i+\eta_i
$$

对任意 $i,j$，由假设 2 有：

$$
\phi_i-\phi_j
\geq
c\left(
\psi_i^{\mathrm{ind}}
-
\psi_j^{\mathrm{ind}}\right)
-
\varepsilon_{\mathrm{align}}
$$

因此：

$$
\Delta_i-\Delta_j
=
\phi_i-\phi_j
+
\rho_i-\rho_j
\geq
c\left(
\psi_i^{\mathrm{ind}}
-
\psi_j^{\mathrm{ind}}\right)
-
\varepsilon_{\mathrm{align}}
-
\left|
\rho_i-\rho_j\right|
$$

同样地：

$$
\Omega_i-\Omega_j
=
\phi_i-\phi_j
+
\eta_i-\eta_j
\geq
c\left(
\psi_i^{\mathrm{ind}}
-
\psi_j^{\mathrm{ind}}\right)
-
\varepsilon_{\mathrm{align}}
-
\left|
\eta_i-\eta_j\right|
$$

证毕。

---

## 8. Top-k 选择一致性条件

前面的结果说明，剪枝性能由评分函数选出的集合在独立期望贡献上的排序差决定。本节进一步给出一个更强的条件：当成对排序扰动小于理想 top-$k$ 间隔时，评分函数可以精确恢复独立期望贡献意义下的理想 top-$k$ 保留集合。

令 $A^\star$ 表示独立期望贡献意义下的理想 top-$k$ 保留集合：

$$
A^\star=\arg\max_{|A|=k}\sum_{i\in A}\psi_i^{\mathrm{ind}}
$$

并令非理想 top-$k$ token 集合为：

$$
B^\star=\mathcal{N}\setminus A^\star
$$

假设理想 top-$k$ 集合唯一，即第 $k$ 个理想保留 token 与第 $k+1$ 个 token 之间存在正贡献间隔。定义理想 top-$k$ 贡献间隔为：

$$
\gamma
=
\min_{i\in A^\star,\ j\in B^\star}
\left(
\psi_i^{\mathrm{ind}}
-
\psi_j^{\mathrm{ind}}
\right)
>
0
$$

令 $A_\Delta$ 表示由差分分数 $\Delta_i$ 选出的 top-$k$ 保留集合，令 $A_\Omega$ 表示由原始响应分数 $\Omega_i$ 选出的 top-$k$ 保留集合。根据定理 2，定义差分分数的 top-$k$ 边界排序扰动为：

$$
\delta_\Delta
=
\varepsilon_{\mathrm{align}}
+
\max_{i\in A^\star,\ j\in B^\star}
\left|
\rho_i-\rho_j\right|
$$

定义原始响应分数的 top-$k$ 边界排序扰动为：

$$
\delta_\Omega
=
\varepsilon_{\mathrm{align}}
+
\max_{i\in A^\star,\ j\in B^\star}
\left|
\eta_i-\eta_j\right|
$$

### 定理 3. 差分分数的 top-k 选择一致性

在假设 2 下，若

$$
\delta_\Delta<c\gamma
$$

则有：

$$
A_\Delta=A^\star
$$

同时，原始响应分数若要保证恢复同一个理想 top-$k$ 集合，需要满足：

$$
\delta_\Omega<c\gamma
$$

因此，当 $\delta_\Delta<\delta_\Omega$ 时，差分分数具有更小的 top-$k$ 边界排序扰动，更容易满足恢复理想 top-$k$ 的充分条件。

进一步，若假设 1 也成立，则其真实物理剪枝损失满足：

$$
\mathcal{L}_{\mathrm{prune}}(A_\Delta)
\leq
\mathcal{L}_{\mathrm{prune}}(A_{\mathrm{hard}}^\star)
+
2\varepsilon_{\mathrm{gap}}
$$

### 证明

对任意 $i\in A^\star$ 和 $j\in B^\star$，由 $\gamma$ 的定义可得：

$$
\psi_i^{\mathrm{ind}}
-
\psi_j^{\mathrm{ind}}
\geq
\gamma
$$

由定理 2 可得：

$$
\Delta_i-\Delta_j
\geq
c\gamma
-
\varepsilon_{\mathrm{align}}
-
\left|
\rho_i-\rho_j\right|
$$

根据 $\delta_\Delta$ 的定义，有：

$$
\Delta_i-\Delta_j
\geq
c\gamma-\delta_\Delta
$$

当 $\delta_\Delta<c\gamma$ 时，对任意 $i\in A^\star$ 和 $j\in B^\star$，均有：

$$
\Delta_i>\Delta_j
$$

因此，所有理想 top-$k$ tokens 的差分分数都严格高于所有非理想 tokens，故由差分分数选出的 top-$k$ 集合满足：

$$
A_\Delta=A^\star
$$

对原始响应分数，由定理 2 可得：

$$
\Omega_i-\Omega_j
\geq
c\gamma
-
\varepsilon_{\mathrm{align}}
-
\left|
\eta_i-\eta_j\right|
\geq
c\gamma-\delta_\Omega
$$

所以，当 $\delta_\Omega<c\gamma$ 时，$A_\Omega=A^\star$。若 $\delta_\Delta<\delta_\Omega$，则差分分数的充分恢复条件比原始响应分数更容易满足。

最后，当 $A_\Delta=A^\star$ 时，有 $\mathcal{D}_{\mathrm{rank}}(\Delta)=0$。将该结论代入定理 1，得到：

$$
\mathcal{L}_{\mathrm{prune}}(A_\Delta)
\leq
\mathcal{L}_{\mathrm{prune}}(A_{\mathrm{hard}}^\star)
+
2\varepsilon_{\mathrm{gap}}
$$

证毕。

---

## 9. 实验验证方案

理论分析给出了三个需要实证检验的关键环节：

第一，独立期望贡献能否有效近似多 token 联合剪枝损失；

第二，差分分数能否比原始响应分数更好地保持理想独立期望贡献排序；

第三，这种排序优势能否转化为真实剪枝性能。

实验部分围绕这三个问题展开。

### 9.1 理想贡献对齐实验

该实验验证差分分数是否比注意力权重、原始响应分数、梯度分数等基线更符合概率松弛场景下的理想 token 贡献排序。对每个样本和每个视觉 token，计算独立期望贡献：

$$
\psi_i^{\mathrm{ind}}
=
g(\mathbf{1})
-
g(\mathbf{1}_{\setminus i})
=
F(Q,V)
-
F(Q,V_{\mathcal{N}\setminus\{i\}})
$$

该指标在数值上完全等同于物理删除第 $i$ 个视觉 token 后目标答案证据分数的下降幅度（LOO 效应），可直接作为理论参照目标。

比较方法包括随机分数、注意力权重、原始响应分数 $\Omega_i$、梯度分数、question-token 分支差分分数 $\Delta_i^q$、token-token 分支差分分数 $\Delta_i^v$ 以及双分支融合差分分数 $\Delta_i=\Delta_i^q+\lambda\Delta_i^v$。评价指标包括 Spearman 相关系数、Kendall-$\tau$、top-$k$ 重合率、成对排序错误率、保留贡献差 $\mathcal{D}_{\mathrm{rank}}$ 以及理想 top-$k$ 恢复率。

### 9.2 共享背景偏差实验

该实验验证原始响应分数中是否存在共享背景偏差，并检验差分操作是否能够降低该偏差。记原始响应分数为 $\Omega_i=Z_i$。使用除其以外所有视觉 tokens 的平均响应构造参考背景响应：

$$
R_i^{\mathrm{ref}}
=
\frac{1}{n-1}
\sum_{j\neq i}
Z_j
$$

差分分数为 $\Delta_i=\Omega_i-R_i^{\mathrm{ref}}$。实验中比较以下相关性：

$$
\mathrm{corr}(\Omega_i,R_i^{\mathrm{ref}})

\mathrm{corr}(\Omega_i,\psi_i^{\mathrm{ind}})

\mathrm{corr}(\Delta_i,\psi_i^{\mathrm{ind}})
$$

若原始响应分数受到共享背景影响，则 $\Omega_i$ 与 $R_i^{\mathrm{ref}}$ 具有较高相关性；如果差分分数有效，则 $\Delta_i$ 与 $\psi_i^{\mathrm{ind}}$ 的相关性应显著高于 $\Omega_i$ 与 $\psi_i^{\mathrm{ind}}$ 的相关性。

### 9.3 期望贡献非线性偏差残差实验

该实验检验假设 1 中的非线性期望偏差残差 $\varepsilon_{\mathrm{gap}}$ 是否可控。随机采样多个保留集合 $A$，计算真实物理剪枝损失 $\mathcal{L}_{\mathrm{prune}}(A)=F(Q,V)-F(Q,V_A)$，对应的独立性残差定义为：

$$
R_{\mathrm{gap}}(A)=\mathcal{L}_{\mathrm{prune}}(A)-\sum_{i\notin A}\psi_i^{\mathrm{ind}}
$$

实验中统计并报告其绝对值 $|R_{\mathrm{gap}}(A)|$ 以及归一化残差 $\frac{|R_{\mathrm{gap}}(A)|}{|\mathcal{L}_{\mathrm{prune}}(A)|+\epsilon}$。建议在保留比例为 $90\%, 75\%, 50\%, 25\%, 10\%$ 时分别统计均值、中位数和 95% 分位数，以实测在高剪枝率和低剪枝率下非线性期望偏差的变化趋势。

### 9.4 Top-k 剪枝损失差实验

该实验直接验证定理 1 的实际意义。首先根据独立期望贡献构造理论最优的 top-$k$ 保留集合 $A^\star = \arg\max_{|A|=k} \sum_{i\in A}\psi_i^{\mathrm{ind}}$。然后用不同评分函数得到实际截断集合 $A_s$，对每个集合执行一次真实前向传播，计算真实剪枝损失差：

$$
\mathrm{Gap}_{\mathrm{prune}}(A_s)
=
\mathcal{L}_{\mathrm{prune}}(A_s)
-
\mathcal{L}_{\mathrm{prune}}(A^\star)
$$

报告平均损失差、中位数损失差、95% 分位损失差、差分分数胜率和理想 top-$k$ 重合率。

### 9.5 删除/插入曲线

该实验验证分数排序是否具有高解释性和剪枝有效性。删除实验按分数从高到低删除 token，观察目标答案证据分数下降。高质量分数在删除高分 token 时，应导致证据分数快速下降。插入实验从空（或较小的基线）集合开始，按分数从高到低加入 token，观察证据分数恢复。高质量分数应使证据分数快速恢复。

### 9.6 参考基线消融实验

该实验检验参考基线构造方式的合理性。主要比较以下参考集合构造方式对分数质量和剪枝性能的影响：
1. 全局其他 tokens 平均（默认）。
2. 局部邻域平均（空间邻域内）。
3. 低问题相关 token 平均。
4. 区域内平均（基于聚类或区域划分）。
5. 均值 token 基线（表征均值输入，不等于响应均值）。

### 9.7 真实剪枝性能实验

该实验验证理论收益是否转化为真实效率和性能收益。数据集包括 VQAv2、GQA、TextVQA、ScienceQA、POPE、MME 或 MMBench；模型包括 LLaVA 系列、InstructBLIP、Qwen-VL、InternVL 等。主要指标包括准确率、答案一致性、幻觉率、FLOPs、延迟、显存占用和吞吐量。

---

## 10. 理论与实验的对应关系

上述实验与理论假设一一对应。理想贡献对齐实验验证差分分数 $\Delta_i$ 是否保持理想独立期望贡献 $\psi_i^{\mathrm{ind}}$ 的排序；共享背景偏差实验验证原始响应中背景偏差的存在性及差分操作的消除效果；期望贡献非线性偏差残差实验验证 $\varepsilon_{\mathrm{gap}}$ 是否可控；参考基线消融实验检验参考集合 $\mathcal{R}_i$ 的选择合理性；top-$k$ 剪枝损失差实验验证排序差 $\mathcal{D}_{\mathrm{rank}}$ 是否能有效控制真实物理剪枝损失；删除/插入曲线验证排序的解释性；真实剪枝性能实验则验证理论收益是否转化为实际精度与效率收益。

最小实验闭环包括五组实验：理想贡献对齐、共享背景偏差分析、偏差残差分析、top-$k$ 损失差分析和端到端剪枝性能。它们共同形成如下验证链条：

$$
\text{理论假设}
\rightarrow \text{分数质量}
\rightarrow \text{top-}k \text{ 选择}
\rightarrow \text{剪枝损失}
\rightarrow \text{真实性能}
$$

---

## 11. 论文表述摘要

本文将视觉 token 剪枝表述为物理删除 tokens 后目标答案证据分数下降的控制问题。首先，本文根据 token 级响应依赖关系，将视觉 token 贡献拆解为 question-token 分支和 token-token 分支。为了削弱原始响应中的上下文共享背景干扰，本文使用样本内部参考基线构造差分分数，即将目标 token 的实际响应减去参考 tokens 的平均响应，从而得到相对于背景水平的增量贡献。

其次，本文引入概率松弛视角，将离散的硬选择转化为连续的保留概率空间，并以独立期望贡献作为理想贡献的参照锚点。独立期望贡献在形式上与 Leave-One-Out (LOO) 单点物理删除效应完全对齐，具备极强的实证可测性。本文进一步假设，由于大模型非线性带来的期望与函数错位（Jensen 偏差）及联合特征耦合由常数界限 $\varepsilon_{\mathrm{gap}}$ 控制。在该条件下，定理 1 严格证明了任意轻量级评分函数只要能够选出独立期望贡献较大的 tokens（即使其排序差 $\mathcal{D}_{\mathrm{rank}}$ 足够小），其 top-$k$ 保留集合在真实空间中的联合物理剪枝损失就是常数可控的。

进一步地，本文分析了原始响应分数和差分分数的排序扰动来源。原始响应分数包含由固定上下文诱导的共享背景扰动 $\eta_i$，而差分分数通过参考响应扣除了该背景项，将扰动限制在极小的残余差分项 $\rho_i$ 中。定理 3 证明，若差分后的边界排序扰动 $\delta_\Delta$ 小于原始响应分数的边界排序扰动 $\delta_\Omega$，则差分分数更容易精确恢复理想的 top-$k$ 集合，并由此获得更稳定的物理剪枝损失保护。实验部分将通过理想贡献排序对齐、共享背景偏差分析、非线性偏差残差分析、top-$k$ 损失差分析和端到端剪枝性能完整验证该理论链条。
