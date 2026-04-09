# 双差分与相关性 + 去重

## 1. 方法目标

在 **LLM 内部** 压缩视觉 token：

- 保留和问题最相关的视觉信息
- 避免保留大量重复 token
- 在高压缩率下尽量稳住效果

---

## 2. 核心思想

方法分成两步：

1. **双差分打分**：判断每个视觉 token 有多重要  
2. **相关性 + 去重选择**：从高分 token 里选出一组“不重复”的 token

---

## 3. 双差分打分

设平均注意力矩阵为 $A$，序列为：

$$
P + V + q
$$

- $P$：前缀 token
- $V$：图像 token
- $q$：问题编码 token

记图像 token 数为 $N$，问题编码 token 数为 $T$。

### 图像内部项

关注视觉 token 在图像内部是否“有代表性”：

$$
\tilde A_{ij} = \frac{A_{v_i,v_j} + A_{v_j,v_i}}{2}
$$

$$
S_{ij} = \tilde A_{ij} - \frac{1}{N-1}\sum_{k \ne i}\tilde A_{kj}
$$

$$
c_i = \frac{1}{N}\sum_{j=1}^{N} S_{ij}
$$

### 问题引导项

关注视觉 token 是否和当前问题相关：

$$
R_{ti} = A_{q_t,v_i} - \frac{1}{N-1}\sum_{k \ne i}A_{q_t,v_k}
$$

$$
r_i = \frac{1}{T}\sum_{t=1}^{T} R_{ti}
$$

### 最终打分

$$
s_i = \lambda_{tt} \, c_i + r_i
$$

解释：

- $c_i$：结构重要性
- $r_i$：问题相关性
- $\lambda_{tt}$：结构项权重

---

## 4. 相关性 + 去重

如果只做 $top\text{-}k$，容易选出很多彼此相似、扎堆的 token。

所以当前不是直接取最高分，而是做：

$$
\mathrm{obj}_i = \mathrm{rel}_i - \gamma \max_{j \in S} \mathrm{sim}(i,j)
$$

其中：

- $\mathrm{rel}_i$：token 的相关性分数，来自 $s_i$
- $S$：已经选中的 token 集合
- $\mathrm{sim}(i,j)$：token hidden state 的相似度
- $\gamma$：去重强度

直觉：

- 分高的 token 优先保留
- 但如果和已选 token 太像，就要扣分

一句话：

**既要重要，也要不重复。**

---

## 5. 两阶段剪枝

### 第一阶段：粗筛

在 $Layer\ K$ 前：

- 用双差分算分
- 用“相关性 + 去重”选 token
- 保留到中间数量

中间保留数：

$$
N_{\mathrm{mid}} = \max\!\left(N_{\mathrm{final}}, \sqrt{N_{\mathrm{img}}\,N_{\mathrm{final}}}\right)
$$

### 第二阶段：精筛

在 $Layer\ K + offset$ 前：

- 用更深层 attention 再算一次分
- 再做一次“相关性 + 去重”
- 压到最终数量 $N_{\mathrm{final}}$

---

## 6. 方法优势

### 双差分

- $c$ 保证视觉结构信息
- $r$ 保证任务相关性

### 去重选择

- 避免 token 扎堆
- 提高覆盖面
- 对高压缩率更友好

---

## 7. 一句话总结

**先用双差分找到重要 token，再用相关性 + 去重保留一组高价值、低冗余的视觉 token。**

---

## 8. 讲的时候可以直接说

- $c$ 看结构，$r$ 看问题
- $s = \lambda_{tt} c + r$
- 不是简单 $top\text{-}k$
- 而是“高相关 + 去冗余”的 token 选择
- 第一阶段粗筛，第二阶段精筛
