---
title: "从五篇经典视觉论文学习 T-PAMI 论文写作：写作方式、叙事逻辑与数学推导"
author: "ChatGPT"
date: "2026-07-01"
output: "Typora Markdown"
---

# 从五篇经典视觉论文学习 T-PAMI 论文写作

> 对象：Faster R-CNN、DeepLab、Focal Loss / RetinaNet、DeepLabv3+、HRNet  
> 目标：分析它们的写作方式、叙事逻辑、数学推导方式，并总结一套可执行的 T-PAMI 论文写作指南。  
> 使用方式：本文档按 Typora 习惯编写，包含目录、表格、LaTeX 公式、Mermaid 结构图和写作模板。

[TOC]

---

## 0. 先给结论：这五篇论文真正值得学的不是“模块”，而是“论证结构”

这几篇论文表面上都在做视觉任务，具体技术也不同：检测、分割、损失函数、编码器-解码器、高分辨率 backbone。但从论文写作角度看，它们有一个非常强的共同点：**它们都没有直接从“我们提出一个新模块”开始，而是先建立一个读者无法忽视的结构性矛盾**。

这种结构性矛盾可以概括为：

| 论文 | 表层贡献 | 深层矛盾 | 论文真正讲的故事 |
|---|---|---|---|
| Faster R-CNN | RPN、anchor、共享卷积 | 检测网络已经变快，proposal 反而成为瓶颈 | 把外部 proposal 变成网络内部可学习、可共享计算的模块 |
| DeepLab | atrous convolution、ASPP、CRF | 分类网络的 invariance 有利于分类，却损害 dense prediction 的定位 | 将分类 DCNN 改造成适合 dense prediction 的系统 |
| Focal Loss | focal loss、RetinaNet | one-stage detector 快，但被极端前景/背景不平衡拖垮 | 不是结构不行，而是训练目标没有处理样本难度 |
| DeepLabv3+ | DeepLabv3 encoder + decoder + separable conv | spatial pyramid 擅长上下文，encoder-decoder 擅长边界，两者各有短板 | 将两类分割范式组合成更完整的系统 |
| HRNet | 高分辨率并行分支、反复融合 | 位置敏感任务却依赖“先降分辨率再恢复”的 backbone | 不再恢复高分辨率，而是从头到尾保持高分辨率 |

这些论文给 T-PAMI 写作的启发是：

> **T-PAMI 论文要写成一个完整的“领域问题—核心矛盾—方法机制—形式化定义—系统证据—广泛影响”的闭环，而不是一篇会议论文的扩写版。**

如果把它们的叙事抽象成一个通用模板，大概是：

```mermaid
flowchart LR
    A[已有方法取得进展] --> B[暴露出新的结构性问题]
    B --> C[作者提出关键观察]
    C --> D[设计一个足够简单的核心机制]
    D --> E[用公式或结构图形式化]
    E --> F[用消融实验证明每个设计选择]
    F --> G[用多数据集/多任务证明泛化]
    G --> H[总结方法改变了领域中的哪条路径]
```

---

## 1. 五篇论文的总体画像

### 1.1 按论文类型划分

这五篇可以分成五种典型论文类型：

| 类型 | 代表论文 | 适合什么样的工作 | 写作重心 |
|---|---|---|---|
| 系统瓶颈驱动型 | Faster R-CNN | 系统中某一环节成为明显瓶颈，方法通过重构流程解决瓶颈 | 速度、共享计算、端到端、系统闭环 |
| 问题分解型 | DeepLab | 一个任务包含多个互相关联但不同性质的难点 | 将任务拆成若干挑战，每个模块对应一个挑战 |
| 训练机制诊断型 | Focal Loss | 网络结构并非唯一瓶颈，训练目标、采样、优化机制出了问题 | 诊断原因，推导新 loss，用干净平台验证 |
| 范式融合改进型 | DeepLabv3+ | 两类已有方法互补，需要组合优势 | 先指出两类方法的优缺点，再设计轻量融合结构 |
| 主流假设反转型 | HRNet | 主流 backbone 或表示学习范式存在根本假设问题 | 反转主流路径，提出新 representation learning 方式 |

### 1.2 按数学推导风格划分

| 论文 | 数学密度 | 数学的作用 | 最值得学的公式写法 |
|---|---:|---|---|
| Faster R-CNN | 中等 | 规范训练目标与 bbox 参数化 | multi-task loss + anchor regression |
| DeepLab | 中等偏高 | 解释 atrous convolution 与 CRF 机制 | 从一维 atrous convolution 到 dense feature extraction |
| Focal Loss | 高度集中 | loss 本身就是核心贡献 | 从 CE → balanced CE → FL 的逐步推导 |
| DeepLabv3+ | 中低 | 定义操作与架构选择 | 用 atrous、output stride、separable conv 解释结构 trade-off |
| HRNet | 中等 | 形式化网络拓扑与多分辨率融合 | 用 stage-stream-index 写清楚复杂结构 |

一个重要结论：

> **T-PAMI 不要求公式多，但要求公式承担清晰的论证功能。**  
> 公式不是为了显得理论化，而是为了让方法可解释、可复现、可分析。

### 1.3 按实验组织方式划分

| 论文 | 实验重点 | 实验叙事 |
|---|---|---|
| Faster R-CNN | RPN proposal quality、速度、VOC/COCO 检测结果 | 证明 proposal 几乎免费，同时不损害甚至提升精度 |
| DeepLab | atrous、ASPP、CRF、不同数据集 | 证明三个挑战的三个解决方案各自有效 |
| Focal Loss | loss 对比、gamma/alpha、RetinaNet vs detectors | 证明 one-stage 落后的关键是 class imbalance，而 FL 能解决 |
| DeepLabv3+ | decoder 设计、Xception、separable conv、OS | 证明组合设计的每个细节都有必要 |
| HRNet | pose/seg/det 多任务、分辨率消融、融合消融 | 证明高分辨率保持是一种通用 backbone 设计 |

---

# 第一部分：逐篇详细分析

---

## 2. Faster R-CNN：系统瓶颈驱动型论文的典范

### 2.1 一句话概括

**Faster R-CNN 的写作核心不是“提出 RPN”，而是“将 region proposal 从外部算法变成与 detector 共享卷积特征的内部网络模块，从而消除检测系统的主要速度瓶颈”。**

这篇论文最值得学习的是：它把一个工程系统中的瓶颈问题，写成了一个非常清晰的学术贡献。

---

### 2.2 写作方式分析

#### 2.2.1 标题写法：目标明确，问题导向

标题：

> Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks

标题里有三个层次：

1. **Faster R-CNN**：直接继承 Fast R-CNN，说明与已有强 baseline 的关系；
2. **Towards Real-Time Object Detection**：给出任务目标和应用价值；
3. **with Region Proposal Networks**：点明核心技术路径。

这类标题适合系统型论文：

```text
[更强/更快/更稳的系统名称]: Towards [任务目标] with [核心机制]
```

如果你写 T-PAMI 检测、跟踪、分割、三维视觉系统，这种标题很稳。它不花哨，但能让审稿人立刻知道：这不是一个小 trick，而是一个面向系统目标的完整方法。

#### 2.2.2 摘要写法：先讲瓶颈，再讲统一系统

Faster R-CNN 的摘要有一个非常经典的顺序：

1. 当前 SOTA 检测依赖 region proposal；
2. Fast R-CNN 等已经降低 detector 计算成本，于是 proposal 成为瓶颈；
3. 提出 RPN，共享 full-image convolutional features；
4. RPN 同时预测 object bounds 和 objectness scores；
5. 将 RPN 与 Fast R-CNN 合成统一网络；
6. 给出速度、精度、数据集、竞赛影响、代码。

这个摘要不是“贡献列表式”，而是“系统演化式”：

```mermaid
flowchart TD
    A[Region-based CNNs become faster] --> B[Proposal computation becomes bottleneck]
    B --> C[Use CNN to generate proposals]
    C --> D[Share convolutional features with detector]
    D --> E[RPN + Fast R-CNN unified system]
    E --> F[Fast + accurate + widely adopted]
```

这种写法有两个好处：

- 让读者先接受问题的重要性，再接受方法；
- 让“共享计算”显得是自然结论，而不是作者硬塞进去的设计。

#### 2.2.3 Introduction 写法：层层排除替代方案

Faster R-CNN 引言的结构非常值得模仿：

##### 第一层：承认领域进展

作者先说 R-CNN 很准，SPPnet/Fast R-CNN 通过共享卷积显著降低 detector 成本。这个开头不是贬低前人，而是站在前人进展之上提出新问题。

##### 第二层：暴露新的瓶颈

当 detector 变快之后，proposal computation 变成 test-time bottleneck。这里的逻辑很强：

> 不是说过去方法差，而是因为过去方法进步了，所以新的瓶颈出现了。

这是一种非常高级的写法。它避免了“强行批评前人”，也让自己的贡献显得是领域发展下一步。

##### 第三层：讨论显而易见但不充分的方案

作者提到，可以把 proposal algorithm 重写到 GPU 上，但这只是 engineering solution，而且忽视了与 downstream detector 共享计算的机会。

这一步很重要：它提前回答了审稿人可能提出的问题：

> “你说 proposal 慢，那为什么不直接优化 Selective Search/EdgeBoxes 的实现？”

Faster R-CNN 的回答是：

> 因为真正的问题不是 CPU/GPU 实现，而是 proposal 和 detector 作为两个孤立模块，无法共享 computation。

这就把问题从“实现优化”提升到了“算法结构优化”。

##### 第四层：提出核心观察

核心观察是：

> region-based detector 使用的卷积特征图，也可以用于生成 region proposals。

这个观察非常简单，但叙事上很有力量。论文没有一开始就说 anchor、loss、alternating training，而是先把整个方法压缩成一句自然语言：

> 已经算好的卷积特征，不应该只给 detector 用，也应该给 proposal 用。

##### 第五层：方法展开

然后才出现 RPN、sliding small network、objectness score、bbox regression、anchors、multi-task loss、shared convolution。

这个顺序很关键：

```text
系统瓶颈 → 共享计算机会 → RPN → anchors → loss → training → experiments
```

而不是：

```text
我们设计了 RPN → RPN 有 anchors → anchors 有 loss → 实验很好
```

后者是很多普通论文的问题：方法先行，问题后补。

---

### 2.3 叙事逻辑分析

Faster R-CNN 的叙事主线可以写成一句话：

> **检测系统不是缺一个更强的 classifier，而是缺一个可以与 detector 共享表示的 proposal generator。**

它的故事有四个关键转折。

#### 转折一：从 detector 速度到 proposal 速度

过去大家关注 R-CNN 慢，Fast R-CNN 把 detector 变快之后，proposal 变慢。这是论文的问题引爆点。

这个叙事方式非常适合你写系统论文：

```text
Previous works have substantially improved A. However, as A becomes efficient, B emerges as the new bottleneck.
```

中文可以理解为：

> 当前人已经解决了 A，B 就从次要问题变成了主要问题。

#### 转折二：从“加速 proposal”到“重新定义 proposal”

论文没有把 proposal 当作外部算法加速，而是把 proposal 重新定义成一个 fully convolutional network。

这一步让贡献从工程优化变成了方法创新。

#### 转折三：从“生成 proposals”到“统一检测系统”

如果论文只说 RPN 可以生成 proposal，那贡献可能还不够大。Faster R-CNN 强调 RPN 与 Fast R-CNN 合成一个 unified network，并共享 convolutional features。

这就是 system paper 的关键：

> 模块本身不是最终目标，模块如何嵌入系统并改变系统瓶颈才是最终目标。

#### 转折四：从 VOC 结果到领域影响

T-PAMI 版本还会强调方法在 ILSVRC/COCO 竞赛、其他任务和商业系统中的影响。这种“扩展影响”是 T-PAMI 版本常见写法：它不仅说方法有效，还说方法已经成为后续方法的基础。

---

### 2.4 数学推导分析

Faster R-CNN 的数学推导不是理论证明型，而是**训练目标规范型**。它的公式作用是让 RPN 变成一个可训练、可复现、可调参的模块。

#### 2.4.1 anchor 的数学角色

很多人读 Faster R-CNN 时只记住 anchor 是预设框，但从写作角度看，anchor 的作用是：

> 把多尺度、多长宽比目标检测问题，转化为相对于一组参考框的分类和回归问题。

这就是论文中 Figure 1 的意义：

- image pyramid：对图像做多尺度；
- filter pyramid：对滤波器做多尺度；
- anchor pyramid：对回归参考框做多尺度。

anchor 的写法高明之处在于，它不是被描述为 heuristic，而是被描述为一种 **pyramid of regression references**。这样一来，anchor 不再是“拍脑袋设计的框”，而是一个解决多尺度问题的形式化机制。

#### 2.4.2 RPN multi-task loss

RPN 的 loss 写成：

$$
L(\{p_i\},\{t_i\}) = \frac{1}{N_{cls}}\sum_i L_{cls}(p_i,p_i^*)
+ \lambda \frac{1}{N_{reg}}\sum_i p_i^* L_{reg}(t_i,t_i^*)
$$

其中：

- $i$ 是 anchor index；
- $p_i$ 是 anchor 为 object 的预测概率；
- $p_i^* \in \{0,1\}$ 是 anchor label；
- $t_i$ 是预测 bbox 参数；
- $t_i^*$ 是 ground-truth bbox 参数；
- $L_{cls}$ 是二分类 log loss；
- $L_{reg}$ 是 smooth L1；
- $p_i^* L_{reg}$ 表示只有 positive anchor 才参与回归。

这条公式的写法非常值得学习。它不是复杂，但每个符号都对应实现细节。

#### 2.4.3 bbox regression 参数化

RPN 的 bbox 参数化为：

$$
 t_x = \frac{x-x_a}{w_a}, \quad
 t_y = \frac{y-y_a}{h_a}, \quad
 t_w = \log\frac{w}{w_a}, \quad
 t_h = \log\frac{h}{h_a}
$$

$$
 t_x^* = \frac{x^*-x_a}{w_a}, \quad
 t_y^* = \frac{y^*-y_a}{h_a}, \quad
 t_w^* = \log\frac{w^*}{w_a}, \quad
 t_h^* = \log\frac{h^*}{h_a}
$$

这个公式的写作意义是：

1. 把绝对坐标转成相对 anchor 的偏移；
2. 把尺度变化转成 log-space ratio；
3. 让不同大小的 anchor 可以共享同一类回归目标；
4. 让读者清楚知道模型输出的四个数到底是什么。

#### 2.4.4 数学推导的风格特点

Faster R-CNN 的公式有几个特点：

- **直接对应代码**：每个符号在训练中都有实际含义；
- **解释采样规则**：positive/negative anchor 的 IoU 阈值写得很清楚；
- **公式与工程细节并行**：loss 后面紧跟 normalization、batch sampling、训练策略；
- **不做过度理论化**：没有证明 RPN 最优，而是定义一个可训练系统。

这说明：

> 架构/系统型论文的数学推导，不一定要追求深奥，而要追求“精确地定义模块行为”。

---

### 2.5 实验写作分析

Faster R-CNN 的实验不是单纯刷榜，而是围绕三个 claim 展开。

#### Claim 1：RPN proposal 质量足够好

实验会比较 RPN proposals 与 Selective Search、EdgeBoxes 等传统 proposals 的 recall、检测精度。这个实验服务于问题：

> 用 learned proposal 替代 hand-crafted proposal 会不会损害检测性能？

#### Claim 2：RPN 的速度优势显著

论文强调 proposal 的 marginal cost 只有约 10ms，并且整个 VGG-16 系统达到 5fps。这支持核心主张：

> RPN 的优势不是单纯精度，而是共享卷积后几乎免费。

#### Claim 3：共享特征的 unified system 有整体收益

它比较不同训练策略：

- separately trained；
- alternating training；
- approximate joint training；
- non-shared vs shared。

这说明论文不仅提出模块，还研究模块如何训练、如何合并、如何影响最终系统。

---

### 2.6 Faster R-CNN 给 T-PAMI 写作的启发

如果你的论文是系统型方法，可以学习 Faster R-CNN 的写法：

1. **先定义系统瓶颈**，不要先定义模块；
2. **把工程问题提升为算法结构问题**；
3. **方法核心要能用一句话说清楚**，例如“proposal shares convolutional features with detector”；
4. **公式服务于系统实现**，loss、采样、参数化必须清楚；
5. **实验要围绕瓶颈闭环**，速度、精度、模块质量、训练策略都要验证；
6. **T-PAMI 版本要补影响范围**，比如多数据集、多任务、竞赛/系统影响、后续扩展。

---

## 3. DeepLab：问题分解型论文的范本

### 3.1 一句话概括

**DeepLab 的写作核心是：语义分割不是简单把分类网络 fully convolutional 化，而要系统处理 dense prediction 中的三个问题：分辨率下降、多尺度目标、边界定位。**

这篇论文最值得学习的是：它把一个任务拆成三个清晰挑战，每个挑战对应一个模块，最终形成一个完整系统。

---

### 3.2 写作方式分析

#### 3.2.1 标题写法：任务 + 技术组合

标题：

> DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs

这个标题有点长，但很典型：

- DeepLab：系统名；
- Semantic Image Segmentation：任务；
- Deep Convolutional Nets：基础范式；
- Atrous Convolution：核心 dense feature extraction；
- Fully Connected CRFs：边界 refinement。

标题本身就告诉读者：这不是一个单模块 paper，而是一个系统 paper。

#### 3.2.2 摘要写法：三贡献并列，但每个贡献都有问题对应

DeepLab 摘要的组织非常明确：

1. Atrous convolution：解决 dense prediction 中 feature response resolution 的控制问题；
2. ASPP：解决 multi-scale objects；
3. Fully connected CRF：解决 object boundaries localization；
4. 结果：PASCAL VOC 2012、PASCAL-Context、PASCAL-Person-Part、Cityscapes；
5. 代码公开。

注意它不是简单说：

> We propose A, B, C.

而是说：

> A allows ..., B captures ..., C improves ...

这是一种非常好的摘要动词选择方式。每个贡献都用功能性动词连接任务痛点。

你可以模仿这种句式：

```text
First, we introduce A, which enables ...
Second, we design B to capture ...
Third, we incorporate C to improve ...
```

#### 3.2.3 Introduction 写法：先建立分类与分割的矛盾

DeepLab 的引言第一层不是直接说分割很难，而是从 DCNN 在分类、检测上的成功说起。然后指出一个关键矛盾：

> DCNN 的局部变换不变性对分类有利，但对需要空间精度的 dense prediction 不利。

这个矛盾非常漂亮，因为它不是“某个方法不够好”，而是“一个成功范式的优势在另一个任务中变成了劣势”。

这类叙事非常适合 T-PAMI：

```text
The very property that makes X successful for task A becomes problematic for task B.
```

中文可写成：

> 使分类任务受益的抽象性和不变性，在语义分割中反而导致空间信息损失。

#### 3.2.4 三挑战结构

DeepLab 引言把问题明确拆成：

1. reduced feature resolution；
2. objects at multiple scales；
3. reduced localization accuracy due to invariance。

然后后文方法部分正好对应：

| 挑战 | 方法 | 数学/机制 |
|---|---|---|
| feature resolution 下降 | atrous convolution | 控制 sampling rate / feature stride |
| 多尺度目标 | ASPP | 多个 atrous rates 的并行分支 |
| 边界定位差 | fully connected CRF | unary + pairwise energy |

这种结构的优点是：读者不需要猜模块为什么存在。每个模块都有任务位置。

---

### 3.3 叙事逻辑分析

DeepLab 的叙事主线可以写成：

```mermaid
flowchart TD
    A[DCNN succeeds in classification] --> B[But classification invariance harms dense prediction]
    B --> C[Challenge 1: low feature resolution]
    B --> D[Challenge 2: objects at multiple scales]
    B --> E[Challenge 3: poor boundary localization]
    C --> F[Atrous convolution]
    D --> G[ASPP]
    E --> H[Fully connected CRF]
    F --> I[DeepLab system]
    G --> I
    H --> I
```

DeepLab 的叙事比 Faster R-CNN 更“学术问题分解”一些。Faster R-CNN 是单瓶颈；DeepLab 是多矛盾。它的写法适合你的工作中包含多个模块，但你又不想让审稿人觉得你在堆模块。

关键在于：

> 你必须在引言里提前给每个模块一个“问题位置”。

否则，多模块论文很容易被审稿人批评为：

```text
The method appears to be an ad-hoc combination of several known components.
```

DeepLab 避免这个问题的方法就是三挑战结构。

---

### 3.4 数学推导分析

DeepLab 的数学推导有两类：

1. **操作机制型公式**：atrous convolution；
2. **概率模型型公式**：fully connected CRF。

#### 3.4.1 Atrous convolution 的公式写法

论文先从一维信号开始定义 atrous convolution：

$$
 y[i] = \sum_{k=1}^{K} x[i + r \cdot k] w[k]
$$

其中：

- $x[i]$ 是输入信号；
- $w[k]$ 是长度为 $K$ 的滤波器；
- $r$ 是 rate；
- 当 $r=1$ 时退化为 standard convolution；
- 当 $r>1$ 时，相当于在 filter taps 之间插入 holes。

这个推导非常适合学习，因为它做了几件事：

1. **先从简单的一维定义开始**，避免直接上二维复杂表达；
2. **说明 standard convolution 是特例**，降低读者理解成本；
3. **解释参数和计算量不变**，因为只采样非零 filter taps；
4. **连接到实际问题**：控制 feature response resolution 和 field-of-view。

#### 3.4.2 Atrous convolution 的写作重点

DeepLab 不是只给公式，而是围绕公式解释三个效果：

- 可以在不增加参数的情况下扩大 effective field-of-view；
- 可以在不学习 deconvolution 参数的情况下得到更 dense 的 feature maps；
- 可以通过 rate 显式控制 feature stride。

这说明写公式时不能只写“是什么”，还要写“带来什么行为变化”。

#### 3.4.3 ASPP 的数学/结构表达

ASPP 本质上是并行 atrous convolution：

$$
 \text{ASPP}(x) = \text{Concat}\big(f_{r_1}(x), f_{r_2}(x), \dots, f_{r_m}(x)\big)
$$

其中 $f_{r_j}$ 表示 rate 为 $r_j$ 的 atrous convolution 分支。

论文没有把 ASPP 公式写得很复杂，而是用图说明：不同 rate 的 filter 对同一个 feature map 进行 probing，从而获得不同 effective field-of-view。

这里的写作启发是：

> 对结构性创新，不一定要硬写复杂公式；图 + 简单定义 + 清楚解释通常更有效。

#### 3.4.4 Fully connected CRF 的能量函数

CRF 部分使用能量函数：

$$
E(x) = \sum_i \theta_i(x_i) + \sum_{ij} \theta_{ij}(x_i, x_j)
$$

unary potential 来自 DCNN：

$$
\theta_i(x_i) = -\log P(x_i)
$$

pairwise potential 通常写成：

$$
\theta_{ij}(x_i, x_j) = \mu(x_i,x_j) \left[
 w_1 \exp\left(-\frac{\|p_i-p_j\|^2}{2\sigma_\alpha^2}
 -\frac{\|I_i-I_j\|^2}{2\sigma_\beta^2}\right)
 + w_2 \exp\left(-\frac{\|p_i-p_j\|^2}{2\sigma_\gamma^2}\right)
\right]
$$

其中：

- $p_i,p_j$ 是像素位置；
- $I_i,I_j$ 是像素颜色；
- 第一项是 bilateral kernel，利用位置和颜色相似性；
- 第二项是 spatial kernel，利用空间接近性；
- $\mu(x_i,x_j)$ 是 Potts compatibility，通常在标签不同时惩罚。

这个公式的写作作用是把 CRF 的边界 refinement 机制讲清楚：

> 如果两个像素位置接近、颜色相近，它们更应该有相同标签；如果 DCNN 输出边界粗糙，CRF 可以利用图像低层边缘信息细化边界。

#### 3.4.5 DeepLab 数学写作的特点

DeepLab 的数学不是为了证明一个 theorem，而是为了解释三个机制：

- atrous：如何改变采样；
- ASPP：如何捕获多尺度上下文；
- CRF：如何利用低层图像信息修边界。

因此 DeepLab 的公式有很强的“解释性”。

---

### 3.5 实验写作分析

DeepLab 的实验组织非常适合 T-PAMI。

#### 3.5.1 先做模块消融

它会分别验证：

- 不同 field-of-view / atrous rate；
- LargeFOV vs ASPP；
- before CRF vs after CRF；
- VGG vs ResNet；
- multi-scale input；
- COCO pretraining；
- data augmentation。

这很符合 T-PAMI 的要求：

> 多模块系统必须通过消融证明每个模块不是装饰品。

#### 3.5.2 再做跨数据集验证

DeepLab 不只在 PASCAL VOC 2012 上做，还包括：

- PASCAL-Context；
- PASCAL-Person-Part；
- Cityscapes。

这说明它把方法定位为 general semantic segmentation system，而不是单 benchmark trick。

#### 3.5.3 可视化服务于机制

DeepLab 的可视化不是随机展示好看的分割图，而是常常展示：

- before/after CRF；
- ASPP 与 LargeFOV 对比；
- score map / belief map。

这些图回答的是机制问题：

> CRF 是否真的改善边界？ASPP 是否真的改善多尺度对象？

---

### 3.6 DeepLab 给 T-PAMI 写作的启发

如果你的论文包含多个模块，尤其是分割、重建、视频理解等任务，可以学 DeepLab：

1. **把任务难点拆成 2–4 个挑战**；
2. **每个挑战对应一个方法组件**；
3. **每个组件都要有独立消融**；
4. **数学推导要解释机制，而不是堆符号**；
5. **实验从核心机制到全系统逐级展开**；
6. **可视化必须对应主张**，例如边界、尺度、上下文、错误修正。

---

## 4. Focal Loss / RetinaNet：训练机制诊断型论文的典范

### 4.1 一句话概括

**Focal Loss 的写作核心是：one-stage detector 落后于 two-stage detector 的主要原因不是结构能力不足，而是 dense training 中极端 foreground-background imbalance 使 easy negatives 主导了 loss 和梯度。**

这篇论文最值得学习的是：它用非常短的公式推导，把一个训练机制问题讲得极其清楚。

---

### 4.2 写作方式分析

#### 4.2.1 标题写法：核心贡献极简命名

标题：

> Focal Loss for Dense Object Detection

这个标题非常强，因为它只有两个核心词：

- Focal Loss：方法；
- Dense Object Detection：适用问题。

这种标题适合 loss / objective / optimization 类型论文。

如果你的核心贡献是一个 loss，不要把标题写得像系统论文。最好的标题是：

```text
[Core Loss/Objective/Regularizer] for [Task/Setting]
```

#### 4.2.2 摘要写法：提出一个反直觉诊断

摘要先对比 two-stage 和 one-stage：

- two-stage 准；
- one-stage 快且简单，但精度落后；
- 本文调查原因；
- 发现极端 foreground-background class imbalance 是核心原因；
- 用 reshaped CE down-weight easy examples；
- 设计 RetinaNet 验证；
- 达到速度和精度兼优。

这个摘要的关键不是“我们提出 FL”，而是：

> We investigate why this is the case.

也就是先诊断原因，再给出方法。

#### 4.2.3 Introduction 写法：用问题句打开主线

Focal Loss 引言里有一个非常关键的问题：

> Could a simple one-stage detector achieve similar accuracy?

这个问题句非常好，因为它直接抓住领域中的长期矛盾：

- one-stage 快；
- two-stage 准；
- 能不能又快又准？

然后论文不是马上说“设计更强 backbone”，而是说：

> class imbalance during training is the main obstacle.

这一步让论文从架构竞争中跳出来，转向训练目标本身。

---

### 4.3 叙事逻辑分析

Focal Loss 的叙事主线可以写成：

```mermaid
flowchart TD
    A[Two-stage detectors are accurate] --> B[One-stage detectors are faster and simpler]
    B --> C[But one-stage accuracy lags]
    C --> D[Question: why?]
    D --> E[Diagnosis: extreme foreground-background imbalance]
    E --> F[CE is dominated by easy negatives]
    F --> G[Need to down-weight easy examples]
    G --> H[Focal Loss]
    H --> I[RetinaNet as clean testbed]
    I --> J[Accuracy-speed upper envelope]
```

这篇论文有两个特别值得学的叙事技巧。

#### 技巧一：方法很小，但问题诊断很大

Focal Loss 的公式很简单：加一个 $(1-p_t)^\gamma$。如果没有前面的诊断，这可能会显得像一个小 trick。

但是论文通过 dense detection 的样本分布把它提升为：

> 解决 one-stage detector 训练失败的核心原因。

所以，如果你的方法看起来很简单，写作上必须把问题诊断写扎实。简单方法不怕简单，怕的是动机不够强。

#### 技巧二：设计一个干净平台验证核心假设

RetinaNet 在论文里的作用不是抢 Focal Loss 的戏，而是作为验证平台：

> 如果 focal loss 真能解决 dense detector 的 class imbalance，那么一个简单 one-stage detector 应该能达到 two-stage SOTA。

这就是为什么论文把 RetinaNet 设计得相对 clean：ResNet-FPN backbone、anchor、classification subnet、box regression subnet。它不是为了炫结构复杂，而是为了证明 loss 的作用。

---

### 4.4 数学推导分析

Focal Loss 是五篇里数学推导最值得直接模仿的一篇。它的推导路径非常干净：

```text
CE → p_t notation → balanced CE → focal modulating factor → α-balanced focal loss
```

#### 4.4.1 从 binary cross entropy 开始

论文先定义二分类 CE：

$$
CE(p,y)=
\begin{cases}
-\log(p), & y=1 \\
-\log(1-p), & \text{otherwise}
\end{cases}
$$

然后定义：

$$
p_t =
\begin{cases}
p, & y=1 \\
1-p, & \text{otherwise}
\end{cases}
$$

于是：

$$
CE(p,y)=CE(p_t)=-\log(p_t)
$$

这个记号非常优雅。它把正样本和负样本统一写成同一个公式。写 loss 论文时，好的 notation 非常重要，因为它能减少后续推导的复杂度。

#### 4.4.2 Balanced CE：先承认已有 class imbalance 处理方法

论文接着写：

$$
CE(p_t) = -\alpha_t \log(p_t)
$$

这里的作用不是最终贡献，而是建立 baseline：

- $\alpha$ 能平衡 positive/negative 的整体权重；
- 但它不能区分 easy/hard examples。

这一步非常关键，因为它告诉读者：

> 我们不是不知道 class weighting，而是 class weighting 解决不了样本难度问题。

#### 4.4.3 Focal Loss：只引入一个调制因子

核心公式：

$$
FL(p_t) = -(1-p_t)^\gamma \log(p_t)
$$

再加上 alpha：

$$
FL(p_t) = -\alpha_t (1-p_t)^\gamma \log(p_t)
$$

这个公式写得很简单，但解释非常充分：

- 当 $p_t$ 很小，样本被误分类，$(1-p_t)^\gamma \approx 1$，loss 几乎不变；
- 当 $p_t \to 1$，样本已经分对，$(1-p_t)^\gamma \to 0$，easy example 的 loss 被压低；
- 当 $\gamma=0$，Focal Loss 退化为 CE；
- $\gamma$ 越大，对 easy examples 的抑制越强。

这就是优秀公式写作的标准模式：

```text
定义公式 → 分析极端情况 → 解释参数作用 → 说明退化形式 → 连接实验设置
```

#### 4.4.4 Focal Loss 的梯度直觉

虽然论文主要从 loss 曲线解释，但从写作训练角度可以进一步理解：

CE 对所有样本都有非零贡献，dense detection 中负样本数量极多，因此大量 easy negatives 虽然单个 loss 小，但总和和梯度会压过少数 hard positives/hard negatives。Focal Loss 把 easy samples 的 loss 乘以接近 0 的权重，使训练集中在 hard examples。

也就是说，Focal Loss 的核心不是“让 loss 更小”，而是改变训练信号分布：

$$
\text{Training signal} = \text{classification error} \times \text{difficulty-dependent weight}
$$

#### 4.4.5 数学推导的写作节奏

Focal Loss 的推导有三个特别值得学的节奏：

1. **每一步只引入一个新概念**：先 $p_t$，再 $\alpha_t$，再 $\gamma$；
2. **每个公式后面都有解释**：不是公式堆叠；
3. **图和公式互相支撑**：Figure 1 的曲线直接可视化 $\gamma$ 的作用。

这比很多 loss 论文强得多。很多论文的问题是：

- 直接抛出一个复杂 loss；
- 不说明它和 CE、Dice、IoU、contrastive loss 的关系；
- 不分析特殊情况；
- 不解释参数含义。

Focal Loss 正好相反。

---

### 4.5 实验写作分析

Focal Loss 的实验围绕一个核心假设：

> one-stage detector 的关键问题是 class imbalance，而 focal loss 能有效解决。

因此实验设计包括：

#### 4.5.1 训练 dense detection 的敏感性

论文比较 CE、balanced CE、FL、OHEM 等策略。目的不是单纯比较指标，而是验证：

- CE 是否会被 easy negatives 主导；
- $\alpha$ 是否足够；
- $\gamma$ 是否确实控制 focusing；
- focal loss 是否比 hard example mining 更有效或更稳定。

#### 4.5.2 参数消融

重点是 $\gamma$ 和 $\alpha$。这类 loss paper 必须做参数敏感性，否则审稿人会质疑方法只是调参。

#### 4.5.3 速度-精度 trade-off

Figure 2 是非常强的写作工具。它不是普通表格，而是直接在 speed-accuracy plane 上显示 RetinaNet 构成 upper envelope。

这张图支持了论文的最大 claim：

> Focal Loss 使 one-stage detector 首次在速度和精度上同时对 two-stage 形成竞争。

---

### 4.6 Focal Loss 给 T-PAMI 写作的启发

如果你的论文贡献是 loss、objective、sampling、optimization，可以学习 Focal Loss：

1. **先提出一个 sharp question**，例如“为什么 A 明明更简单，却一直不如 B？”；
2. **把问题归因到训练机制，而不是泛泛说现有方法不足**；
3. **从最基础的 baseline 公式推导**，不要直接给最终 loss；
4. **每个新因子只解决一个问题**；
5. **分析特殊情况和参数极限**；
6. **设计干净平台验证 loss，而不是堆复杂系统掩盖贡献**；
7. **用图展示 loss 曲线和实验 trade-off**。

---

## 5. DeepLabv3+：范式融合改进型论文的范本

### 5.1 一句话概括

**DeepLabv3+ 的写作核心是：spatial pyramid pooling 提供多尺度上下文，encoder-decoder 提供边界恢复；DeepLabv3+ 将二者结合，并用 atrous separable convolution 提升效率和精度。**

这篇论文最值得学习的是：它不是完全推翻旧范式，而是把两个成熟范式的优点组合起来，并通过系统消融证明组合方式合理。

---

### 5.2 写作方式分析

#### 5.2.1 标题写法：结构路径清楚

标题：

> Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation

这个标题没有直接写 DeepLabv3+，而是把技术路径写出来：

- encoder-decoder；
- atrous separable convolution；
- semantic segmentation。

这说明作者希望读者首先理解论文的结构贡献，而不仅是系统名。

#### 5.2.2 摘要写法：先分类已有范式，再提出组合

摘要第一句就把 semantic segmentation 网络分为两类：

1. spatial pyramid pooling module；
2. encoder-decoder structure。

然后指出：

- 前者能编码 multi-scale contextual information；
- 后者能 capture sharper object boundaries。

接着给出方法：

- DeepLabv3+ extends DeepLabv3 by adding a simple decoder；
- 使用 Xception；
- 将 depthwise separable convolution 应用于 ASPP 和 decoder；
- 在 PASCAL VOC 2012 和 Cityscapes 达到 SOTA；
- 无 post-processing。

这是一种非常适合改进型论文的摘要结构：

```text
There are two lines of methods: A and B.
A is good at ..., B is good at ...
We combine their advantages by ...
```

#### 5.2.3 Introduction 写法：互补性驱动

DeepLabv3+ 引言不是说 DeepLabv3 不行，而是说：

- DeepLabv3/ASPP 能获取上下文；
- 但是 pooling/stride 造成边界细节损失；
- atrous convolution 可以提取 denser features，但高分辨率输出代价大；
- encoder-decoder 可以更快恢复边界；
- 所以需要结合二者。

这条逻辑非常适合“增量但重要”的工作。

很多 T-PAMI 扩展论文都不是彻底新范式，而是在已有强方法上做系统性改进。这样的论文容易被质疑 incremental。DeepLabv3+ 的写法告诉我们：

> 增量工作要把“为什么这样组合”讲清楚，不能只说“我们加了 decoder”。

---

### 5.3 叙事逻辑分析

DeepLabv3+ 的叙事主线：

```mermaid
flowchart TD
    A[Segmentation networks have two useful families] --> B[Spatial pyramid pooling captures context]
    A --> C[Encoder-decoder recovers spatial details]
    B --> D[But loses boundary details]
    C --> E[But may lack rich multi-scale context]
    D --> F[Combine DeepLabv3 encoder with simple decoder]
    E --> F
    F --> G[Use atrous conv to control encoder output stride]
    G --> H[Use depthwise separable conv for efficiency]
    H --> I[DeepLabv3+]
```

这篇论文的重点不是“唯一核心公式”，而是“组合逻辑”。它通过架构图和消融实验告诉读者：

- encoder 为什么用 DeepLabv3；
- decoder 为什么简单；
- low-level feature 为什么要降维；
- output stride 如何影响精度/速度；
- separable convolution 为什么有意义。

---

### 5.4 数学推导分析

DeepLabv3+ 的数学不是最核心，但它用几个概念支撑架构选择。

#### 5.4.1 Atrous convolution 与 output stride

它继承 DeepLab 系列的 atrous convolution：

$$
 y[i] = \sum_k x[i + r \cdot k]w[k]
$$

关键不是公式本身，而是 output stride 的设计：

- output stride 16：计算较省，但空间分辨率较低；
- output stride 8：分辨率更高，但更多层需要 dilated convolution，显存和计算开销大；
- decoder 可以在不让 encoder 过度高分辨率的情况下恢复边界。

因此，DeepLabv3+ 的数学逻辑是 trade-off 逻辑：

$$
\text{higher encoder resolution} \Rightarrow \text{better boundary/detail} + \text{higher compute/memory}
$$

$$
\text{encoder-decoder} \Rightarrow \text{recover detail with manageable compute}
$$

#### 5.4.2 Depthwise separable convolution 的计算逻辑

标准卷积计算量大致为：

$$
D_K^2 \cdot M \cdot N \cdot D_F^2
$$

其中：

- $D_K$：卷积核大小；
- $M$：输入通道数；
- $N$：输出通道数；
- $D_F$：feature map 空间大小。

depthwise separable convolution 分为：

1. depthwise convolution：每个输入通道单独做空间卷积；
2. pointwise convolution：用 $1\times1$ 卷积混合通道。

计算量大致为：

$$
D_K^2 \cdot M \cdot D_F^2 + M \cdot N \cdot D_F^2
$$

相对标准卷积的比例约为：

$$
\frac{1}{N} + \frac{1}{D_K^2}
$$

这解释了为什么 DeepLabv3+ 可以把 separable convolution 用在 ASPP 和 decoder：这些位置要处理较高分辨率或多分支特征，标准卷积开销较大。

#### 5.4.3 Decoder 结构的形式化理解

DeepLabv3+ 的 decoder 可以抽象为：

$$
F_{enc} = \text{ASPP}(\text{Backbone}(I))
$$

$$
F_{low} = \phi(\text{LowLevelFeature}(I))
$$

$$
F_{dec} = \psi\left(\text{Concat}\left(\text{Upsample}(F_{enc}), F_{low}\right)\right)
$$

$$
Y = \text{Upsample}(F_{dec})
$$

其中：

- $F_{enc}$ 负责语义和上下文；
- $F_{low}$ 负责边界和细节；
- $\phi$ 是 $1\times1$ convolution，用于降低 low-level feature 的通道数；
- $\psi$ 是若干 $3\times3$ convolution，用于融合。

这类公式虽然论文中未必以这个形式完整写出，但写自己的架构论文时可以这样形式化，帮助读者理解数据流。

---

### 5.5 实验写作分析

DeepLabv3+ 的实验很重视 design choice。

#### 5.5.1 Decoder 消融

它不是只说“加 decoder 有用”，而是分析：

- low-level feature 从哪一层取；
- low-level feature 通过 $1\times1$ 降到多少 channels；
- decoder 中 $3\times3$ conv 用几层；
- output stride 8/16 的差异。

这非常重要，因为改进型论文最怕被认为设计随意。

#### 5.5.2 Backbone 和 separable conv 消融

它比较 modified Xception、ResNet、separable conv 的影响。这样可以说明性能提升不是单一因素，也不是仅仅靠大 backbone。

#### 5.5.3 无 post-processing 的强调

DeepLab 系列早期常用 CRF。DeepLabv3+ 强调 without post-processing 达到好结果，这在叙事上有两个作用：

1. 说明 decoder 已经能恢复边界；
2. 系统更简单、更端到端。

---

### 5.6 DeepLabv3+ 给 T-PAMI 写作的启发

如果你的论文是“在强 baseline 上组合/改进”，可以学习 DeepLabv3+：

1. **先把已有方法分成两类或三类范式**；
2. **明确每类方法擅长什么、不擅长什么**；
3. **把你的方法写成优势互补，而不是模块堆叠**；
4. **用结构图说明信息流**；
5. **用 design choice ablation 证明每个细节不是任意选择**；
6. **强调系统简洁性、速度、无后处理、可复现实现**。

---

## 6. HRNet：主流假设反转型论文的典范

### 6.1 一句话概括

**HRNet 的写作核心是：对于位置敏感视觉任务，高分辨率表示不应该先被降采样再恢复，而应该在整个网络过程中持续保持，并通过多分辨率并行分支反复交换信息获得语义强且空间精确的表示。**

这篇论文最值得学习的是：它把架构创新写成了一种 representation learning 范式的改变。

---

### 6.2 写作方式分析

#### 6.2.1 标题写法：范式级命名

标题：

> Deep High-Resolution Representation Learning for Visual Recognition

这个标题没有限定在 pose、segmentation 或 detection，而是写成 visual recognition。这说明作者的目标不是提出一个任务专用模型，而是一个通用表示学习框架。

这种标题适合 backbone / foundation architecture / representation learning 论文。

#### 6.2.2 摘要写法：先定义主流范式，再反转

HRNet 摘要开头的逻辑非常强：

1. 高分辨率表示对位置敏感任务很重要；
2. 现有 SOTA 先把输入编码成低分辨率表示，再恢复高分辨率；
3. HRNet 反过来：maintains high-resolution representations through the whole process；
4. 两个关键特征：parallel multi-resolution streams + repeated exchange；
5. 结果：pose、segmentation、detection 广泛任务验证。

这是一种典型的“主流范式反转”摘要。

#### 6.2.3 Introduction 写法：从 LeNet/ResNet 设计规则讲起

HRNet 引言不是直接说“我们设计了一个多分支网络”，而是回顾分类网络的基本设计规则：

> gradually reduce spatial size, connect high-to-low resolution convolutions in series, produce low-resolution representation.

然后指出：这种规则适合 classification，但 position-sensitive tasks 需要 high-resolution representations。

这一步很重要，因为它让 HRNet 的贡献不是一个局部 architecture tweak，而是对主流 backbone 设计规则的重新思考。

---

### 6.3 叙事逻辑分析

HRNet 的叙事主线：

```mermaid
flowchart TD
    A[Classification networks reduce resolution progressively] --> B[Position-sensitive tasks need high-resolution representations]
    B --> C[Existing methods recover high resolution from low resolution]
    C --> D[Problem: recovered high-res may lack spatial precision / semantic strength]
    D --> E[HRNet: maintain high resolution throughout]
    E --> F[Parallel high-to-low resolution streams]
    F --> G[Repeated multi-resolution fusion]
    G --> H[Strong and precise high-resolution representation]
    H --> I[Pose + segmentation + detection validation]
```

HRNet 的叙事有一个非常核心的反转：

```text
Existing: high → low → high
HRNet: high maintained + low-resolution branches added in parallel
```

这是一种非常强的论文定位：

> 不修补现有范式，而是改变信息流路径。

---

### 6.4 数学推导分析

HRNet 的数学主要用于形式化复杂网络结构，而不是推导 loss。

#### 6.4.1 Stage-stream notation

HRNet 用 $N_{sr}$ 表示第 $s$ 个 stage、第 $r$ 个 resolution stream。

一个 4-stage 结构可以写成：

$$
N_{11} \rightarrow N_{21} \rightarrow N_{31} \rightarrow N_{41}
$$

$$
\quad\quad\quad N_{22} \rightarrow N_{32} \rightarrow N_{42}
$$

$$
\quad\quad\quad\quad\quad\quad N_{33} \rightarrow N_{43}
$$

$$
\quad\quad\quad\quad\quad\quad\quad\quad\quad N_{44}
$$

其中 resolution index $r=1$ 表示最高分辨率，$r$ 越大分辨率越低。

这个 notation 的作用是：

- 把复杂结构压缩成可描述对象；
- 让读者知道每个 stage 增加一个更低分辨率 branch；
- 为后面的 fusion 公式做铺垫。

#### 6.4.2 Multi-resolution fusion

对于输入表示 $\{R_i^r\}$ 和输出表示 $\{R_o^r\}$，融合可写成：

$$
R_o^r = \sum_s f_{sr}(R_i^s)
$$

其中 $f_{sr}(\cdot)$ 是从输入分辨率 $s$ 到输出分辨率 $r$ 的变换：

- 如果 $s=r$，通常是 identity；
- 如果 $s<r$，从高分辨率到低分辨率，用 strided convolution 下采样；
- 如果 $s>r$，从低分辨率到高分辨率，用 upsampling + $1\times1$ convolution。

这个公式非常适合架构论文学习，因为它把多分支 fusion 写得很清楚。

#### 6.4.3 HRNet 数学推导的重点

HRNet 的公式不是要证明“高分辨率一定更好”，而是形式化：

1. 有哪些 resolution streams；
2. 它们如何并行存在；
3. 它们如何反复交换信息；
4. 最终 representation head 如何用于不同任务。

这类数学叫 **architecture formalization**。

很多架构论文的问题是：读者只能看图猜结构，文字描述不够严谨。HRNet 的写法更好：图给直觉，公式给结构规则。

---

### 6.5 实验写作分析

HRNet 的实验非常符合 T-PAMI 风格，因为它强调广泛性和完整性。

#### 6.5.1 多任务验证

HRNet 不只做 pose estimation，还做：

- human pose estimation；
- semantic segmentation；
- object detection；
- instance segmentation。

这对 backbone 论文非常关键。因为 backbone 的 claim 是 general representation，如果只在一个任务上验证，就不足以支撑范式级贡献。

#### 6.5.2 消融围绕核心假设

HRNet 的核心假设是：

- high-resolution representation 很重要；
- repeated multi-resolution fusion 很重要；
- 使用所有分辨率表示比只用高分辨率分支更强。

因此消融实验围绕：

- 不同 resolution 输出的 pose performance；
- fusion 次数；
- HRNetV1 vs HRNetV2 vs HRNetV2p；
- 参数量、FLOPs、显存、运行时间；
- 小目标检测表现。

这非常值得学习：

> 消融不是随机拆模块，而是验证你的核心理论假设。

#### 6.5.3 T-PAMI 扩展意识

HRNet T-PAMI 版还强调它是 conference paper 的 substantial extension，包括：

- HRNetV1 扩展到 HRNetV2/V2p；
- 加入更多 detection / instance segmentation 结果；
- 建立 multi-resolution fusion 与 regular convolution 的联系；
- 更大范围任务验证。

这说明 T-PAMI 版本不能只是“多加几张表”，而要有**新增技术内容 + 新实验范围 + 新分析深度**。

---

### 6.6 HRNet 给 T-PAMI 写作的启发

如果你的论文是 backbone、representation、framework 类型，可以学 HRNet：

1. **把方法写成对主流范式的重新思考**；
2. **明确 existing paradigm 和 your paradigm 的路径差异**；
3. **用图展示信息流反转**；
4. **用公式定义 stage、branch、fusion**；
5. **必须跨任务验证**，否则撑不起 representation paper；
6. **消融要验证核心假设，而不是只验证模块存在性**；
7. **T-PAMI 版要补足范式级讨论、复杂度分析和多任务结果**。

---

# 第二部分：五篇论文放在一起比较

---

## 7. 共同点：它们都先建立“不可忽视的矛盾”

这五篇论文的共同写作模式是：

```text
不是：我们提出一个新模块 → 实验提升 → 结束
而是：领域已有进展 → 新矛盾显现 → 核心观察 → 方法机制 → 实验闭环
```

### 7.1 共同点一：问题不是泛泛的，而是结构性的

| 论文 | 普通写法可能会说 | 实际高明写法 |
|---|---|---|
| Faster R-CNN | 传统 proposal 慢 | detector 变快后，proposal 成为系统瓶颈；更重要的是 proposal 与 detector 无法共享计算 |
| DeepLab | 分割边界不好 | 分类网络的不变性与 dense prediction 的空间精度需求冲突 |
| Focal Loss | one-stage 不准 | dense training 中 easy negatives 数量巨大，主导 CE loss 和梯度 |
| DeepLabv3+ | decoder 可以提升边界 | spatial pyramid 与 encoder-decoder 分别解决上下文和边界，应该系统融合 |
| HRNet | 高分辨率有用 | 主流 high→low→high 的路径本身不适合位置敏感任务 |

一个强问题通常有三个特点：

1. **它来自领域主流方法内部**，不是随便找一个缺点；
2. **它解释了为什么已有方法难以继续提升**；
3. **它自然引出你的方法，而不是强行铺垫。**

### 7.2 共同点二：核心思想都能一句话说清

| 论文 | 一句话核心思想 |
|---|---|
| Faster R-CNN | 用 RPN 在共享卷积特征上生成 proposals，使 proposal 几乎免费 |
| DeepLab | 用 atrous convolution 控制分辨率，用 ASPP 捕获尺度，用 CRF 修边界 |
| Focal Loss | 用难度相关调制项降低 easy examples 的 loss，让 dense detector 聚焦 hard examples |
| DeepLabv3+ | 将 DeepLabv3 的多尺度 encoder 与简单 decoder 结合，兼顾上下文和边界 |
| HRNet | 始终保持高分辨率分支，并反复融合多分辨率信息 |

如果你的论文核心思想不能一句话讲清，通常说明：

- 问题定义还不够清楚；
- 方法模块太散；
- 缺少一个统一概念；
- contribution list 只是组件罗列。

### 7.3 共同点三：图都承担“论证功能”

这些论文的图不是装饰。

| 论文 | 关键图的功能 |
|---|---|
| Faster R-CNN Figure 1 | 说明 anchor 是第三种多尺度方案：reference pyramid |
| Faster R-CNN Figure 2 | 说明 RPN 是统一检测网络中的 attention-like module |
| DeepLab atrous/ASPP 图 | 说明 rate 如何改变采样和 FOV，ASPP 如何并行多尺度 |
| Focal Loss Figure 1 | 直接可视化 $\gamma$ 如何压低 easy examples loss |
| Focal Loss Figure 2 | 在 speed-accuracy 平面证明 RetinaNet 是 upper envelope |
| DeepLabv3+ Figure 1/2 | 对比 SPP、encoder-decoder、DeepLabv3+ 信息流 |
| HRNet Figure 1/2/3 | 对比 high→low→high 与 high maintained，并展示 fusion |

T-PAMI 论文里的好图应该回答一个问题：

> 这张图如果删掉，论文的论证会不会变弱？

如果不会，图就不够重要。

### 7.4 共同点四：实验都围绕 claim 设计

这五篇论文都不是单纯堆 SOTA 表，而是把实验设计成一个逻辑链。

| claim 类型 | 对应实验 |
|---|---|
| 速度瓶颈被解决 | runtime、FPS、proposal time、end-to-end time |
| 模块有效 | ablation before/after module |
| 参数选择合理 | sensitivity analysis |
| 机制符合直觉 | visualization、loss curve、feature/boundary/proposal 展示 |
| 方法不是 dataset-specific | 多数据集、多任务验证 |
| 方法比强 baseline 好 | 与当时 SOTA 公平比较 |

---

## 8. 差异：五种不同的论文叙事范式

### 8.1 Faster R-CNN vs Focal Loss：系统瓶颈 vs 训练瓶颈

这两篇都是检测论文，但叙事完全不同。

| 维度 | Faster R-CNN | Focal Loss |
|---|---|---|
| 问题位置 | inference system pipeline | training objective / sample imbalance |
| 关键矛盾 | proposal module 与 detector 分离 | easy negatives dominate dense training |
| 方法形态 | RPN + anchors + shared conv | loss reshaping + RetinaNet |
| 数学重点 | multi-task loss / bbox regression | CE 到 FL 的推导 |
| 实验重点 | speed + proposal quality + detection mAP | loss ablation + speed-accuracy curve |

写作启发：

- 如果你的贡献改变 pipeline，学 Faster R-CNN；
- 如果你的贡献改变训练信号，学 Focal Loss。

### 8.2 DeepLab vs DeepLabv3+：问题分解 vs 范式融合

这两篇同属 DeepLab 系列，但叙事重心不同。

| 维度 | DeepLab | DeepLabv3+ |
|---|---|---|
| 问题定位 | dense prediction 三大挑战 | 两类 segmentation architecture 的互补性 |
| 方法结构 | atrous + ASPP + CRF | DeepLabv3 encoder + simple decoder + separable conv |
| 数学重点 | atrous conv + CRF energy | atrous/separable conv 操作和 output stride trade-off |
| 实验重点 | 模块逐项提升、多数据集 | decoder/backbone/design choice 消融 |

写作启发：

- 如果你提出的是多模块系统，学 DeepLab 的三挑战结构；
- 如果你是在已有范式上融合改进，学 DeepLabv3+ 的互补性叙事。

### 8.3 HRNet vs DeepLabv3+：范式反转 vs 范式组合

| 维度 | HRNet | DeepLabv3+ |
|---|---|---|
| 叙事力度 | 改变主流 representation path | 组合两个成熟范式 |
| 核心命题 | 不要先降采样再恢复 | 上下文和边界需要结合 |
| 验证范围 | 多任务 backbone 验证 | 语义分割任务内系统验证 |
| 公式重点 | 多分辨率拓扑/fusion | 模块操作和计算 trade-off |

写作启发：

- 如果你能反转主流假设，要大胆写成 paradigm shift；
- 如果你只是组合优势，要写清楚互补逻辑和设计消融。

---

## 9. 数学推导方式的横向比较

### 9.1 四类数学写法

#### 类型一：训练目标定义型

代表：Faster R-CNN。

特点：公式直接定义训练目标、样本规则、回归目标。

适合：检测、匹配、tracking、proposal、retrieval、registration。

写法模板：

$$
L = L_{task1} + \lambda L_{task2}
$$

然后解释：

- 哪些样本参与哪个项；
- 每个项如何归一化；
- $\lambda$ 如何设置；
- label assignment 如何定义。

#### 类型二：机制解释型

代表：DeepLab atrous convolution。

特点：公式解释一个操作如何改变采样、感受野、分辨率。

适合：convolution variant、attention variant、sampling、warping、fusion、deformation。

写法模板：

$$
 y[i] = \sum_k x[i + \Delta(k)] w[k]
$$

然后解释：

- 当 $\Delta(k)=k$ 时退化为什么；
- 当加入 rate/offset/attention 后改变了什么；
- 参数量和计算量如何变化。

#### 类型三：loss 推导型

代表：Focal Loss。

特点：从经典 loss 出发，逐步加入修改项。

适合：classification imbalance、metric learning、contrastive learning、segmentation loss、robust loss。

写法模板：

$$
L_{base} \rightarrow L_{weighted} \rightarrow L_{proposed}
$$

每一步都回答：

- 为什么 baseline 不够；
- 新因子解决什么；
- 极端情况下如何退化；
- 超参数如何解释。

#### 类型四：架构拓扑形式化型

代表：HRNet。

特点：用索引、集合、映射函数描述多分支结构。

适合：backbone、multi-scale network、graph network、multi-modal architecture、encoder-decoder。

写法模板：

$$
R_o^r = \sum_s f_{sr}(R_i^s)
$$

然后解释 $f_{sr}$ 的三种情况：identity、downsample、upsample。

---

### 9.2 好公式的五条标准

1. **从读者熟悉的对象出发**：CE、standard convolution、ResNet、FPN、encoder-decoder。
2. **每次只引入一个变化**：不要一口气把所有符号都抛出来。
3. **必须说明退化情形**：例如 $\gamma=0$ 退化为 CE，$r=1$ 退化为 standard convolution。
4. **必须连接实现**：公式中的 mask、label、normalization、sampling 都要能在代码中找到对应。
5. **必须服务于主张**：不要写与 claim 无关的公式。

### 9.3 常见失败写法

#### 失败写法一：公式复杂但不解释

```text
We define the final objective as Eq. (7).
```

然后没有说明每一项的作用。

改法：

```text
The first term enforces ..., the second term penalizes ..., and the third term regularizes .... Notice that when λ=0, the objective reduces to ....
```

#### 失败写法二：loss 直接最终形态

不要一上来写：

$$
L = -\alpha(1-p)^\gamma \log p + \beta \cdots
$$

而应该像 Focal Loss：

```text
We start from CE. CE treats all examples according to confidence but not according to their relative abundance. α-balanced CE addresses class frequency, but not easy/hard imbalance. We therefore introduce a modulating factor ...
```

#### 失败写法三：架构只能靠图理解

很多架构论文只有一个大图，没有形式化描述。审稿人会觉得不可复现。

改法：像 HRNet 一样给出：

- stage 定义；
- branch/resolution 定义；
- fusion 函数定义；
- head 定义；
- complexity 说明。

---

# 第三部分：T-PAMI 论文写作指南

---

## 10. T-PAMI 论文与会议论文的根本区别

### 10.1 T-PAMI 不是“加长版 CVPR/ICCV/ECCV”

很多人写 T-PAMI 扩展版时，只做三件事：

1. 增加 related work；
2. 多加几张实验表；
3. 把方法细节写长。

这通常不够。T-PAMI 更看重：

- 问题定义是否成熟；
- 方法机制是否讲透；
- 理论/形式化/分析是否更完整；
- 实验是否覆盖足够广；
- 失败案例和局限性是否诚实；
- 与领域脉络的关系是否讲清楚；
- 是否能成为后续工作引用的“完整版本”。

### 10.2 T-PAMI 应该补什么

| 部分 | 会议论文常见状态 | T-PAMI 需要补足 |
|---|---|---|
| Introduction | 只讲动机和贡献 | 更完整地讲领域矛盾、方法定位、扩展内容 |
| Related Work | 简短列表 | taxonomy 化，按技术问题组织 |
| Method | 重点讲核心模块 | 补完整 derivation、implementation variants、complexity |
| Experiments | 主结果 + 少量消融 | 多数据集、多任务、更多 ablation、sensitivity、fairness |
| Discussion | 几乎没有 | 局限性、失败案例、适用边界、未来方向 |
| Reproducibility | 简略训练设置 | 数据、schedule、batch、augmentation、hardware、code details |

---

## 11. T-PAMI 论文整体结构模板

下面是一套比较稳的 T-PAMI 结构。

```markdown
# Title

## Abstract

## 1. Introduction
1. Field progress
2. Remaining structural problem
3. Key observation
4. Proposed method overview
5. Contributions
6. Extension over conference version, if applicable

## 2. Related Work
2.1 Line of work A
2.2 Line of work B
2.3 Line of work C
2.4 Difference from ours

## 3. Preliminaries / Problem Formulation
3.1 Task definition
3.2 Baseline formulation
3.3 Limitations of baseline

## 4. Method
4.1 Overview
4.2 Core module / formulation
4.3 Training objective
4.4 Inference procedure
4.5 Complexity analysis
4.6 Implementation details

## 5. Experiments
5.1 Datasets and metrics
5.2 Implementation details
5.3 Main comparison
5.4 Ablation studies
5.5 Sensitivity analysis
5.6 Efficiency analysis
5.7 Qualitative results
5.8 Failure cases and discussion

## 6. Broader Analysis / Applications / Extensions

## 7. Conclusion
```

不是每篇都必须有 Preliminaries 或 Broader Analysis，但 T-PAMI 论文通常需要比会议论文更强的结构层次。

---

## 12. 标题怎么写

### 12.1 好标题的三种类型

#### 类型一：系统目标型

适合系统论文。

```text
Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks
```

模板：

```text
[System Name]: Towards [Goal] with [Core Mechanism]
```

#### 类型二：核心机制型

适合 loss/objective/operator。

```text
Focal Loss for Dense Object Detection
```

模板：

```text
[Core Method] for [Task / Setting]
```

#### 类型三：表示学习型

适合 backbone/framework。

```text
Deep High-Resolution Representation Learning for Visual Recognition
```

模板：

```text
[Core Representation] Learning for [Broad Task Family]
```

### 12.2 不推荐的标题

```text
A Novel Efficient Robust Multi-scale Attention Network for Accurate Visual Recognition
```

问题：

- novel、efficient、robust、accurate 都是空泛形容词；
- 没有说明具体问题；
- 没有说明核心机制；
- 像普通 workshop paper。

---

## 13. Abstract 怎么写

### 13.1 四句式摘要模板

一个强 T-PAMI 摘要可以按四层写：

#### 第 1 层：领域背景 + 结构性问题

```text
Recent methods have achieved strong performance on ..., but they still suffer from ...
```

更高级的写法：

```text
As ... becomes increasingly effective, ... emerges as the new bottleneck.
```

#### 第 2 层：核心观察

```text
Our key observation is that ...
```

或者：

```text
We show that this limitation can be addressed by ...
```

#### 第 3 层：方法机制

```text
Based on this observation, we propose ..., which consists of ...
```

注意不要堆太多模块。每个模块最好接一个功能动词。

#### 第 4 层：证据和影响

```text
Extensive experiments on ... demonstrate that ...
```

最好包括：

- 主数据集；
- 主指标；
- 与 SOTA 比较；
- 速度/复杂度；
- 代码或影响。

### 13.2 Abstract 写作模板

```text
[Background]. However, [structural limitation].
In this paper, we [key contribution] based on the observation that [key insight].
The proposed [method name] [mechanism 1], [mechanism 2], and [mechanism 3].
Extensive experiments on [datasets/tasks] show that [main results], while [efficiency/simplicity/generalization].
```

### 13.3 Abstract 常见问题

| 问题 | 表现 | 修改方式 |
|---|---|---|
| 一上来就 propose | 没有问题背景 | 先写领域矛盾 |
| 贡献堆叠 | A、B、C、D 全塞进去 | 每个贡献对应一个功能 |
| 结果空泛 | “outperforms SOTA” | 写具体数据集、指标、速度 |
| 没有机制 | 只说效果好 | 写 why/how |

---

## 14. Introduction 怎么写

### 14.1 推荐的六段式结构

#### 第 1 段：领域进展

目标：让读者知道你站在哪条技术线上。

示例逻辑：

```text
Deep networks have significantly advanced [task].
Recent methods based on [paradigm] achieve strong performance by [mechanism].
```

不要一开始就贬低前人。

#### 第 2 段：核心矛盾

目标：提出一个结构性问题。

好的矛盾例子：

- detector 变快后 proposal 成为瓶颈；
- classification invariance 损害 dense prediction；
- one-stage detector 被 easy negatives 主导；
- high-resolution task 却依赖 low-resolution representation。

写法模板：

```text
However, despite these advances, [core limitation] remains unresolved.
This limitation is particularly problematic because ...
```

更强写法：

```text
Ironically, the very design that enables ... also leads to ...
```

#### 第 3 段：为什么已有方法不够

不要把 related work 全塞在 Introduction，但要简单说明主流解决方案为什么不足。

写法模板：

```text
A straightforward solution is to ..., but this ignores ...
Another line of work ..., however, it requires ...
```

这一段的作用是排除显然替代方案。

#### 第 4 段：核心观察

这是 Introduction 的灵魂。

写法模板：

```text
Our key observation is that ...
```

或者：

```text
We revisit this problem from the perspective of ...
```

核心观察必须简单、有力、可记忆。

#### 第 5 段：方法概述

只讲主线，不讲实现细节。

写法模板：

```text
Motivated by this observation, we propose [method].
The method consists of [component 1] for ..., [component 2] for ..., and [component 3] for ....
```

#### 第 6 段：贡献列表

贡献列表不要超过 5 条。每条贡献要能被实验验证。

推荐写法：

```markdown
In summary, our contributions are:
- We identify ... as a key bottleneck in ...
- We propose ..., which ...
- We develop ..., enabling ...
- We provide extensive experiments on ..., demonstrating ...
```

不要写：

```text
We propose a novel module.
We achieve SOTA.
```

太泛。

### 14.2 Introduction 的叙事模板

```mermaid
flowchart TD
    A[Field progress] --> B[New bottleneck / unresolved conflict]
    B --> C[Limitations of obvious solutions]
    C --> D[Key observation]
    D --> E[Proposed method]
    E --> F[Contributions and results]
```

### 14.3 Introduction 的高质量句式库

#### 引出进展

```text
Recent advances in ... have been largely driven by ...
```

```text
The success of ... has significantly improved ...
```

#### 引出矛盾

```text
However, this progress exposes a new bottleneck: ...
```

```text
Despite its effectiveness, this paradigm suffers from ...
```

```text
The key challenge lies in ...
```

#### 排除简单方案

```text
A straightforward remedy is ..., but it fails to exploit ...
```

```text
Although ... can alleviate this issue, it introduces ...
```

#### 提出观察

```text
Our key observation is that ...
```

```text
We observe that ... can be reformulated as ...
```

#### 提出方法

```text
Motivated by this, we introduce ...
```

```text
To this end, we design ...
```

---

## 15. Related Work 怎么写

### 15.1 Related Work 不是文献流水账

错误写法：

```text
Method A did ..., Method B did ..., Method C did ..., Method D did ...
```

这种写法的问题是：读者看完不知道你的工作处在什么位置。

正确写法是 taxonomy：

- 按问题分类；
- 按技术路线分类；
- 按假设分类；
- 按与本文关系分类。

### 15.2 五篇论文的 related work 组织方式

| 论文 | Related Work 分类方式 |
|---|---|
| Faster R-CNN | object proposals、deep networks for detection、shared computation |
| DeepLab | classical segmentation、DCNN segmentation、CRF/structured prediction、多尺度 |
| Focal Loss | classic detectors、two-stage detectors、one-stage detectors、class imbalance |
| DeepLabv3+ | spatial pyramid pooling、encoder-decoder、depthwise separable convolution |
| HRNet | low-resolution representation learning、high-resolution recovering、high-resolution maintaining、multi-scale fusion |

HRNet 的 taxonomy 特别值得学：

```text
learning low-resolution representations
recovering high-resolution representations
maintaining high-resolution representations
```

这三个类别本身就把 HRNet 的位置凸显出来了：

> 我们不是 learning low-resolution，也不是 recovering high-resolution，而是 maintaining high-resolution。

### 15.3 Related Work 每小节的推荐结构

每个 related work 小节可以这样写：

```text
This line of work aims to ...
Representative methods include ...
These methods are effective in ..., but they typically ...
In contrast, our method ...
```

其中最后一句很关键：必须把文献综述落到你的方法差异上。

### 15.4 Related Work 的常见错误

| 错误 | 说明 | 改法 |
|---|---|---|
| 只罗列论文 | 没有分类 | 按技术路线分小节 |
| 只说别人缺点 | 显得不公平 | 先承认贡献，再说限制 |
| 和本文无关 | 堆引用 | 只保留能定位本文的工作 |
| 最后不收束 | 读者不知道差异 | 每节结尾写 In contrast |

---

## 16. Method 部分怎么写

### 16.1 Method 的基本原则

Method 不是代码说明书，而是方法论证。每个模块都应该按以下顺序写：

```text
为什么需要它 → 它是什么 → 如何形式化 → 如何实现 → 它如何解决问题
```

### 16.2 推荐的 Method 三明治结构

对每个核心模块，用这个结构：

#### 1. Intuition

先用自然语言说动机。

```text
The purpose of this module is to ...
```

#### 2. Formulation

给出公式或结构定义。

```text
Formally, given ..., we compute ...
```

#### 3. Implementation and discussion

解释实现细节、特殊情况、复杂度。

```text
In practice, we implement ...
When ..., the formulation reduces to ...
This design introduces negligible overhead because ...
```

### 16.3 Method Overview 很重要

方法部分开头最好有 Overview。它的作用是给读者地图。

推荐结构：

```text
Figure X gives an overview of our framework. The input ... first passes through ... . Then ... . Finally ... . The following subsections describe each component in detail.
```

不要一上来就进入某个模块细节。

### 16.4 对不同论文类型的 Method 写法

#### 系统型方法

学 Faster R-CNN：

- 先给整体 pipeline；
- 再讲每个模块；
- 再讲共享参数/训练策略；
- 最后讲 inference。

#### loss 型方法

学 Focal Loss：

- 先讲 baseline loss；
- 讲 baseline 的问题；
- 逐步推导新 loss；
- 分析参数；
- 给出和其他 loss/sampling 的关系。

#### 分割/多模块方法

学 DeepLab：

- 先列任务挑战；
- 每个挑战一个 subsection；
- 每个 subsection 有公式/图/解释；
- 最后讲组合系统。

#### backbone 方法

学 HRNet：

- 先讲 representation design；
- 再讲 stage/branch/fusion；
- 再讲 task-specific head；
- 再讲 complexity。

---

## 17. 数学推导怎么写

### 17.1 数学推导的核心目标

T-PAMI 的数学推导要达成四个目标：

1. **定义清楚**：读者知道每个符号是什么；
2. **关系清楚**：读者知道新方法和旧方法的关系；
3. **机制清楚**：读者知道公式为什么有效；
4. **实现清楚**：读者知道如何复现。

### 17.2 推荐推导路径

#### Step 1：从 baseline 开始

```text
We start from the standard formulation of ...
```

比如：

- CE；
- standard convolution；
- residual block；
- encoder-decoder；
- energy minimization；
- attention。

#### Step 2：指出 baseline 缺陷

```text
However, this formulation treats ... equally and therefore ...
```

#### Step 3：引入一个修改项

```text
We introduce ... to ...
```

#### Step 4：分析特殊情况

```text
When ..., the proposed formulation reduces to ...
```

#### Step 5：解释参数

```text
The parameter ... controls ...
```

#### Step 6：连接实验

```text
We study the effect of ... in Section ...
```

### 17.3 公式后的文字解释模板

写完公式后，不要直接跳下一段。可以这样解释：

```text
The first term encourages ..., while the second term penalizes ....
The indicator ... ensures that ... .
The normalization by ... makes the loss insensitive to ... .
When λ=0, the objective reduces to ... .
```

对于操作公式：

```text
The rate r controls ... . When r=1, this is equivalent to standard convolution. Increasing r enlarges the effective receptive field without increasing the number of parameters.
```

对于 fusion 公式：

```text
The transformation f_sr converts the representation from resolution s to resolution r. It is implemented as identity mapping, strided convolution, or bilinear upsampling depending on the relative resolutions.
```

### 17.4 公式编号和引用

T-PAMI 里公式编号要服务于后文引用。

- 核心定义要编号；
- 辅助解释可不编号；
- 后文实验或分析会引用的公式必须编号；
- 不要给每一个普通公式都编号。

### 17.5 数学符号命名建议

| 对象 | 常用符号 | 注意事项 |
|---|---|---|
| 输入图像 | $I$ 或 $x$ | 全文保持一致 |
| 特征 | $F$ 或 $X$ | 多尺度可用 $F^l$、$F_r$ |
| 预测概率 | $p$、$p_t$ | 分类任务要明确正负样本 |
| 标签 | $y$、$y_i$ | 说明取值范围 |
| loss | $L$ | 子项用 $L_{cls}$、$L_{reg}$ |
| 权重 | $\lambda$、$\alpha$ | 说明设置与敏感性 |
| 分辨率 | $r$、$s$、$l$ | 避免和 rate 混淆 |
| 映射函数 | $f$、$g$、$\phi$、$\psi$ | 每个函数要定义输入输出 |

---

## 18. 实验部分怎么写

### 18.1 实验不是结果堆砌，而是论证链

实验部分要回答五类问题：

1. **有效性**：整体是否优于强 baseline？
2. **必要性**：每个模块是否必要？
3. **鲁棒性**：超参数、数据集、backbone 改变后是否稳定？
4. **效率**：速度、显存、参数量、FLOPs 如何？
5. **机制**：可视化是否符合方法声称的机制？

### 18.2 推荐实验结构

#### 5.1 Datasets and Metrics

写清楚：

- 数据集名称；
- train/val/test split；
- evaluation metric；
- 是否使用 extra data；
- 是否使用 test-time augmentation。

#### 5.2 Implementation Details

T-PAMI 必须详细：

- backbone；
- initialization；
- optimizer；
- learning rate schedule；
- batch size；
- training iterations/epochs；
- input resolution；
- data augmentation；
- hardware；
- inference settings。

#### 5.3 Main Results

与 SOTA 比较时要说明公平性：

- 是否同 backbone；
- 是否同 data；
- 是否多尺度测试；
- 是否 ensemble；
- 是否 extra annotations。

#### 5.4 Ablation Studies

消融要围绕贡献：

| 贡献 | 必做消融 |
|---|---|
| 新 loss | CE / balanced CE / OHEM / proposed，参数 sensitivity |
| 新模块 | with/without module，不同设计 variants |
| 新架构 | branch、fusion、resolution、depth、width |
| 新系统 | separate vs joint，shared vs non-shared，post-processing vs no post-processing |

#### 5.5 Efficiency Analysis

至少包括：

- Params；
- FLOPs；
- FPS / ms per image；
- training memory；
- inference memory；
- hardware setting。

#### 5.6 Qualitative Results

不要只展示成功案例，还要展示：

- before/after；
- failure cases；
- hard examples；
- boundary/detail/proposal/attention 可视化；
- 与 baseline 的对照。

#### 5.7 Discussion

T-PAMI 建议加入讨论：

- 方法在哪些情况下失败；
- 计算代价在哪里；
- 是否依赖数据规模；
- 是否适用于其他任务；
- 未来如何扩展。

### 18.3 实验表格怎么写

#### 好表格的原则

1. 表名说清楚比较对象和数据集；
2. 分组清晰；
3. 最好用同一 backbone 公平比较；
4. 不要只 bold 自己方法；
5. 注释说明 extra data、multi-scale、ensemble；
6. 表后文字不要重复读表，而要解释现象。

#### 表后分析模板

```text
Table X shows that ... . Compared with ..., our method improves ... by ... . The gain is particularly large on ..., suggesting that ... . We also observe that ..., which validates our design choice in Section ... .
```

### 18.4 消融实验怎么写

消融实验的文字要回答“为什么”。

错误写法：

```text
Adding module A improves mIoU from 78.1 to 79.3.
```

更好写法：

```text
Adding module A improves mIoU from 78.1 to 79.3, with the largest gains on thin structures and small objects. This supports our hypothesis that A improves high-resolution spatial detail rather than merely increasing model capacity.
```

---

## 19. Figure 怎么设计

### 19.1 每篇论文的图形策略

| 图类型 | 代表论文 | 用途 |
|---|---|---|
| 范式对比图 | Faster R-CNN、HRNet、DeepLabv3+ | 让读者一眼看懂方法与主流范式不同 |
| 操作机制图 | DeepLab | 解释 atrous rate / ASPP |
| loss 曲线图 | Focal Loss | 解释参数如何改变 loss |
| speed-accuracy 图 | Focal Loss、Faster R-CNN | 证明系统 trade-off |
| qualitative before/after | DeepLab、DeepLabv3+ | 证明边界或视觉质量改善 |

### 19.2 T-PAMI 必备图

如果篇幅允许，建议包括：

1. **Overall framework figure**：总览；
2. **Core mechanism figure**：核心模块细节；
3. **Comparison with existing paradigm**：与主流方法对比；
4. **Ablation visualization**：模块前后效果；
5. **Failure cases**：失败案例。

### 19.3 图注怎么写

好的图注应该独立可读。

模板：

```text
Figure X. Overview of the proposed ... . Given ..., our method first ... . Then ... . Compared with ..., the proposed design ... .
```

不要只写：

```text
Figure X. Network architecture.
```

---

## 20. Contribution List 怎么写

### 20.1 好贡献的标准

每条贡献应该满足：

- 不是泛泛而谈；
- 可以被实验验证；
- 和前人差异清楚；
- 有方法或分析实体；
- 不重复。

### 20.2 推荐贡献结构

```markdown
Our contributions are summarized as follows:

- We identify [problem] as a key bottleneck/limitation in [setting], and provide an analysis showing that ...
- We propose [method], which [mechanism and advantage].
- We develop [training/inference/framework], enabling [capability].
- We conduct extensive experiments on [datasets/tasks], demonstrating [effectiveness/generalization/efficiency].
```

### 20.3 不推荐写法

```markdown
- We propose a novel network.
- We achieve state-of-the-art performance.
- We conduct extensive experiments.
```

问题：

- novel 不具体；
- SOTA 不是方法贡献；
- extensive experiments 是义务，不是贡献。

---

## 21. 如何写 T-PAMI 扩展版

如果你的论文是会议版扩展到 T-PAMI，建议在 Introduction 末尾明确写：

```text
This paper substantially extends our conference version in the following aspects: ...
```

### 21.1 可扩展内容清单

| 扩展方向 | 具体内容 |
|---|---|
| 方法扩展 | 新模块、新变体、新训练方式、新任务 head |
| 理论/分析 | 复杂度分析、梯度分析、误差分析、与已有方法联系 |
| 实验扩展 | 新数据集、新任务、新 baseline、更公平比较 |
| 消融扩展 | 参数敏感性、设计选择、失败设计 |
| 应用扩展 | 从 detection 到 instance segmentation，从 pose 到 segmentation |
| 复现扩展 | 代码、训练细节、模型 zoo、硬件设置 |
| 讨论扩展 | 局限性、失败案例、未来方向 |

### 21.2 什么不算充分扩展

- 只增加 related work；
- 只多跑一个 dataset；
- 只把 appendix 移到正文；
- 只增加图示；
- 只调参提高一点点结果。

T-PAMI 扩展要让审稿人感觉：

> 这是对该方法的完整、成熟、系统版本。

---

## 22. 针对不同类型论文的写作路线

### 22.1 如果你的论文是检测/分割系统

学习 Faster R-CNN + DeepLab。

写作路线：

```text
系统瓶颈/任务挑战 → 关键观察 → 多模块系统 → loss/训练 → 速度精度实验 → 消融 → 可视化
```

必须回答：

- 你的系统解决哪个瓶颈？
- 每个模块对应哪个问题？
- 模块之间是否共享信息/计算？
- 整体速度是否可接受？
- 相比强 baseline 是否公平？

### 22.2 如果你的论文是 loss/objective

学习 Focal Loss。

写作路线：

```text
现象 → 诊断 → baseline loss → 问题 → 新调制项 → 参数解释 → 干净平台验证
```

必须回答：

- 为什么已有 loss 不够？
- 新 loss 和已有 loss 的关系？
- 极端情况下退化为什么？
- 参数是否敏感？
- 是否只是调参？
- 是否在多个 backbone/dataset 上有效？

### 22.3 如果你的论文是 architecture/backbone

学习 HRNet。

写作路线：

```text
主流范式 → 范式缺陷 → 新信息流路径 → 结构形式化 → 多任务验证 → complexity discussion
```

必须回答：

- 你改变了哪条主流设计规则？
- 为什么这个设计适用于一类任务？
- 架构是否可形式化、可复现？
- 是否跨任务有效？
- 参数/FLOPs/显存是否公平？

### 22.4 如果你的论文是已有范式融合

学习 DeepLabv3+。

写作路线：

```text
两类方法 → 各自优势/不足 → 组合动机 → 轻量设计 → design choice ablation → SOTA
```

必须回答：

- 两类方法为什么互补？
- 你的组合是否最小且有效？
- 哪些设计选择关键？
- 是否只是增加参数？
- 是否提升速度/简洁性？

---

## 23. 审稿人视角：他们会问什么

### 23.1 对系统论文

审稿人会问：

- 你解决的瓶颈是否真实存在？
- 加速是否在公平硬件/实现下成立？
- 精度提升是否来自额外数据、backbone、训练技巧？
- 模块是否可以替换？
- 你的系统是否比已有 pipeline 更复杂？

### 23.2 对 loss 论文

审稿人会问：

- 这个 loss 是否只是已有 reweighting 的变体？
- 和 hard mining、class-balanced loss、Dice/IoU loss 是否比较充分？
- 参数是否敏感？
- 是否对 calibration 有影响？
- 是否只对某个数据集有效？

### 23.3 对 backbone 论文

审稿人会问：

- 参数量/FLOPs 是否公平？
- 是否只是因为模型更大？
- 多任务是否都用合理设置？
- 与强 backbone/FPN/UNet/Transformer 是否比较？
- memory cost 是否可接受？

### 23.4 对多模块论文

审稿人会问：

- 是否 ad-hoc？
- 每个模块是否必要？
- 模块之间是否有明确互补？
- 去掉某个模块会怎样？
- 设计选择有没有消融？

---

## 24. 写作检查清单

### 24.1 Introduction 检查

- [ ] 第一段是否承认领域已有进展？
- [ ] 是否提出一个结构性矛盾，而不是泛泛缺点？
- [ ] 是否排除了显而易见的替代方案？
- [ ] 是否有一句清楚的 key observation？
- [ ] 方法概述是否能在 1 段内讲清？
- [ ] contribution list 是否具体、可验证？

### 24.2 Method 检查

- [ ] 是否先给 overview？
- [ ] 每个模块是否有明确动机？
- [ ] 核心公式是否从 baseline 推导？
- [ ] 每个符号是否定义？
- [ ] 是否说明退化情况？
- [ ] 是否说明实现细节？
- [ ] 是否给出 complexity 或效率讨论？

### 24.3 Experiment 检查

- [ ] 是否有强 baseline？
- [ ] 是否说明公平设置？
- [ ] 是否有主结果、消融、敏感性、效率、可视化？
- [ ] 消融是否对应 contribution？
- [ ] 是否有跨数据集/跨任务验证？
- [ ] 是否有 failure cases 或局限性讨论？

### 24.4 T-PAMI 扩展检查

- [ ] 是否明确说明相比会议版的新增内容？
- [ ] 是否新增了实质方法或分析？
- [ ] 是否扩展了任务/数据集/应用？
- [ ] 是否补足了训练细节和复现信息？
- [ ] 是否加入更完整的 discussion？

---

# 第四部分：可直接套用的写作模板

---

## 25. 摘要模板

```text
Recent advances in [task] have been largely driven by [dominant paradigm]. However, [structural limitation] remains a key bottleneck, especially when [important setting].

In this paper, we propose [method name], a [method type] that [core mechanism]. Our key observation is that [key insight]. Based on this observation, [method name] [component/mechanism 1], [component/mechanism 2], and [component/mechanism 3].

Extensive experiments on [datasets/tasks] demonstrate that our method [main result]. Compared with [strong baseline], our method [accuracy gain / speed gain / complexity benefit]. We further provide [ablation/analysis/code], showing that [main conclusion].
```

---

## 26. Introduction 模板

```markdown
## 1. Introduction

[Paragraph 1: Field progress]
Recent years have witnessed significant progress in [task]. Most successful methods are based on [dominant paradigm], which [how it works and why it succeeds].

[Paragraph 2: Structural limitation]
Despite these advances, [limitation] remains a critical challenge. This issue becomes more pronounced when [condition]. The reason is that [deeper explanation].

[Paragraph 3: Existing solutions and their limitations]
Several attempts have been made to address this issue by [strategy A] or [strategy B]. Although effective, these methods [limitation A] and [limitation B]. A straightforward solution is to [obvious solution], but it fails to [why insufficient].

[Paragraph 4: Key observation]
Our key observation is that [insight]. This suggests that [reformulation/new direction].

[Paragraph 5: Proposed method]
Motivated by this observation, we propose [method]. The proposed method consists of [component 1], [component 2], and [component 3]. [One sentence explaining how they work together].

[Paragraph 6: Contributions]
In summary, our contributions are:
- We identify [problem] as ...
- We propose [method], which ...
- We develop [mechanism/training/inference], enabling ...
- We conduct extensive experiments on ..., demonstrating ...
```

---

## 27. Method 模板：loss 论文

```markdown
## 3. Proposed Loss

### 3.1 Revisiting the Baseline Loss
We start from the standard [loss], defined as

$$
L_{base}=...
$$

where ... . This formulation has been widely used because ... . However, in [our setting], it suffers from ... .

### 3.2 Proposed Reweighting / Modulation
To address this issue, we introduce ... :

$$
L_{proposed}=...
$$

The term ... controls ... . When ..., the proposed loss reduces to ... . When ..., it behaves as ... .

### 3.3 Discussion
The proposed loss differs from [related loss] in that ... . It can be implemented by ... and introduces negligible computational overhead. We study the effect of ... in Section ... .
```

---

## 28. Method 模板：架构论文

```markdown
## 3. Method

### 3.1 Overview
Figure X illustrates the proposed architecture. Given an input image $I$, the network first ..., then ..., and finally ... .

### 3.2 Multi-resolution Representation
Let $F_s^r$ denote the representation at stage $s$ and resolution $r$. The network maintains ... .

### 3.3 Cross-resolution Fusion
The fusion module aggregates information across resolutions:

$$
F_o^r = \sum_s f_{sr}(F_i^s)
$$

where $f_{sr}$ is implemented as ... when ..., ... when ..., and ... when ... . This design allows ... .

### 3.4 Task-specific Head
For [task], we use ... . For [task], we use ... .

### 3.5 Complexity
Compared with [baseline], the proposed architecture introduces ... parameters and ... FLOPs. The runtime is ... .
```

---

## 29. Experiment 模板

```markdown
## 5. Experiments

### 5.1 Datasets and Metrics
We evaluate our method on ... . The metric is ... .

### 5.2 Implementation Details
We use ... backbone. Models are trained with ... optimizer, batch size ..., learning rate schedule ..., and data augmentation ... .

### 5.3 Main Results
Table X compares our method with state-of-the-art methods. Our method achieves ... .

### 5.4 Ablation Studies
We ablate the proposed components in Table Y. Removing ... leads to ..., demonstrating ... .

### 5.5 Sensitivity Analysis
We study the effect of ... . The results show that ... .

### 5.6 Efficiency Analysis
Table Z reports parameters, FLOPs, memory, and runtime. Our method ... .

### 5.7 Qualitative Results and Failure Cases
Figure X shows ... . We also observe failure cases when ... .
```

---

# 第五部分：从五篇论文提炼出的 T-PAMI 写作原则

---

## 30. 十条总原则

### 原则 1：先写矛盾，再写方法

不要用“we propose a novel module”开头。先让读者相信问题真的重要。

### 原则 2：核心观察必须一句话讲清

Faster R-CNN：proposal 可以共享 detector 的卷积特征。  
Focal Loss：dense detector 训练被 easy negatives 主导。  
HRNet：位置敏感任务应该持续保持高分辨率。

你的论文也需要这样一句话。

### 原则 3：模块必须有问题位置

多模块论文最怕 ad-hoc。每个模块都要对应一个明确挑战。

### 原则 4：公式要从 baseline 推导

不要直接抛最终公式。读者需要知道你改了什么、为什么改。

### 原则 5：图要解释范式差异

最重要的图应该让读者一眼看懂你的方法和现有方法哪里不同。

### 原则 6：实验要围绕 claim，而不是围绕表格

每个 claim 都应该有对应实验。没有实验支撑的 claim 不要写太满。

### 原则 7：消融要验证假设

消融不是机械地 remove module，而是验证你的核心判断。

### 原则 8：效率分析不能缺

视觉论文尤其是检测、分割、backbone，必须报告速度、参数、FLOPs、显存或至少其中几项。

### 原则 9：T-PAMI 要有完整性

比会议版多的不只是结果，而是更完整的问题定义、方法分析、实验覆盖和局限讨论。

### 原则 10：结论要回到领域路径

好的结论不是“我们取得 SOTA”，而是说明方法改变了什么思路。例如 HRNet 结论鼓励为特定视觉问题直接设计架构，而不是修补低分辨率网络。

---

## 31. 最终建议：如何把自己的论文改成 T-PAMI 风格

你可以按下面顺序重写自己的论文。

### 第一步：写一句核心矛盾

格式：

```text
Although [existing paradigm] has achieved [success], it suffers from [structural limitation] because [reason].
```

如果这句话写不出来，不要急着写方法。

### 第二步：写一句核心观察

格式：

```text
Our key observation is that [simple but powerful insight].
```

这句话应该能解释你的方法为什么自然。

### 第三步：重组 contribution list

把“模块列表”改成“问题—机制—证据”。

### 第四步：重写 Method

每个模块按：

```text
动机 → 定义 → 公式/图 → 实现 → 讨论
```

### 第五步：重排实验

不要先放 SOTA 大表。先问：

- 哪个实验证明核心矛盾？
- 哪个实验证明核心机制？
- 哪个实验证明每个模块？
- 哪个实验证明效率？
- 哪个实验证明泛化？

### 第六步：补讨论

写清楚：

- 方法适用边界；
- 失败案例；
- 计算代价；
- 与其他范式的关系；
- 未来工作。

---

## 32. 一句话总结

这五篇论文共同展示了一种高水平视觉论文写法：

> **先用领域矛盾建立必要性，再用一个简单而有解释力的核心机制建立方法，接着用清晰公式保证可复现，最后用围绕主张设计的系统实验完成闭环。**

对于 T-PAMI 来说，最重要的不是“结果更高一点”，而是让读者相信：

1. 你解决的问题是领域中的真实问题；
2. 你的方法是从这个问题自然推导出来的；
3. 你的数学定义足够清楚；
4. 你的实验完整支撑了每个 claim；
5. 你的工作对后续研究有可复用的思想、结构或工具。

---

# 附录 A：五篇论文的快速复盘卡片

## A.1 Faster R-CNN

- **论文类型**：系统瓶颈驱动型。
- **核心矛盾**：proposal 成为检测系统瓶颈。
- **核心观察**：detector 的卷积特征也可用于 proposal。
- **关键机制**：RPN、anchor、multi-task loss、shared conv。
- **公式作用**：定义 RPN 训练目标和 bbox 回归。
- **实验重点**：proposal quality、runtime、VOC/COCO、training strategies。
- **写作可学**：把工程瓶颈写成算法结构贡献。

## A.2 DeepLab

- **论文类型**：问题分解型。
- **核心矛盾**：classification invariance 与 dense prediction localization 冲突。
- **核心挑战**：feature resolution、多尺度、边界定位。
- **关键机制**：atrous convolution、ASPP、fully connected CRF。
- **公式作用**：解释采样、感受野、CRF 边界约束。
- **实验重点**：模块消融、多数据集、before/after CRF。
- **写作可学**：多模块系统必须先拆任务挑战。

## A.3 Focal Loss / RetinaNet

- **论文类型**：训练机制诊断型。
- **核心矛盾**：one-stage detector 快但精度落后。
- **核心诊断**：dense training 被 easy negatives 主导。
- **关键机制**：$(1-p_t)^\gamma$ down-weight easy samples。
- **公式作用**：从 CE 平滑推导到 FL。
- **实验重点**：loss ablation、$\gamma/\alpha$ sensitivity、speed-accuracy curve。
- **写作可学**：简单方法必须配强诊断。

## A.4 DeepLabv3+

- **论文类型**：范式融合改进型。
- **核心矛盾**：spatial pyramid 有上下文，encoder-decoder 有边界，二者互补。
- **关键机制**：DeepLabv3 encoder、simple decoder、Xception、atrous separable conv。
- **公式作用**：解释 output stride、separable conv 计算优势、信息流。
- **实验重点**：decoder design、backbone、OS、separable conv。
- **写作可学**：改进型论文要证明组合不是 ad-hoc。

## A.5 HRNet

- **论文类型**：主流假设反转型。
- **核心矛盾**：位置敏感任务不应依赖 low-resolution representation recovery。
- **核心观察**：保持高分辨率并反复融合多分辨率信息。
- **关键机制**：parallel streams、repeated multi-resolution fusion、HRNetV1/V2/V2p。
- **公式作用**：形式化 stage/stream/fusion。
- **实验重点**：pose/seg/det 多任务、resolution/fusion 消融、complexity。
- **写作可学**：backbone 论文要写成 representation paradigm。

---

# 附录 B：常用英文表达替换表

| 不推荐 | 推荐 |
|---|---|
| We propose a novel method. | We address this limitation by introducing ... |
| The method is effective. | The improvement mainly comes from ..., as verified by ... |
| Existing methods are bad. | Existing methods are effective in ..., but they typically ... |
| We add module A. | Module A is designed to ... |
| We conduct many experiments. | Extensive experiments on ... validate ... |
| Our method achieves SOTA. | Our method improves over ... by ..., while reducing ... |
| This is because ... | This suggests that ... / This validates our hypothesis that ... |

---

# 附录 C：投稿前最后 30 个问题

1. 我的论文是否有一句清晰的核心矛盾？
2. 我的核心观察是否足够简单？
3. Introduction 是否自然引出方法？
4. Related Work 是否按 taxonomy 组织？
5. 每个模块是否对应一个问题？
6. 每个公式是否都有文字解释？
7. 是否说明了公式退化情况？
8. 是否说明超参数含义？
9. 是否有总览图？
10. 总览图是否体现与已有范式差异？
11. 是否有核心机制图？
12. 是否有主结果表？
13. baseline 是否足够强？
14. 比较是否公平？
15. 是否报告 extra data / multi-scale / ensemble？
16. 是否有消融实验？
17. 消融是否对应 contribution？
18. 是否有参数敏感性？
19. 是否有速度/参数/FLOPs/显存？
20. 是否有 qualitative results？
21. 是否有 failure cases？
22. 是否解释失败原因？
23. 是否跨数据集验证？
24. backbone 是否多样？
25. 是否说明 implementation details？
26. T-PAMI 扩展是否实质充分？
27. 结论是否回到领域问题？
28. 摘要是否包含问题、方法、机制、证据？
29. contribution list 是否具体？
30. 审稿人能否在 5 分钟内理解本文主张？

---

# 附录 D：源文件说明

本文档基于以下上传论文进行分析：

| 文件 | 论文 |
|---|---|
| `1506.01497v3.pdf` | Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks |
| `1606.00915v2.pdf` | DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs |
| `1708.02002v2.pdf` | Focal Loss for Dense Object Detection |
| `1802.02611v3.pdf` | Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation / DeepLabv3+ |
| `1908.07919v2.pdf` | Deep High-Resolution Representation Learning for Visual Recognition / HRNet |

