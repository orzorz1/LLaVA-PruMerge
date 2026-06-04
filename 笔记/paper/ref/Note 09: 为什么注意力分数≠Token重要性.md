# Note 09: 为什么注意力分数≠Token重要性

上一篇梳理动态KV方法时，很多路线都会用注意力分数判断历史token的价值。它来自模型内部，获取便宜，也能直观看出模型在某一步看向哪里。但注意力分数只能作为起点，不能直接等同于token重要性。它记录的是过去某次计算里被分配了多少注意力，而动态KV真正关心的是：这个token未来会不会被需要，删掉它是否会改变输出，保留或读取它在系统上是否划算。
	
第一个问题是，重要性会随查询改变。一个token当前低分，只说明它和当前查询相关性弱，不代表后续没用。长输出和多步推理里，模型可能先搭框架，再展开内容，最后回到某个细节证据或约束。某个证据token在早期几乎没被关注，后面可能变成关键依据。
	
第二个问题是，被看见不等于有贡献。注意力分数反映读取强度，不代表因果影响。结构性token可能高分但删除后答案几乎不变；关键事实token可能低分但删除后输出明显改变。真正的贡献要看移除后结果是否变化，但这种反事实判断更适合离线评估，在线解码通常只能用低成本代理信号近似。
	
第三个问题是，不同层和不同头的注意力不能简单相加。不同层、不同头可能分别处理位置、格式、实体、证据等不同功能。粗暴求和会混合结构性信号和任务性信号，更稳的做法是按层分配预算、按头独立评分，或者学习不同层和头的权重。(这一点做CV的同学应该会比较熟悉:))
	
第四个问题是，预填充阶段的判断会遇到查询漂移。预填充后筛出的压缩缓存，本质上是基于早期查询需求做出的静态选择；长输出会让后续查询方向改变，原本被丢弃的历史片段可能变成关键证据。当前查询相关性只能近似短程趋势，不能可靠预知长程回看需求。
	
第五个问题是，token 重要性还要经过系统代价。一个token有用，不代表单独读取它一定划算。高分token如果分散在很多页里，逐个读取可能抵消理论收益；有时连续读取一整块，即使多读少量低分token，也比精确读取几个分散token更快。
	
所以，更好的KV决策需要叠加四类信号：注意力分数提供历史读取强度，当前/短程查询相关性判断近期可能需要什么，离线因果校准帮助修正重要性代理，系统代价评估读取方式是否真正带来收益。动态 KV 的难点不是找最高分token，而是在有限预算下判断哪些历史未来可能有价值、对结果有影响，并且值得系统实际读取。

<img src="https://raw.githubusercontent.com/orzorz1/TyporaImg/master/img/image-20260529104344554.png" alt="image-20260529104344554" style="zoom:25%;" /><img src="https://raw.githubusercontent.com/orzorz1/TyporaImg/master/img/image-20260529104351851.png" alt="image-20260529104351851" style="zoom:25%;" /><img src="https://raw.githubusercontent.com/orzorz1/TyporaImg/master/img/image-20260529104417371.png" alt="image-20260529104417371" style="zoom:25%;" /><img src="https://raw.githubusercontent.com/orzorz1/TyporaImg/master/img/image-20260529104656349.png" alt="image-20260529104656349" style="zoom:25%;" />

<img src="https://raw.githubusercontent.com/orzorz1/TyporaImg/master/img/image-20260529104741907.png" alt="image-20260529104741907" style="zoom:25%;" /><img src="https://raw.githubusercontent.com/orzorz1/TyporaImg/master/img/image-20260529104806286.png" alt="image-20260529104806286" style="zoom:25%;" />

<img src="https://raw.githubusercontent.com/orzorz1/TyporaImg/master/img/image-20260529104321760.png" style="zoom:25%;" />



## 值得借鉴的点
被看见不等于有贡献
这篇笔记最强的一点是区分了“读取强度”和“因果贡献”：第 7 行 (line 7)。
这和你现在的故事线高度一致。你可以把它平移成：
attention / saliency score 反映的是模型当前看向哪里，不等于这个视觉 token 对回答当前问题真的有保留价值。
这正好支撑你从 heuristic ranking 转向 counterfactual selection。

重要性依赖查询，而不是静态属性
第 5 行 (line 5) 说得很准：低分只表示“当前查询下相关性弱”，不代表后续没用。
在你的论文里可以改写成：
视觉 token 的价值是 question-conditioned 的，而不是图像中静态固定的。
这能支撑你 introduction 里“为什么不能只按全局显著性剪枝”。

单一注意力汇总会混合不同功能信号
第 9 行 (line 9) 提到不同层、不同头承载的位置、格式、实体、证据信号不同，粗暴求和会把结构性信号和任务性信号混在一起。
这和你现在讲的“启发式分数混合了语义相关性、显著性和冗余度”非常接近。
你不用照搬“层头加权”这件事，但可以借它来强化论证：
现有分数之所以不可靠，不只是因为 noisy，而是因为它们把本来不同性质的信号压进了一个 ranking score。

真正关心的是删掉后会不会改变结果
第 3 行 (line 3) 和 第 7 行 (line 7) 都在强调：真正的重要性不是“过去被分了多少注意力”，而是“删掉它是否影响输出”。
这几乎就是你 counterfactual 叙事的理论底层。
你不一定真能在线精确测“删掉后输出变化”，但可以说：
本文试图用 background-subtracted / counterfactual scoring 去逼近这种相对贡献，而不是直接采用原始注意力。

最高分 token 不等于最优子集
第 15 行 (line 15) 最后一句非常适合借鉴：难点不是找最高分 token，而是在预算下判断哪些 token 未来可能有价值、对结果有影响。
这和你现在强调的“ranking 和 subset selection 不是一回事”完全同构。
可以直接转成你论文里的方法动机：
问题不是找几个最高分 token，而是构造一个在有限 budget 下仍能支撑回答的紧凑 token subset。

哪些地方不能直接照搬
查询漂移 那段要谨慎
第 11 行 (line 11) 讨论的是长文本生成里的 query drift。
这在动态 KV 很关键，但在你这里不是最强论点。你的任务是视觉 token pruning，不是跨很长 decoding horizon 的历史缓存管理。
可以弱化成一句“token value is query-dependent and can change after context is updated”，但不要把 query drift 当主论据。

系统代价 这段不适合现在主线
第 13 行 (line 13) 讲的是系统读取代价。
这在 KV cache/page retrieval 很有意义，但你现在论文主线是 token selection 的语义正确性，不是 block-wise IO optimization。
除非你后面专门做 latency / memory layout 分析，否则这块不建议写进核心叙事。

最适合直接融进你论文的话
你现在最能借的，不是具体方法，而是这三句思想：
注意力分数反映的是模型当前读取了什么，不等于该 token 对当前问题真正有贡献。
token 重要性是问题条件下的相对属性，而不是静态显著性。
剪枝的关键不是找最高分 token，而是在有限预算下保留真正影响回答的紧凑 token 子集。
建议怎么用到你当前稿子里
Introduction 第三段
可以加强“heuristic metrics often entangle semantic relevance with visual saliency and redundancy”后面的论证，把“被看见不等于有贡献”融进去。

Method 动机段
可以把 counterfactual scoring 的动机写得更硬一些：
raw attention indicates readout intensity rather than answer-conditioned contribution.

讨论/局限性
如果你后面写 discussion，可以借这篇笔记的口径说：
counterfactual importance is still an approximation of true causal contribution, but it is a more task-aligned estimate than raw attention.

真正的 token 贡献可以用 removal-style counterfactual 来定义，但这类定义在线推理时成本太高，因此本文采用 background-subtracted counterfactual scoring，近似估计 token 在当前问题下的相对保留价值。