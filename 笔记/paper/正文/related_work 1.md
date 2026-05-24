# Related Work

## Efficient Vision-Language Models and Visual Token Compression

Large vision-language models (LVLMs) usually convert an image into hundreds or even thousands of visual tokens before feeding them into the language model. This long visual prefix substantially increases attention computation, memory consumption, and inference latency, especially when high-resolution images or multi-image inputs are involved. A broad line of work therefore explores how to reduce visual tokens while preserving multimodal understanding. BLIP-2 introduced a Q-Former that uses learnable queries as a fixed-length visual-language bottleneck, showing that not all patch tokens need to be directly passed to the language model \cite{li2023blip2}. LLaVA-UHD further addressed high-resolution inputs by slicing images and compressing visual representations with a spatial schema, making fine-grained perception more scalable \cite{xu2024llavauhd}. DeCo argued that token compression should be decoupled from semantic abstraction and used parameter-free adaptive pooling to reduce patch tokens before language-model reasoning \cite{yao2024deco}.

Another group of methods reduces token cost through merging, compact representation learning, or adaptive compression. ToMe merged similar tokens at inference time and showed that redundancy reduction can accelerate vision transformers without fully discarding visual content \cite{bolya2023tome}. LLaMA-VID compressed each video frame into a small number of visual tokens, while VoCo-LLaMA learned compact vision compression tokens through distillation from language-model attention \cite{li2023llamavid,ye2024voco}. Recent LVLM-oriented methods also introduce task- or instance-adaptive token allocation. HICom injected instructions into local and global compression modules for video token reduction, and ATP-LLaVA learned adaptive pruning rates across layers and samples \cite{wang2025hicom,chen2025atpllava}. These studies demonstrate that visual tokens are highly redundant and can be aggressively compressed. Different from representation-level compression or architecture-level acceleration, this work focuses on inference-time visual token pruning, where the central question is which visual tokens should be preserved under a limited token budget.

## Importance-Based Visual Token Pruning

Visual token pruning methods usually assign each token an importance score and then preserve top-ranked tokens. FastV is a representative inference-time pruning method: it observed that visual tokens receive much less attention than text tokens in deeper layers and pruned image tokens according to received attention after early layers \cite{chen2024fastv}. LLaVA-PruMerge used sparse CLS-to-patch attention to identify important tokens and then merged remaining tokens according to key similarity \cite{shang2024llavaprumerge}. SparseVLM extended this direction with text-guided progressive sparsification, selecting text tokens related to vision and using self-attention to score visual tokens across layers \cite{zhang2025sparsevlm}. These methods are efficient and training-free or lightweight, but they still largely treat token pruning as score-based ranking.

Recent work has improved the scoring criterion beyond a single attention value. FitPrune formulated pruning as an attention distribution fitting problem and searched pruning recipes that minimize the deviation between pruned and original attention behaviors \cite{li2025fitprune}. TopV combined feature similarity, spatial distance, and centrality into a visual-aware cost and used optimal transport to infer token importance \cite{zhang2025topv}. VisPruner analyzed the limitations of text-visual attention, including positional bias and dispersed distributions, and instead selected informative visual tokens with CLS attention before removing redundancy by similarity \cite{chen2025vispruner}. DART further questioned the assumption that high importance alone is the best pruning signal, arguing that duplicated visual tokens can be more harmful than low-importance tokens and proposing diversity-oriented token reduction \cite{kim2025dart}. These methods reveal that visual token pruning is not only a matter of how many tokens are removed, but also how the retained subset is formed.

Despite this progress, most pruning methods still rely on proxy scores such as attention magnitude, feature norm, cross-modal similarity, or pairwise redundancy. Such scores are useful indicators of saliency or representational compactness, but they do not necessarily measure whether a token is necessary for answering the current question. Under high compression ratios, a visually salient background token may receive a high score, while a small but answer-critical region may be removed. In contrast, our work treats visual token pruning as evidence selection rather than proxy-based saliency ranking. The goal is to retain a compact set of visual tokens that jointly supports the answer, instead of simply preserving tokens with the highest individual responses.

## Text-Guided Evidence Selection and Debiased Visual Reasoning

Text-guided visual compression provides an important step toward task-aware token reduction. Query-based bottlenecks such as BLIP-2 and instruction-conditioned compression methods such as HICom show that language can guide which visual information should be emphasized \cite{li2023blip2,wang2025hicom}. SparseVLM also brings text information into pruning by estimating vision-related text tokens before scoring visual tokens \cite{zhang2025sparsevlm}. However, text guidance alone does not fully solve evidence selection. A token can be correlated with the question words because of dataset bias, object co-occurrence, or generic visual saliency, while still being unnecessary for the final answer. Therefore, question-aware pruning needs a mechanism to distinguish evidence contribution from spurious relevance.

This concern is closely related to evidence grounding and causal debiasing in visual question answering. RUBi used a question-only branch to capture language bias and reduce the influence of unimodal shortcuts during VQA training \cite{cadene2019rubi}. Counterfactual VQA modeled language bias as a direct causal effect and subtracted it from the total effect, showing that raw correlation should not be directly treated as visual evidence \cite{niu2021cfvqa}. Visual Contrastive Decoding followed a similar spirit in LVLM decoding by contrasting outputs from original and visually distorted images, thereby suppressing hallucinations driven by language priors or statistical shortcuts \cite{leng2024vcd}. VDGD further used visual descriptions as grounding signals to reduce hallucinations and improve reasoning in LVLMs \cite{zhang2025vdgd}. These works motivate a key principle: reliable reasoning should depend on evidence that remains informative after removing background bias.

Scene-graph grounding also provides a useful analogy for evidence-oriented selection. SGG-ICML introduced dual differential causal attention to estimate both node-query and node-node relationships for question-responsive subgraph prediction \cite{sgg2025icml}. In its formulation, node-query modeling localizes nodes required by the question, while node-node modeling preserves relational dependencies among visual facts. More importantly, it uses baseline subtraction to suppress structural and linguistic confounders, converting raw association into relative evidential contribution. Our work adapts this idea from explicit graph nodes to dense visual tokens. Instead of selecting object-level subgraphs or modifying the decoding process, we introduce differential evidence selection directly into inference-time token pruning, so that retained tokens are determined by their question-conditioned necessity and their visual-token associations after suppressing task-irrelevant background responses.

## References

li2023blip2 [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models]

xu2024llavauhd [LLaVA-UHD: An LMM Perceiving Any Aspect Ratio and High-Resolution Images]

yao2024deco [DeCo: Decoupling Token Compression from Semantic Abstraction in Multimodal Large Language Models]

bolya2023tome [Token Merging: Your ViT But Faster]

li2023llamavid [LLaMA-VID: An Image is Worth 2 Tokens in Large Language Models]

ye2024voco [VoCo-LLaMA: Towards Vision Compression with Large Language Models]

wang2025hicom [Hybrid-Level Instruction Injection for Video Token Compression in Multi-modal Large Language Models]

chen2025atpllava [ATP-LLaVA: Adaptive Token Pruning for Large Vision Language Models]

chen2024fastv [FastV: An Image is Worth 1/2 Tokens After Layer 2]

shang2024llavaprumerge [LLaVA-PruMerge: Adaptive Token Reduction for Efficient Large Multimodal Models]

zhang2025sparsevlm [SparseVLM: Visual Token Sparsification for Efficient Vision-Language Model Inference]

li2025fitprune [Fit and Prune: Fast and Training-free Visual Token Pruning for Multi-modal Large Language Models]

zhang2025topv [TopV: Compatible Token Pruning with Inference Time Optimization for Fast and Low-Memory Multimodal Vision Language Model]

chen2025vispruner [VisPruner: Beyond Text-Visual Attention]

kim2025dart [DART: Stop Looking for Important Tokens in Multimodal Language Models: Duplication Matters More]

cadene2019rubi [RUBi: Reducing Unimodal Biases in Visual Question Answering]

niu2021cfvqa [Counterfactual VQA: A Cause-Effect Look at Language Bias]

leng2024vcd [Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding]

zhang2025vdgd [Visual Description Grounding Reduces Hallucinations and Boosts Reasoning in LVLMs]

sgg2025icml [Scene Graph Grounding with Dual Differential Causal Attention]
