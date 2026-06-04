\section{Related Work}

\subsection{Efficient Large Vision-Language Models}

The computational overhead of LVLM inference has motivated a broad range of efficiency-oriented studies. 
Existing efforts toward efficient LVLMs generally reduce inference cost from the model side or the visual-input side. 
On the model side, MobileVLM~\cite{chu2023mobilevlm} and MobileVLM V2~\cite{chu2024mobilevlmv2} develop mobile-friendly LVLMs by using compact language backbones, lightweight multimodal projectors, and improved training recipes. 
TinyGPT-V~\cite{yuan2023tinygptv} follows a similar compact-model direction by combining a small language backbone with pretrained vision modules to reduce training and inference requirements. 
Low-bit computation and inference analysis, such as GPT3.int8()~\cite{dettmers2022gpt3int8} and LLM-Viewer~\cite{yuan2024llmviewer}, further improve or characterize the deployment efficiency of large language backbones.

On the visual-input side, another line of work constructs compact visual representations before language-model reasoning. 
BLIP-2 uses a Q-Former with learnable queries to condense frozen vision features into compact visual-language embeddings. 
LLaVA-UHD applies learnable-query compression to high-resolution image slices, reducing dense slice tokens before organizing them with spatial structure. 
LLaMA-VID represents each frame with a small set of compact tokens that separately encode global context and frame-level visual information.
Different from these resampling-based designs, FastVLM~\cite{vasu2025fastvlm} improves the visual encoder itself to produce fewer but more informative visual tokens for efficient LVLM inference.
Although these methods improve LVLM efficiency by changing the model architecture, deployment strategy, or visual input representation, they do not explicitly remove redundant visual information from the visual sequence processed during language-model reasoning. 
Visual token pruning provides a more direct route by removing redundant image tokens during inference while preserving multimodal understanding.




\subsection{Visual Token Pruning}

Visual token pruning aims to reduce the visual prefix by removing redundant image tokens before or during language-model reasoning. 
A common paradigm is to assign each token an importance score and then preserve top-ranked tokens. 
FastV~\cite{chen2024fastv} pruned image tokens according to received attention after early layers. 
LLaVA-PruMerge~\cite{shang2024llavaprumerge} used sparse CLS-to-patch attention to identify important tokens and then merged remaining tokens by key similarity. 
SparseVLM~\cite{zhang2025sparsevlm} extended this direction with text-guided progressive sparsification, selecting vision-related text tokens and using self-attention to score visual tokens across layers. 
These methods are efficient and training-free or lightweight, but they still largely treat token pruning as score-based ranking.

Recent work has improved the scoring criterion beyond a single attention value. 
FitPrune~\cite{li2025fitprune} formulated pruning as an attention distribution fitting problem, TopV~\cite{zhang2025topv} combined feature similarity and spatial priors into a visual-aware cost, and VisPruner~\cite{chen2025vispruner} analyzed the positional bias and dispersed distributions of text-visual attention. 
DART~\cite{kim2025dart} further questioned the assumption that high importance alone is the best pruning signal and argued that token duplication also matters. 
Despite these improvements, most methods still rely on proxy scores such as attention magnitude, feature norm, cross-modal similarity, or pairwise redundancy. 
These scores indicate saliency or representational compactness, but do not necessarily measure whether a token is necessary for answering the current question. 
In contrast, our work treats visual token pruning as evidence selection rather than proxy-based saliency ranking, aiming to retain a compact token subset that jointly supports the answer.

\subsection{Evidence Selection in Multimodal Reasoning}

In multimodal reasoning, global image representations may miss the key visual evidence required by a specific question, making it important to localize question-relevant visual regions.
Early VQA methods addressed this problem with question-guided visual attention.
Ask-Attend-Answer~\cite{xu2016askattend} used question-guided spatial attention to locate question-relevant image regions, SAN~\cite{yang2016san} stacked attention layers to progressively focus on regions relevant to the question, and Lu et al.~\cite{lu2016hierarchical} used co-attention to weight image regions according to attended question features.
Anderson et al.~\cite{anderson2018bottom} further represented images as object proposals whose weights are determined by language context.
VQA-HAT~\cite{das2016vqahat}, HINT~\cite{selvaraju2019hint}, and SCR~\cite{wu2019scr} used human-provided grounding signals to encourage models to focus on question-relevant visual regions.

Similarly, generation reliability in LVLMs depends on whether the language model receives effective visual context.
POPE~\cite{li2023pope} showed that LVLMs may hallucinate objects that are absent from the image, often influenced by frequent or co-occurring concepts.
DAMRO~\cite{gong2024damro} further found that abnormal attention to background image tokens can cause the language model to over-emphasize redundant visual information and generate object hallucinations.
VASparse~\cite{zhuang2025vasparse} showed that visual-agnostic sparsification can weaken useful visual context and aggravate hallucination.
To make generation rely more on visual evidence, Visual Contrastive Decoding~\cite{leng2024vcd} contrasts outputs from original and visually distorted images, while VDGD~\cite{zhang2025vdgd} uses visual descriptions as grounding signals.
These works suggest that reliable LVLM generation depends not only on providing visual information, but also on whether the visual context received by the language model is effective.
Our work brings the goal of preserving effective visual evidence to visual token pruning by constructing a compact, low-redundancy token subset that jointly supports the answer under the current question.



\section*{References}

liu2023llava [Visual Instruction Tuning]

chu2023mobilevlm [MobileVLM: A Fast, Reproducible and Strong Vision Language Assistant for Mobile Devices]

chu2024mobilevlmv2 [MobileVLM V2: Faster and Stronger Baseline for Vision Language Model]

yuan2023tinygptv [TinyGPT-V: Efficient Multimodal Large Language Model via Small Backbones]

dettmers2022gpt3int8 [GPT3.int8(): 8-bit Matrix Multiplication for Transformers at Scale]

yuan2024llmviewer [LLM Inference Unveiled: Survey and Roofline Model Insights]

li2023blip2 [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models]

vasu2025fastvlm [FastVLM: Efficient Vision Encoding for Vision Language Models]

xu2024llavauhd [LLaVA-UHD: An LMM Perceiving Any Aspect Ratio and High-Resolution Images]

li2023llamavid [LLaMA-VID: An Image is Worth 2 Tokens in Large Language Models]

chen2024fastv [FastV: An Image is Worth 1/2 Tokens After Layer 2]

shang2024llavaprumerge [LLaVA-PruMerge: Adaptive Token Reduction for Efficient Large Multimodal Models]

zhang2025sparsevlm [SparseVLM: Visual Token Sparsification for Efficient Vision-Language Model Inference]

li2025fitprune [Fit and Prune: Fast and Training-free Visual Token Pruning for Multi-modal Large Language Models]

zhang2025topv [TopV: Compatible Token Pruning with Inference Time Optimization for Fast and Low-Memory Multimodal Vision Language Model]

chen2025vispruner [VisPruner: Beyond Text-Visual Attention]

kim2025dart [DART: Stop Looking for Important Tokens in Multimodal Language Models: Duplication Matters More]

xu2016askattend [Ask, Attend and Answer: Exploring Question-Guided Spatial Attention for Visual Question Answering]

yang2016san [Stacked Attention Networks for Image Question Answering]

lu2016hierarchical [Hierarchical Question-Image Co-Attention for Visual Question Answering]

anderson2018bottom [Bottom-Up and Top-Down Attention for Image Captioning and Visual Question Answering]

das2016vqahat [Human Attention in Visual Question Answering: Do Humans and Deep Networks Look at the Same Regions?]

selvaraju2019hint [Taking a HINT: Leveraging Explanations to Make Vision and Language Models More Grounded]

wu2019scr [Self-Critical Reasoning for Robust Visual Question Answering]

li2023pope [Evaluating Object Hallucination in Large Vision-Language Models]

gong2024damro [DAMRO: Dive into the Attention Mechanism of LVLM to Reduce Object Hallucination]

zhuang2025vasparse [VASparse: Towards Efficient Visual Hallucination Mitigation via Visual-Aware Token Sparsification]

leng2024vcd [Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding]

zhang2025vdgd [Visual Description Grounding Reduces Hallucinations and Boosts Reasoning in LVLMs]
