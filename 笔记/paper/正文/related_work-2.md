\section{Related Work}

\subsection{Efficient Large Vision-Language Models}

Large vision-language models (LVLMs) typically connect a vision encoder with a language model by projecting image features into the language-model embedding space as prefix visual tokens~\cite{liu2023llava}.
This design makes inference cost depend on both the language-model backbone and the visual prefix length, especially for high-resolution or long visual inputs.

Existing efforts toward efficient LVLMs mainly reduce model size or improve deployment efficiency.
MobileVLM~\cite{chu2023mobilevlm, chu2024mobilevlmv2} and TinyGPT-V~\cite{yuan2023tinygptv} replace large backbones with compact language models and lightweight multimodal modules.
GPT3.int8()~\cite{dettmers2022gpt3int8} and LLM-Viewer~\cite{yuan2024llmviewer} reduce or characterize the cost of running large language backbones through low-bit computation and inference analysis.
Some methods instead redesign visual representations to construct compact visual inputs before language-model reasoning, such as LLaVA-UHD~\cite{xu2024llavauhd} for high-resolution image slices and LLaMA-VID~\cite{li2023llamavid} for compact long-image or video representations.
However, compact backbones and quantization mainly reduce the cost of the language model itself, whereas representation redesign builds a new visual input format before language-model reasoning.
Neither direction directly reduces redundancy in the visual token sequence already passed to the language model.
This motivates visual-token-level acceleration methods that shorten the visual prefix while preserving multimodal understanding.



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
