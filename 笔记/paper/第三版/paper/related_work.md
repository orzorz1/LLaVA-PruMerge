\section{Related Work}

\subsection{Efficient Large Vision-Language Models}

The computational overhead of LVLM inference has motivated a broad range of efficiency-oriented studies.
Existing efforts generally reduce inference cost from the model side or the visual-input side.
On the model side, MobileVLM~\cite{chu2023mobilevlm} and MobileVLM V2~\cite{chu2024mobilevlmv2} develop mobile-friendly LVLMs by using compact language backbones, lightweight multimodal projectors, and improved training recipes.
TinyGPT-V~\cite{yuan2023tinygptv} follows a similar compact-model direction by combining a small language backbone with pretrained vision modules.
Low-bit computation and inference analysis, such as GPT3.int8()~\cite{dettmers2022gpt3int8} and LLM-Viewer~\cite{yuan2024llmviewer}, further improve or characterize deployment efficiency for large language backbones.

On the visual-input side, another line of work constructs compact visual representations before or during language-model reasoning.
BLIP-2 uses a Q-Former with learnable queries to condense frozen vision features into compact visual-language embeddings.
LLaVA-UHD applies learnable-query compression to high-resolution image slices, reducing dense slice tokens before organizing them with spatial structure.
LLaMA-VID represents each frame with a small set of compact tokens that encode global context and frame-level visual information.
Different from these resampling-based designs, FastVLM~\cite{vasu2025fastvlm} improves the visual encoder itself to produce fewer but more informative visual tokens for efficient LVLM inference.
These methods improve efficiency through architecture, representation, or deployment choices.
Visual token pruning is complementary: it removes redundant image tokens from an existing visual prefix at inference time while aiming to preserve multimodal understanding.

\subsection{Visual Token Pruning}

Visual token pruning aims to reduce the visual prefix by removing redundant image tokens before or during language-model reasoning.
A common paradigm is to assign each visual token an importance score and preserve top-ranked tokens.
FastV~\cite{chen2024fastv} prunes image tokens according to received attention after early layers.
LLaVA-PruMerge~\cite{shang2024llavaprumerge} uses sparse CLS-to-patch attention to identify important tokens and then merges remaining tokens by key similarity.
SparseVLM~\cite{zhang2025sparsevlm} extends this direction with text-guided progressive sparsification, selecting vision-related text tokens and using self-attention to score visual tokens across layers.
These methods are efficient and often training-free or lightweight, but they still primarily treat pruning as score-based ranking.

Recent work has improved the scoring criterion beyond a single attention value.
FitPrune~\cite{li2025fitprune} formulates pruning as an attention distribution fitting problem, TopV~\cite{zhang2025topv} combines feature similarity and spatial priors into a visual-aware cost, and VisPruner~\cite{chen2025vispruner} analyzes positional bias and dispersed text-visual attention.
DART~\cite{kim2025dart} further questions whether high importance alone is the best pruning signal and argues that token duplication also matters.
These efforts show that pruning should consider more than raw attention magnitude.
However, many methods still separate scoring from subset construction: they estimate token importance and then select top-ranked tokens or apply a heuristic de-duplication step.
Our work instead defines a question-conditioned evidence coverage objective, where direct relevance and structural coverage jointly determine the retained subset and redundancy is handled through diminishing coverage returns.

\subsection{Evidence Selection and Grounded Multimodal Reasoning}

The idea that models should rely on task-relevant visual evidence has a long history in visual question answering and multimodal reasoning.
Question-guided attention mechanisms localize image regions relevant to a question, while grounding and explanation-oriented methods use human attention, object regions, or contrastive visual cues to improve alignment between model reasoning and visual evidence.
In LVLMs, hallucination studies further show that generation reliability depends on whether the language model receives effective visual context rather than merely abundant visual tokens.
Methods such as visual contrastive decoding and instruction-based contrastive decoding use alternative visual or textual conditions to reduce prior-driven hallucinations.

Our work is related to this evidence-centered view but addresses a different problem.
Rather than changing decoding or training objectives, we ask which visual tokens should be retained before later language-model reasoning.
This requires balancing two needs: keeping tokens directly aligned with the current question and preserving the local visual context that supports these tokens.
The proposed evidence coverage formulation brings this evidence-selection perspective into visual token pruning, providing a discrete objective for constructing a compact and low-redundancy visual evidence subset.
Unlike counterfactual decoding or causal attribution methods, our method does not perform counterfactual interventions and does not claim token-level causal effects on the final answer; it uses evidence-centered motivation to define a layer-wise coverage objective for token selection.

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

leng2024vcd [Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding]

wang2024icd [Mitigating Hallucinations in Large Vision-Language Models with Instruction Contrastive Decoding]

zhao2025cicd [Cross-Image Contrastive Decoding: Precise, Lossless Suppression of Language Priors in Large Vision-Language Models]
