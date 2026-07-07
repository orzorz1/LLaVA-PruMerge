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
**Our work follows this inference-time pruning direction and focuses on how to construct a compact question-conditioned visual evidence subset from an existing token sequence.**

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
Despite these improvements, most methods still rely on heuristic metrics such as attention magnitude, feature norm, cross-modal similarity, or pairwise redundancy.
These scores indicate saliency or representational compactness, but do not necessarily measure whether a token is required for answering the current question.
**Moreover, many methods still separate token scoring from subset construction: after estimating importance, they retain top-ranked tokens or apply a heuristic de-duplication step.**
In contrast, our work formulates visual token pruning as **question-conditioned evidence coverage rather than saliency ranking based on heuristic metrics, aiming to retain tokens according to their calibrated direct relevance and complementary structural support.**

\subsection{Counterfactuals in Multimodal Reasoning}

Counterfactual approaches have been widely explored in multimodal reasoning to reduce shortcut learning and language bias.
In visual question answering, RUBi~\cite{cadene2019rubi} introduced a question-only branch to estimate unimodal bias and reweight the base model during training.
Ensemble-based debiasing methods such as LMH~\cite{clark2019dont} similarly used a bias-only model to separate dataset priors from more robust visual reasoning.
Counterfactual VQA~\cite{niu2021cfvqa} further modeled language bias as the direct causal effect of the question on the answer and reduced this bias by subtracting it from the total effect.
These methods show that raw multimodal correlation can contain spurious shortcuts, but they mainly operate on training objectives or answer logits rather than on visual representations used during inference.

Recent LVLM studies further use counterfactual conditions to separate visually grounded responses from prior-driven responses at decoding time.
Visual Contrastive Decoding~\cite{leng2024vcd} treats a distorted image as a counterfactual visual condition and subtracts its output distribution from that of the original image to suppress hallucinations caused by unimodal priors.
Instruction Contrastive Decoding~\cite{wang2024icd} constructs counterfactual instructions to expose hallucination-prone concepts, while Cross-Image Contrastive Decoding~\cite{zhao2025cicd} uses unrelated images as counterfactual baselines to better isolate language priors.
These methods use counterfactual comparison to improve output reliability, but they usually keep the full visual token sequence and may require additional forward computation.
In contrast, our method applies counterfactuals to visual token selection, **using same-image replacement responses to calibrate direct token relevance before constructing a compact retained subset.**
**Beyond counterfactual calibration, our method emphasizes evidence subset construction: a retained token may be valuable because it directly aligns with the question or because it provides local context, spatial support, OCR neighborhood, or structural evidence for other question-relevant tokens.**
**Therefore, we connect counterfactual token scoring with a layer-wise evidence coverage objective, while limiting the theoretical claim to the optimization property of this pruning-layer proxy objective.**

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

cadene2019rubi [RUBi: Reducing Unimodal Biases in Visual Question Answering]

clark2019dont [Don't Take the Easy Way Out: Ensemble Based Methods for Avoiding Known Dataset Biases]

niu2021cfvqa [Counterfactual VQA: A Cause-Effect Look at Language Bias]

leng2024vcd [Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding]

wang2024icd [Mitigating Hallucinations in Large Vision-Language Models with Instruction Contrastive Decoding]

zhao2025cicd [Cross-Image Contrastive Decoding: Precise, Lossless Suppression of Language Priors in Large Vision-Language Models]
