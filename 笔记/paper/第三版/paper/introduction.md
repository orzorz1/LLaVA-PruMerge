\section{Introduction}

\IEEEPARstart{L}{arge} vision-language models (VLMs) extend the capabilities of large language models (LLMs) to multimodal tasks by converting visual inputs into token sequences that can be processed by the language model.
This visual-token-as-prefix paradigm is simple and effective, but it also makes inference cost highly sensitive to the number of visual tokens.
For high-resolution images, multi-image inputs, and video-like settings, the visual prefix can dominate prefill computation, attention cost, and memory usage.
At the same time, recent studies suggest that long visual token sequences are not uniformly useful for a given multimodal query: many tokens carry overlapping visual content or can be removed with limited performance degradation~\cite{chen2024fastv,shang2024llavaprumerge,zhang2025sparsevlm,kim2025dart}.
This creates a clear efficiency opportunity: a VLM should not always reason over all visual tokens when only a compact subset is needed for the current question.

Existing visual token pruning methods usually reduce the visual prefix through score-based ranking.
FastV~\cite{chen2024fastv} prunes image tokens according to attention magnitude in early language-model layers.
LLaVA-PruMerge~\cite{shang2024llavaprumerge} combines sparse CLS-to-patch attention with token merging, and SparseVLM~\cite{zhang2025sparsevlm} introduces text-guided progressive sparsification.
Other recent methods refine the score using attention distribution fitting, visual-aware costs, positional-bias analysis, or duplication-aware selection~\cite{li2025fitprune,zhang2025topv,chen2025vispruner,kim2025dart}.
These methods demonstrate that visual token redundancy is substantial, but they still largely ask an independent ranking question: which tokens receive high importance scores?
The difficulty is that high score does not necessarily imply answer-supporting evidence.
A token may be highly attended because it is visually dominant, structurally central, or correlated with common language priors, while being weakly relevant to the current question.
Conversely, a locally subtle token, such as a small object, OCR region, attribute cue, counting cue, or spatial context patch, may be important only when considered together with other visual evidence.

This paper revisits visual token pruning from an evidence-subset perspective.
Instead of selecting tokens solely by independent saliency scores, we formulate pruning as question-conditioned evidence coverage: at the pruning layer, the retained set should maximize a proxy coverage objective that combines question-aligned evidence and complementary visual support while avoiding redundant coverage of the same region or structure.
This perspective changes the design goal.
The model should retain tokens that directly align with the question, but it should also retain tokens that provide local context, relational support, or complementary visual structure for the directly relevant evidence.
Thus, the key problem is not merely to estimate a better token score, but to construct a compact visual evidence subset under a fixed token budget.

Based on this view, we propose an evidence coverage token pruning framework.
At a pruning layer, we first estimate query-token relevance to identify visual tokens that are directly aligned with the current question.
We then use these relevance scores to guide token-token structural support, so that tokens around question-relevant evidence can contribute to the retained subset even when their direct query response is moderate.
This leads to a layer-wise evidence coverage objective that combines direct relevance and query-guided structural coverage.
The coverage term uses a maximum operation over the retained set, so repeatedly selecting similar tokens provides diminishing returns; as a result, the objective favors complementary evidence rather than redundant high-response patches.

The formulation also clarifies what our theory does and does not claim.
We do not attempt to prove a smooth end-to-end loss bound for hard visual token deletion, since physical pruning changes sequence length, positional behavior, attention normalization, and subsequent hidden states.
Instead, we define a discrete proxy objective at the pruning layer and analyze its optimization property.
The exact evidence coverage objective is monotone submodular, and exact greedy selection enjoys the standard approximation guarantee under a token budget.
For efficient inference, we implement a lightweight approximation that uses an initial evidence score and an MMR-style redundancy penalty; this efficient rule is treated as an empirical surrogate whose value must be tested through ablation rather than claimed to inherit the exact greedy guarantee.

The contributions of this work are summarized as follows:
\begin{enumerate}
    \item We formulate visual token pruning as question-conditioned evidence subset construction, shifting the objective from independent saliency ranking to low-redundancy evidence coverage.
    \item We propose an evidence coverage pruning framework that combines query-token relevance, query-guided token-token structural support, background-normalized scoring, and coarse-to-fine selection.
    \item We provide a discrete optimization analysis showing that the exact evidence coverage objective is monotone submodular and that exact greedy selection admits the standard approximation guarantee, while explicitly stating the scope of this local guarantee.
    \item We define an evaluation protocol around accuracy-efficiency trade-offs, module ablations, and retained-evidence behavior across standard vision-language benchmarks.
\end{enumerate}
