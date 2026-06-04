\section{Introduction}

\IEEEPARstart{L}{arge} vision-language models (VLMs) extend the capabilities of large language models (LLMs) to multimodal tasks by converting visual inputs into visual tokens that can be processed by the language model. With modality alignment and visual instruction tuning, this paradigm effectively reuses the language understanding and reasoning capabilities of pretrained LLMs without training a multimodal model from scratch. However, representing visual content as dense token sequences inevitably increases the input length processed by the language model. For high-resolution images, multi-image inputs, and video inputs, the visual token sequence can grow rapidly, substantially increasing inference cost. Crucially, recent studies suggest that long visual token sequences are not uniformly useful for multimodal reasoning, as many tokens carry overlapping visual information or can be removed with limited performance degradation~\cite{chen2024fastv,shang2024llavaprumerge,zhang2025sparsevlm,kim2025dart}. This redundancy suggests that the full visual token sequence is not always necessary for many multimodal reasoning instances, making visual token reduction a direct route to efficient LVLM inference.


Existing visual token pruning methods usually formulate pruning as a heuristic scoring and ranking problem. 
In this paradigm, attention is widely used to estimate token importance \cite{kim2025dart}. 
FastV \cite{chen2024fastv} prunes image tokens according to their attention magnitude in early language-model layers. 
FitPrune \cite{li2025fitprune} formulates pruning as an attention distribution fitting problem and selects retained tokens by minimizing the difference between attention distributions before and after pruning. 
Beyond direct attention-based pruning, LLaVA-PruMerge \cite{shang2024llavaprumerge} selects important tokens based on the attention between the CLS token and patch tokens, and merges the remaining tokens by feature similarity. 
In addition, some methods introduce text conditions so that token selection does not only depend on visual-side responses. SparseVLM \cite{zhang2025sparsevlm} first selects text tokens that are more related to visual reasoning and then uses them to score visual tokens. 
QG-VTC \cite{qgvtc2025} retains visual tokens with high relevance to the question representation and aggregates compressed token information back into the retained tokens. 
Although these methods have progressed from attention-based scoring to question-conditioned selection, they still lack an explicit mechanism to identify the source of high token responses.
High token scores may reflect genuine question relevance, but they may also be caused by task-irrelevant visual saliency or structural aggregation effects. Conversely, a token with a moderate raw score may still belong to a question-related region or provide local visual context for key tokens.
This ambiguity raises a key challenge for visual token pruning: how to determine whether a high token score reflects question-related utility or is merely induced by task-irrelevant saliency and redundancy effects.

To address this ambiguity, we revisit the retention criterion of visual tokens from a counterfactual perspective.
Different from conventional methods that directly rely on raw attention scores, we regard the attention response from the question to visual tokens as a mixed signal composed of task-related responses and background responses.
Background responses may arise from the visual saliency of image regions and the co-occurrence bias between question words and common visual concepts.
To this end, we introduce the counterfactual response under a task-irrelevant condition as a background reference, and use the difference between the observed response and the counterfactual response as an estimate of the task-related response of each token under the current question.
This relative response provides a more reliable basis for subsequent pruning, allowing the model to reduce mistaken selections caused by visual saliency and language priors under high compression ratios.

Based on this, we propose Counterfactual Token Pruning, a training-free visual token pruning method for existing LVLMs. 
Specifically, the model first performs query-to-token counterfactual reasoning to identify candidate visual tokens relevant to the current question. The subsequent token-to-token counterfactual reasoning selects complementary tokens that provide local contextual support, while suppressing redundancy within the candidate set through a similarity constraint.
This coarse-to-fine design avoids premature pruning based on a single round of raw token scores, enabling the model to recover initially underestimated tokens whose utility emerges through their interaction with question-relevant tokens.
In implementation, we apply this process progressively at different layers. The earlier stage selects question-related candidate tokens with relatively high recall and removes clearly irrelevant visual information to reduce the computational burden of subsequent layers. After the remaining candidates further interact through subsequent layers, the later stage re-evaluates them and performs the final fine-grained selection.

Our contributions can be summarized into three aspects:
\begin{enumerate}
    \item We propose a counterfactual retention criterion for visual token pruning, which estimates task-related token responses by contrasting observed responses with counterfactual background responses, reducing the effect of task-irrelevant saliency.

    \item We propose \emph{Counterfactual Token Pruning}, a training-free pruning method that performs coarse-to-fine token selection through query-to-token and token-to-token reasoning, preserving question-relevant context while reducing redundant visual tokens.

    \item Experiments on VQAv2, GQA, and TextVQA demonstrate that our method consistently improves the accuracy-efficiency trade-off over existing pruning baselines under the same token budget.
\end{enumerate}